// kernelforge._native: the best-known generated kernels (generated/*.cc, built by CMake as
// kf_gen_*.so beside this module) behind numpy arrays.
//
// The module loads those libraries through the same loader the harness uses and calls their ABI
// entry point. It never links a vendor library, and it creates the thread pool the kernels use;
// the kernels create none.

#include <dlfcn.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "kf/abi.h"
#include "runtime/error.h"
#include "runtime/loader.h"
#include "runtime/thread_pool.h"

namespace py = pybind11;

namespace {

// The most workers a pool may have. A pool holds its threads for as long as it lives and every
// parallel_for wakes all of them, while a schedule has a handful of tasks, so a larger pool only
// costs. The cap is a constant, not the core count, so that a test or a job on a small runner
// accepts the same values as a laptop.
constexpr int kMaxThreads = 64;
// What the generated MoE kernel accepts (include/kf/kernels/moe.h, its top-k instances).
constexpr int64_t kMoeMaxTopK = 4;
constexpr int64_t kMoeMaxExperts = 64;

// The problem whose kernel serves each op. Several libraries may be built (the supplementary
// problems export their own), so the choice is by problem id and never by file order.
constexpr const char* kPrimaryGemm = "gemm-2048x2048x2048-none";
constexpr const char* kPrimaryGemmBias = "gemm-512x4096x1024-bias_gelu";
constexpr const char* kPrimaryAttention = "attention-h8-l2048-d64-noncausal";
constexpr const char* kPrimaryMoe = "moe-t1024-d1024-f2048-e8-k2-none";

struct LoadedFile {
  std::string name;        // the library file name, kf_gen_<problem id>.so
  std::string problem_id;  // the problem the library was exported for
  kf::LoadedKernel kernel;
};

std::filesystem::path module_directory() {
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&module_directory), &info) == 0 ||
      info.dli_fname == nullptr) {
    throw std::runtime_error("kernelforge._native: cannot find its own file");
  }
  return std::filesystem::path(info.dli_fname).parent_path();
}

std::vector<LoadedFile>& loaded_files() {
  static std::vector<LoadedFile> files = [] {
    std::vector<std::filesystem::path> paths;
    for (const auto& entry : std::filesystem::directory_iterator(module_directory())) {
      const std::string name = entry.path().filename().string();
      if (name.rfind("kf_gen_", 0) == 0 && entry.path().extension() == ".so") {
        paths.push_back(entry.path());
      }
    }
    std::sort(paths.begin(), paths.end());
    std::vector<LoadedFile> result;
    for (const auto& path : paths) {
      const std::string name = path.filename().string();
      const std::string problem = name.substr(7, name.size() - 7 - 3);  // kf_gen_ ... .so
      result.push_back({name, problem, kf::LoadedKernel::open(path)});
    }
    return result;
  }();
  return files;
}

// The library of the primary problem that serves `op` (and, for GEMM, `epilogue`). A missing
// library is an error: falling back to another problem's kernel would time something else.
const LoadedFile& find_kernel(kf_op op, kf_epilogue epilogue) {
  const char* problem = nullptr;
  switch (op) {
    case KF_OP_GEMM:
      problem = epilogue == KF_EPI_NONE ? kPrimaryGemm : kPrimaryGemmBias;
      break;
    case KF_OP_ATTENTION:
      problem = kPrimaryAttention;
      break;
    case KF_OP_MOE:
      problem = kPrimaryMoe;
      break;
  }
  for (const LoadedFile& file : loaded_files()) {
    if (file.problem_id == problem && file.kernel.info().op == op) return file;
  }
  throw std::runtime_error(std::string("the kernel library kf_gen_") + problem +
                           ".so is not built: run `kf export-best`, then rebuild with "
                           "-DKF_BUILD_TORCH_EXT=ON");
}

kf::ThreadPool& pool_for(int threads) {
  // A pool may only be driven by the thread that made it, so each calling thread keeps its own,
  // and only one: asking for another size replaces it, so sizes cannot pile up.
  thread_local std::unique_ptr<kf::ThreadPool> pool;
  if (!pool || pool->workers() != threads) {
    pool.reset();
    pool = std::make_unique<kf::ThreadPool>(threads);
  }
  return *pool;
}

void require(bool ok, const std::string& message) {
  if (!ok) throw py::value_error(message);
}

void check_threads(int threads) {
  require(threads >= 1 && threads <= kMaxThreads, "threads must be between 1 and " +
                                                      std::to_string(kMaxThreads) + ", got " +
                                                      std::to_string(threads));
}

// A float32, C-contiguous array with the given number of dimensions.
struct Input {
  const float* data;
  std::vector<int64_t> shape;
};

Input check_array(const py::object& object, const char* name, py::ssize_t ndim) {
  const std::string who(name);
  require(py::isinstance<py::array>(object),
          who + " must be a numpy array, got " + std::string(py::str(py::type::of(object))));
  const auto array = py::reinterpret_borrow<py::array>(object);
  const py::dtype dtype = array.dtype();
  require(dtype.kind() == 'f' && dtype.itemsize() == 4,
          who + " must be float32, got " + std::string(py::str(dtype)));
  require(dtype.attr("isnative").cast<bool>(), who + " must be float32 in native byte order");
  require((array.flags() & py::array::c_style) != 0, who + " must be C-contiguous");
  // The kernels read through float pointers, so every element must sit on a 4-byte boundary. They
  // ask for nothing more: NEON loads take any such address.
  require((array.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_) != 0,
          who + " must be aligned (its data pointer is not a multiple of 4)");
  require(array.ndim() == ndim, who + " must have " + std::to_string(ndim) +
                                    " dimensions, got shape " +
                                    std::string(py::str(py::tuple(array.attr("shape")))));
  Input input{static_cast<const float*>(array.data()), {}};
  for (py::ssize_t i = 0; i < ndim; ++i) {
    require(array.shape(i) > 0, who + " has an empty dimension");
    input.shape.push_back(array.shape(i));
  }
  return input;
}

std::string shape_text(const std::vector<int64_t>& shape) {
  std::string text = "(";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    text += (i ? ", " : "") + std::to_string(shape[i]);
  }
  return text + ")";
}

void run(const LoadedFile& file, kf_args& args, int threads) {
  const int64_t bytes = file.kernel.workspace_bytes(args);
  auto workspace = std::make_unique_for_overwrite<char[]>(static_cast<std::size_t>(bytes));
  args.workspace = workspace.get();
  args.workspace_bytes = bytes;
  kf::ThreadPool& pool = pool_for(threads);
  int status = 0;
  {
    py::gil_scoped_release release;
    status = file.kernel.run(args, pool);
  }
  if (status != 0) {
    throw std::runtime_error(file.name + " returned status " + std::to_string(status));
  }
}

kf_epilogue parse_epilogue(const std::string& name) {
  if (name == "none") return KF_EPI_NONE;
  if (name == "bias") return KF_EPI_BIAS;
  if (name == "bias_gelu") return KF_EPI_BIAS_GELU;
  throw py::value_error("unknown epilogue '" + name + "': one of none, bias, bias_gelu");
}

py::array_t<float> gemm(const py::object& a, const py::object& b, const py::object& bias,
                        const std::string& epilogue_name, int threads) {
  check_threads(threads);
  const kf_epilogue epilogue = parse_epilogue(epilogue_name);
  const Input ia = check_array(a, "a", 2);
  const Input ib = check_array(b, "b", 2);
  require(ia.shape[1] == ib.shape[0], "a and b have incompatible shape: " + shape_text(ia.shape) +
                                          " times " + shape_text(ib.shape));
  const float* bias_data = nullptr;
  if (epilogue == KF_EPI_NONE) {
    require(bias.is_none(), "bias must be None when the epilogue is none");
  } else {
    require(!bias.is_none(), "the epilogue " + epilogue_name + " needs a bias");
    const Input ibias = check_array(bias, "bias", 1);
    require(ibias.shape[0] == ib.shape[1], "bias must have " + std::to_string(ib.shape[1]) +
                                               " elements, got " + std::to_string(ibias.shape[0]));
    bias_data = ibias.data;
  }
  py::array_t<float> c(std::vector<py::ssize_t>{ia.shape[0], ib.shape[1]});
  kf_args args{};
  args.op = KF_OP_GEMM;
  args.u.gemm = {ia.shape[0], ib.shape[1], ia.shape[1], epilogue,
                 ia.data,     ib.data,     bias_data,   c.mutable_data()};
  run(find_kernel(KF_OP_GEMM, epilogue), args, threads);
  return c;
}

py::array_t<float> attention(const py::object& q, const py::object& k, const py::object& v,
                             bool causal, int threads) {
  check_threads(threads);
  const Input iq = check_array(q, "q", 3);
  const Input ik = check_array(k, "k", 3);
  const Input iv = check_array(v, "v", 3);
  require(iq.shape == ik.shape && iq.shape == iv.shape,
          "q, k and v must have the same shape, got " + shape_text(iq.shape) + ", " +
              shape_text(ik.shape) + " and " + shape_text(iv.shape));
  py::array_t<float> o(std::vector<py::ssize_t>{iq.shape[0], iq.shape[1], iq.shape[2]});
  kf_args args{};
  args.op = KF_OP_ATTENTION;
  args.u.attention = {iq.shape[0], iq.shape[1], iq.shape[2], causal ? 1 : 0,
                      iq.data,     ik.data,     iv.data,     o.mutable_data()};
  run(find_kernel(KF_OP_ATTENTION, KF_EPI_NONE), args, threads);
  return o;
}

std::tuple<py::array_t<float>, py::array_t<int32_t>, py::array_t<float>> moe(
    const py::object& x, const py::object& w_gate, const py::object& gate_bias,
    const py::object& w1, const py::object& w2, int top_k, int threads) {
  check_threads(threads);
  const Input ix = check_array(x, "x", 2);
  const Input igate = check_array(w_gate, "w_gate", 2);
  const Input iw1 = check_array(w1, "w1", 3);
  const Input iw2 = check_array(w2, "w2", 3);
  const int64_t tokens = ix.shape[0];
  const int64_t d_model = ix.shape[1];
  const int64_t experts = igate.shape[1];
  const int64_t d_ff = iw1.shape[2];
  require(igate.shape[0] == d_model, "w_gate must have shape (" + std::to_string(d_model) +
                                         ", experts), got " + shape_text(igate.shape));
  require(iw1.shape == std::vector<int64_t>({experts, d_model, d_ff}),
          "w1 must have shape " + shape_text({experts, d_model, d_ff}) + ", got " +
              shape_text(iw1.shape));
  require(iw2.shape == std::vector<int64_t>({experts, d_ff, d_model}),
          "w2 must have shape " + shape_text({experts, d_ff, d_model}) + ", got " +
              shape_text(iw2.shape));
  require(experts <= kMoeMaxExperts, "experts must be at most " + std::to_string(kMoeMaxExperts) +
                                         ", got " + std::to_string(experts));
  const int64_t max_top_k = std::min(experts, kMoeMaxTopK);
  require(top_k >= 1 && top_k <= max_top_k, "top_k must be in [1, " + std::to_string(max_top_k) +
                                                "] for " + std::to_string(experts) +
                                                " experts, got " + std::to_string(top_k));
  const float* bias_data = nullptr;
  if (!gate_bias.is_none()) {
    const Input ibias = check_array(gate_bias, "gate_bias", 1);
    require(ibias.shape[0] == experts, "gate_bias must have " + std::to_string(experts) +
                                           " elements, got " + std::to_string(ibias.shape[0]));
    bias_data = ibias.data;
  }
  py::array_t<float> y(std::vector<py::ssize_t>{tokens, d_model});
  py::array_t<int32_t> idx(std::vector<py::ssize_t>{tokens, top_k});
  py::array_t<float> weights(std::vector<py::ssize_t>{tokens, top_k});
  kf_args args{};
  args.op = KF_OP_MOE;
  args.u.moe = {tokens,
                d_model,
                d_ff,
                experts,
                top_k,
                ix.data,
                igate.data,
                bias_data,
                iw1.data,
                iw2.data,
                y.mutable_data(),
                idx.mutable_data(),
                weights.mutable_data()};
  run(find_kernel(KF_OP_MOE, KF_EPI_NONE), args, threads);
  return {std::move(y), std::move(idx), std::move(weights)};
}

const char* op_name(kf_op op) {
  switch (op) {
    case KF_OP_GEMM:
      return "gemm";
    case KF_OP_ATTENTION:
      return "attention";
    case KF_OP_MOE:
      return "moe";
  }
  return "unknown";
}

std::vector<py::dict> kernels() {
  std::vector<py::dict> result;
  for (const LoadedFile& file : loaded_files()) {
    py::dict entry;
    entry["file"] = file.name;
    entry["problem_id"] = file.problem_id;
    entry["op"] = op_name(file.kernel.info().op);
    entry["schedule_hash"] = std::string(file.kernel.info().schedule_hash);
    result.push_back(entry);
  }
  return result;
}

py::dict kernel_for(const std::string& op_name, const std::string& epilogue_name) {
  kf_op op = KF_OP_GEMM;
  if (op_name == "attention") {
    op = KF_OP_ATTENTION;
  } else if (op_name == "moe") {
    op = KF_OP_MOE;
  } else if (op_name != "gemm") {
    throw py::value_error("unknown op '" + op_name + "': one of gemm, attention, moe");
  }
  const LoadedFile& file = find_kernel(op, parse_epilogue(epilogue_name));
  py::dict entry;
  entry["file"] = file.name;
  entry["problem_id"] = file.problem_id;
  entry["schedule_hash"] = std::string(file.kernel.info().schedule_hash);
  return entry;
}

}  // namespace

PYBIND11_MODULE(_native, m) {
  m.doc() = "The best-known generated kernels over float32 C-contiguous numpy arrays.";
  m.def("gemm", &gemm, py::arg("a"), py::arg("b"), py::arg("bias"), py::arg("epilogue"),
        py::arg("threads"));
  m.def("attention", &attention, py::arg("q"), py::arg("k"), py::arg("v"), py::arg("causal"),
        py::arg("threads"));
  m.def("moe", &moe, py::arg("x"), py::arg("w_gate"), py::arg("gate_bias"), py::arg("w1"),
        py::arg("w2"), py::arg("top_k"), py::arg("threads"));
  m.def("kernels", &kernels, "The loaded kernel libraries: file, problem id, op, schedule hash.");
  m.def("kernel_for", &kernel_for, py::arg("op"), py::arg("epilogue") = "none",
        "The library that serves an op (and a GEMM epilogue): file, problem id, schedule hash.");
  m.attr("MAX_THREADS") = kMaxThreads;
  m.attr("MOE_MAX_TOP_K") = kMoeMaxTopK;
  m.attr("MOE_MAX_EXPERTS") = kMoeMaxExperts;
}
