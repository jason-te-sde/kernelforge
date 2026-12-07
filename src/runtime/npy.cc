#include "runtime/npy.h"

#include <cstddef>
#include <fstream>
#include <string>

#include "runtime/error.h"

namespace kf {
namespace {

std::string shape_text(const std::vector<int64_t>& shape) {
  std::string text = "(";
  for (size_t i = 0; i < shape.size(); ++i) {
    text += std::to_string(shape[i]);
    if (shape.size() == 1) text += ",";
    if (i + 1 < shape.size()) text += ", ";
  }
  return text + ")";
}

void write_bytes(const std::filesystem::path& path, const char* descr, const void* data,
                 size_t count, size_t element_size, const std::vector<int64_t>& shape) {
  size_t expected = 1;
  for (int64_t d : shape) {
    if (d < 0) throw Error("write_npy: negative dimension in shape for " + path.string());
    expected *= static_cast<size_t>(d);
  }
  if (expected != count) {
    throw Error("write_npy: shape " + shape_text(shape) + " holds " + std::to_string(expected) +
                " elements but " + std::to_string(count) + " were given for " + path.string());
  }
  std::string header = std::string("{'descr': '") + descr + "', 'fortran_order': False, " +
                       "'shape': " + shape_text(shape) + ", }";
  // The magic string, version and length field take 10 bytes; pad so that the data starts on a
  // multiple of 64, and end the header with a newline.
  const size_t unpadded = 10 + header.size() + 1;
  header.append((64 - unpadded % 64) % 64, ' ');
  header += '\n';

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw Error("write_npy: cannot open " + path.string() + " for writing");
  const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', '\x01', '\x00'};
  out.write(magic, sizeof magic);
  const char length[2] = {static_cast<char>(header.size() & 0xFF),
                          static_cast<char>((header.size() >> 8) & 0xFF)};
  out.write(length, sizeof length);
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  out.write(static_cast<const char*>(data), static_cast<std::streamsize>(count * element_size));
  out.flush();
  if (!out) throw Error("write_npy: failed while writing " + path.string());
}

}  // namespace

void write_npy(const std::filesystem::path& path, std::span<const float> data,
               const std::vector<int64_t>& shape) {
  write_bytes(path, "<f4", data.data(), data.size(), sizeof(float), shape);
}

void write_npy(const std::filesystem::path& path, std::span<const double> data,
               const std::vector<int64_t>& shape) {
  write_bytes(path, "<f8", data.data(), data.size(), sizeof(double), shape);
}

void write_npy(const std::filesystem::path& path, std::span<const int32_t> data,
               const std::vector<int64_t>& shape) {
  write_bytes(path, "<i4", data.data(), data.size(), sizeof(int32_t), shape);
}

}  // namespace kf
