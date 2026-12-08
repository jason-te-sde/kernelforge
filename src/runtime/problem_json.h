#ifndef KF_RUNTIME_PROBLEM_JSON_H
#define KF_RUNTIME_PROBLEM_JSON_H

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "kf/abi.h"
#include "runtime/reference.h"

namespace kf {

// The members of a flat JSON object (no nesting): a string value without its quotes, anything else
// as its raw text. Throws kf::Error, quoting `text`, when it is not such an object.
std::map<std::string, std::string> parse_flat_object(const std::string& text);

// A problem as the Python side writes it, e.g.
//   {"op": "gemm", "m": 2048, "n": 2048, "k": 2048, "epilogue": "bias_gelu"}
//   {"op": "attention", "heads": 8, "seq_len": 2048, "head_dim": 64, "causal": false}
// Only GEMM and attention are supported so far: another op throws kf::Error naming it. The member
// that matches `op` is the one that holds the problem.
struct ProblemSpec {
  kf_op op;
  GemmDesc gemm{};
  AttentionDesc attention{};
};

ProblemSpec parse_problem(const std::string& json);

// The problem as JSON text that parse_problem reads back.
std::string problem_json(const ProblemSpec& spec);

// A file-name-safe id that matches kernelforge.problems.problem_id: gemm-<m>x<n>x<k>-<epilogue> or
// attention-h<heads>-l<seq_len>-d<head_dim>-<causal|noncausal>.
std::string problem_id(const ProblemSpec& spec);

// The three small shapes every kernel must also get right (the same as the Python
// validation_shapes): everything but the sizes is kept.
std::vector<ProblemSpec> validation_shapes(const ProblemSpec& spec);

}  // namespace kf

#endif  // KF_RUNTIME_PROBLEM_JSON_H
