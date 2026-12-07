#ifndef KF_RUNTIME_NPY_H
#define KF_RUNTIME_NPY_H

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace kf {

// Writes a C-ordered, little-endian NumPy .npy file (format version 1.0) that numpy.load reads.
// Throws kf::Error when the shape does not match the element count or the file cannot be written.
void write_npy(const std::filesystem::path& path, std::span<const float> data,
               const std::vector<int64_t>& shape);
void write_npy(const std::filesystem::path& path, std::span<const double> data,
               const std::vector<int64_t>& shape);
void write_npy(const std::filesystem::path& path, std::span<const int32_t> data,
               const std::vector<int64_t>& shape);

}  // namespace kf

#endif  // KF_RUNTIME_NPY_H
