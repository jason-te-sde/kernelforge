// A stand-in generated library for the loader tests. KF_FAKE_ABI is the abi_version it reports;
// KF_FAKE_NO_KERNEL leaves out kf_kernel_v1.
#include "kf/abi.h"

#ifndef KF_FAKE_ABI
#define KF_FAKE_ABI 1u
#endif

extern "C" {

#ifndef KF_FAKE_NO_KERNEL
int kf_kernel_v1(const kf_args*, kf_pool*, const kf_pool_api*) { return 0; }
#endif

const kf_kernel_info* kf_kernel_info_v1(void) {
  static const kf_kernel_info info = {KF_FAKE_ABI, KF_OP_GEMM, "fake", "0"};
  return &info;
}

int64_t kf_workspace_bytes_v1(const kf_args*) { return 0; }

}  // extern "C"
