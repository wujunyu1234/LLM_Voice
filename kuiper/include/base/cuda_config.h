#ifndef BLAS_HELPER_H
#define BLAS_HELPER_H
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
namespace kernel {
struct CudaConfig {//cuda流管理封装
  cudaStream_t stream = nullptr;
  ~CudaConfig() {
    if (stream) {//主要为了析构自动销毁，避免内存泄漏
      cudaStreamDestroy(stream);
    }
  }
};
}  // namespace kernel
#endif  // BLAS_HELPER_H
