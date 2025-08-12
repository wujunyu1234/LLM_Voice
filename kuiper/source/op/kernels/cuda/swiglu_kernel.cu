#include <tensor/tensor.h>
#include "swiglu_kernel.cuh"
namespace kernel {
__global__ void swiglu_kernel_cu_fp32(int size, const float* in1, const float* in2, float* out) {//swiglu核函数
  int tid = threadIdx.x;//线程在块内的索引
  int idx = threadIdx.x + blockDim.x * blockIdx.x;//线程号加上块维度乘以块索引
  if (idx >= size) {//越界检查
    return;
  }
  extern __shared__ float shared_mem[];//动态共享内存声明，在之前就创建的
  float* smem1 = shared_mem;//加入共享内存是为了减少全局内存访问延迟，直接从全局内存中读，延迟较高，后续存在多次调用就会减少延迟。
  float* smem2 = shared_mem + blockDim.x;
  //这样做是为了减少全局内存的重复访问，适合多次访问数据的复杂操作。
  smem1[tid] = in1[idx];//共享内存分别存储input1和input2对应位置的
  smem2[tid] = in2[idx];
  __syncthreads();

  float value = 1.0f / (1.0f + exp(-smem1[tid]));//共享内存中取数据
  smem1[tid] = smem1[tid] * value;

  out[idx] = smem1[tid] * smem2[tid];//计算
}

void swiglu_kernel_cu(const tensor::Tensor& input1, const tensor::Tensor& input2,
                      const tensor::Tensor& output, void* stream) {//cuda计算
  CHECK_EQ(input1.is_empty(), false);//输入输出检查
  CHECK(input1.device_type() == base::DeviceType::kDeviceCUDA);

  CHECK_EQ(input2.is_empty(), false);
  CHECK(input2.device_type() == base::DeviceType::kDeviceCUDA);

  CHECK_EQ(output.is_empty(), false);
  CHECK(output.device_type() == base::DeviceType::kDeviceCUDA);

  int size = static_cast<int32_t>(input1.size());//输入大小
  int threads = 128;//每个线程块128线程
  int blocks = (size + threads - 1) / threads;//设置线程块，应该是确保每一个数都有对应线程处理
  const size_t shmem = threads * sizeof(float) * 2;//每个线程块的共享内存
  if (!stream) {
    swiglu_kernel_cu_fp32<<<blocks, threads, shmem>>>(
        size, input1.ptr<float>(), input2.ptr<float>(), const_cast<float*>(output.ptr<float>()));
  } else {
    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    swiglu_kernel_cu_fp32<<<blocks, threads, shmem, stream_>>>(
        size, input1.ptr<float>(), input2.ptr<float>(), const_cast<float*>(output.ptr<float>()));
  }
}
}  // namespace kernel