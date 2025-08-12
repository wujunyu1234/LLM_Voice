#include "add_kernel.cuh"

namespace kernel {
__global__ void add_kernel_cu_fp32(int32_t size, const float* in1, const float* in2, float* out) {
  int32_t tid = threadIdx.x + blockDim.x * blockIdx.x;//线程id+块id乘块大小
  if (tid >= size) {
    return;//超过之村
  }
  float in_val1 = in1[tid];//取出对应元素并加上
  float in_val2 = in2[tid];
  out[tid] = in_val1 + in_val2;
}

void add_kernel_cu(const tensor::Tensor& input1, const tensor::Tensor& input2,
                   const tensor::Tensor& output, void* stream) {
  CHECK_EQ(input1.is_empty(), false);//检测非空
  CHECK_EQ(input2.is_empty(), false);
  CHECK_EQ(output.is_empty(), false);
  int32_t size = static_cast<int32_t>(input1.size());//输入大小
  CHECK_EQ(size, input2.size());
  CHECK_EQ(size, output.size());
  int32_t thread_num = 512;//线程数
  int32_t block_num = (size + thread_num - 1) / thread_num;//分块，确保每个数都有线程对应
  if (stream) {//cuda流可以实现异步调用
    cudaStream_t stream_ = static_cast<CUstream_st*>(stream);//转为cuda流类型
    add_kernel_cu_fp32<<<block_num, thread_num, 0, stream_>>>(
        size, input1.ptr<float>(), input2.ptr<float>(), const_cast<float*>(output.ptr<float>()));//<<<>>>cuda核函数调用方法 分别是块数，块中的线程数，共享内存大小，指定流
  } else {
    add_kernel_cu_fp32<<<block_num, thread_num>>>(size, input1.ptr<float>(), input2.ptr<float>(),
                                                  const_cast<float*>(output.ptr<float>()));
  }
}
}  // namespace kernel
