#include "emb_kernel.cuh"
namespace kernel {
__global__ void emb_kernel_cu_fp32(int32_t vocab_size, int32_t token_num, int32_t weight_dim,
                                   const int32_t* input_ptr, const float* weight_ptr,
                                   float* output_ptr) {//embbing的核函数
  int32_t token_idx = blockIdx.x;//块数
  if (token_idx >= token_num) {//不超过token总数
    return;
  }
  int32_t token = input_ptr[token_idx];//获取token
  if (token >= vocab_size) {//如果大于词表大小，表示不对
    return;
  }

  float* output_ptr_start = output_ptr + token_idx * weight_dim;//输出位置
  const float* weight_ptr_start = weight_ptr + token * weight_dim;//在词表中的位置
  //这个时候已经找到对应行了，要用一个块的多线程进行处理，就是数据赋值。
  for (int32_t i = threadIdx.x; i < weight_dim; i += blockDim.x) {//尺度是块中线程大小，这样可以多线程运行，数据过多的话一个块可能会运行多个数据。
    output_ptr_start[i] = weight_ptr_start[i];
  }
}

void emb_kernel_cu(const tensor::Tensor& input, const tensor::Tensor& weight,
                   const tensor::Tensor& output, int32_t vocab_size, void* stream) {
  tensor::Tensor input_cu;
  if (input.device_type() != base::DeviceType::kDeviceCUDA) {//确保输入数据在cuda上
    input_cu = input.clone();
    input_cu.to_cuda();
  }
  const int32_t input_num = static_cast<int32_t>(input.size());//获取大小
  const int32_t weight_dim = weight.get_dim(1);//维度信息
  CHECK(weight.device_type() == output.device_type());
  CHECK(output.device_type() == base::DeviceType::kDeviceCUDA);

  constexpr int32_t max_seq_len = 512;//线程块大小，就说明输入最多有512个token
  constexpr int32_t thread_num = 128;//块中线程大小
  int32_t* in_ptr = input_cu.ptr<int32_t>();//获取指针
  float* wei_ptr = const_cast<float*>(weight.ptr<float>());
  float* out_ptr = const_cast<float*>(output.ptr<float>());
  if (stream) {//有额外的流会异步执行
    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    emb_kernel_cu_fp32<<<max_seq_len, thread_num, 0, stream_>>>(vocab_size, input_num, weight_dim,
                                                                in_ptr, wei_ptr, out_ptr);//词表大小
  } else {
    emb_kernel_cu_fp32<<<max_seq_len, thread_num>>>(vocab_size, input_num, weight_dim, in_ptr,
                                                    wei_ptr, out_ptr);
  }
}
}  // namespace kernel