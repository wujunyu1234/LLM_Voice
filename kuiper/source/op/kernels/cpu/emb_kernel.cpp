#include "emb_kernel.h"
namespace kernel {

void emb_kernel_normal(const tensor::Tensor& input, const tensor::Tensor& weight,
                       const tensor::Tensor& output, int32_t vocab_size, void* stream) {
  CHECK(!input.is_empty());//确保非空
  CHECK(!weight.is_empty());
  const int32_t input_num = static_cast<int32_t>(input.size());//获取token的数量
  const int32_t weight_dim = weight.get_dim(1);//嵌入维度
  CHECK(weight.device_type() == output.device_type());
  CHECK(input.device_type() == base::DeviceType::kDeviceCPU);

  const auto allocator = base::CPUDeviceAllocatorFactory::get_instance();//cpu内存分配器
  for (int32_t i = 0; i < input_num; ++i) {
    int32_t token = *input.ptr<int32_t>(i);//获取当前token id
    if (token > vocab_size) {//边界检查
      LOG(FATAL) << "Token index is greater than vocab size.";
    } else {
      float* dest_ptr = const_cast<float*>(output.ptr<float>(i * weight_dim));//计算输入输出内存位置
      float* src_ptr = const_cast<float*>(weight.ptr<float>(token * weight_dim));
      if (weight.device_type() == base::DeviceType::kDeviceCPU) {
        allocator->memcpy(src_ptr, dest_ptr, weight_dim * sizeof(float),
                          base::MemcpyKind::kMemcpyCPU2CPU);//直接进行内存的拷贝
      } else {
        LOG(FATAL) << "Unknown device type of weight tensor in the embedding layer.";
      }
    }
  }
}

}  // namespace kernel