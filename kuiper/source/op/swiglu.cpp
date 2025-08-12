#include "op/swiglu.h"
#include "kernels/cpu/swiglu_kernel.h"
#include "kernels/kernels_interface.h"
#include "op/layer.h"
namespace op {
SwiGLULayer::SwiGLULayer(base::DeviceType device_type, int32_t hidden_dim)
    : Layer(device_type, op::LayerType::kLayerSwiGLU, "SwiGLU"), hidden_dim_(hidden_dim) {
  reset_input_size(2);//有两个输入维度
  reset_output_size(1);
}

base::Status SwiGLULayer::check() const {//检查输入输出张量
  base::Status status;
  const int32_t input_tensor_num = 2;//有两个输入张量
  for (int32_t i = 0; i < input_tensor_num; ++i) {
    status = check_tensor_with_dim(get_input(i), device_type_, data_type_, hidden_dim_);//维度检查
    if (!status) {
      LOG(ERROR) << "The input tensor " << std::to_string(i) << " error in the swiglu layer.";
      return status;
    }
  }

  status = check_tensor_with_dim(get_output(0), device_type_, data_type_, hidden_dim_);//维度检查
  if (!status) {
    LOG(ERROR) << "The output tensor error in the swiglu layer.";
    return status;
  }
  return base::error::Success();
}

base::Status SwiGLULayer::forward() {//swiglu算子的计算
  auto status = check();
  if (!status) {
    return status;
  }
  auto input1 = this->get_input(0);//配置输入输出参数
  auto input2 = this->get_input(1);
  auto output = this->get_output(0);
  if (device_type_ == base::DeviceType::kDeviceCUDA) {//cuda要检查配置是否存在
    CHECK(cuda_config_ != nullptr);
  }
  kernel::get_swiglu_kernel(device_type_)(input1, input2, output,
                                          cuda_config_ ? cuda_config_->stream : nullptr);//跟据不同的设备类型选择不同的核
  return base::error::Success();
}

}  // namespace op
