#include "op/add.h"
#include "kernels/kernels_interface.h"
namespace op {
VecAddLayer::VecAddLayer(base::DeviceType device_type)
    : Layer(device_type, LayerType::kLayerAdd, "Add") {
  reset_input_size(2);//设置2个输入张量
  reset_output_size(1);
}

base::Status VecAddLayer::check() const {//检测数据参数的合法性
  tensor::Tensor input1 = this->get_input(0);//获取输入张量
  tensor::Tensor input2 = this->get_input(1);
  int32_t size = input1.size();//input1大小为尺寸
  base::Status status;
  status = check_tensor_with_dim(input1, device_type_, data_type_, size);//下面是检查三个张量的合法性
  if (!status) {
    LOG(ERROR) << "The input tensor 1 error in the add layer.";
    return status;
  }

  status = check_tensor_with_dim(input2, device_type_, data_type_, size);
  if (!status) {
    LOG(ERROR) << "The input tensor 2 error in the add layer.";
    return status;
  }

  status = check_tensor_with_dim(get_output(0), device_type_, data_type_, size);//检测数据的数据类型
  if (!status) {
    LOG(ERROR) << "The output tensor error in the add layer.";
    return status;
  }
  return base::error::Success();
}

base::Status VecAddLayer::forward() {//相对于前向传播
  auto status = this->check();//进行检查
  if (!status) {//没通过就直接返回
    return status;
  }
  auto input1 = this->get_input(0);//获得输入与输出参数
  auto input2 = this->get_input(1);
  auto output = this->get_output(0);
  if (device_type_ == base::DeviceType::kDeviceCUDA) {
    CHECK(cuda_config_ != nullptr);//配置流检查
  }
  //实际算子实现
  kernel::get_add_kernel(device_type_)(input1, input2, output,
                                       cuda_config_ ? cuda_config_->stream : nullptr);
  return base::error::Success();
}

}  // namespace op