#include "op/rmsnorm.h"
#include <cuda_runtime_api.h>
#include <armadillo>
#include "kernels/cpu/rmsnorm_kernel.h"
#include "kernels/kernels_interface.h"
namespace op {
RmsNormLayer::RmsNormLayer(base::DeviceType device_type, int32_t dim)
    : LayerParam(device_type, LayerType::kLayerRMSNorm, false, "RMSNorm"), dim_(dim) {
  reset_input_size(1);//输入、输出、权重都是一个张量
  reset_output_size(1);
  reset_weight_size(1);
}

base::Status RmsNormLayer::forward() {//rmsnorm的前向传播
  auto status = check();//进行检查
  if (!status) {
    return status;
  }
  auto input = this->get_input(0);
  auto weight = this->get_weight(0);//获取权重张量
  auto output = this->get_output(0);
  if (device_type_ == base::DeviceType::kDeviceCUDA) {
    CHECK(cuda_config_ != nullptr);
  }
  if (input.dims_size() == 1) {//下面会根据不同的设备类型实现不同的算子实现
    kernel::get_rmsnorm_kernel(device_type_)(input, weight, output,
                                             cuda_config_ ? cuda_config_->stream : nullptr);
  } else {
    kernel::get_rmsnorm_dim_kernel(device_type_)(input, weight, output, dim_,
                                                 cuda_config_ ? cuda_config_->stream : nullptr);
  }

  return base::error::Success();
}

base::Status RmsNormLayer::check() const {//检查张量的合法性
  int32_t dim_size = get_input(0).dims_size();//输入张量的维度数量
  if (dim_size > 1) {
    int dim_head_size = get_input(0).get_dim(dim_size - 1);//最后一维的维度
    if (dim_head_size == dim_) {//要等于dim_
      return base::error::Success();
    } else {
      return base::error::InvalidArgument("The tensor has a wrong dim in dim -1");
    }
  } else {//只有一行
    auto status = check_tensor_with_dim(get_input(0), device_type_, data_type_, dim_);
    if (!status) {
      LOG(ERROR) << "The input tensor error in the rmsnorm layer.";
      return status;
    }

    status = check_tensor_with_dim(get_weight(0), device_type_, data_type_, dim_);//权重检查
    if (!status) {
      LOG(ERROR) << "The weight tensor error in the rmsnorm layer.";
      return status;
    }

    status = check_tensor_with_dim(get_output(0), device_type_, data_type_, dim_);//输出检查
    if (!status) {
      LOG(ERROR) << "The output tensor error in the rmsnorm layer.";
      return status;
    }
    return base::error::Success();
  }
}

}  // namespace op