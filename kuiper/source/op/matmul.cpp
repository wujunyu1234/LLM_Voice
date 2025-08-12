#include "op/matmul.h"
#include "kernels/cpu/matmul_kernel.h"
#include "kernels/kernels_interface.h"
namespace op {
MatmulLayer::MatmulLayer(base::DeviceType device_type, int32_t dim0, int32_t dim1,
                         bool is_quant_layer, bool has_bias)//构造函数
    : LayerParam(device_type, LayerType::kLayerMatmul, is_quant_layer, "Matmul"),//这里set_weight里面有设置相关量化值的
      dim0_(dim0),//维度等信息
      dim1_(dim1),
      has_bias_(has_bias) {
  reset_input_size(1);//权重、输入、输出都是一个
  reset_output_size(1);
  reset_weight_size(1);
  if (has_bias_) {//是否有偏置
    bias_.resize(1);
  }
}

base::Status MatmulLayer::check() const {
  auto status = check_tensor_with_dim(get_input(0), device_type_, data_type_, dim1_);//检查输入张量
  if (!status) {
    LOG(ERROR) << "The input tensor error in the matmul layer.";
    return status;
  }

  if (!is_quant_layer_) {
    status = check_tensor_with_dim(get_weight(0), device_type_, data_type_, dim0_, dim1_);//非量化情况检查权重
    if (!status) {
      LOG(ERROR) << "The weight tensor error in the matmul layer.";
      return status;
    }
  } else {
    status = check_tensor_with_dim(get_weight(0), device_type_, base::DataType::kDataTypeInt8,
                                   dim0_, dim1_);//量化情况数据就变成了int8
    if (!status) {
      LOG(ERROR) << "The weight tensor error in the matmul layer.";
      return status;
    }
  }

  if (is_quant_layer_) {
    status = check_tensor_with_dim(scales_, device_type_, base::DataType::kDataTypeFp32, scales_.size());//检查量化缩放因子
    if (!status) {
      LOG(ERROR) << "The scale tensor error in the matmul layer.";
      return status;
    }
  }

  status = check_tensor_with_dim(get_output(0), device_type_, data_type_, dim0_);//检测输出大小
  if (!status) {
    LOG(ERROR) << "The output tensor error in the matmul layer.";
    return status;
  }
  return base::error::Success();
}

base::Status MatmulLayer::forward() {//算子进行计算
  auto status = check();//进行检查
  if (!status) {
    return status;
  }
  if (device_type_ == base::DeviceType::kDeviceCUDA) {//cuda设备检查
    CHECK(cuda_config_ != nullptr);
  }
  if (is_quant_layer_) {//是否是量化
    kernel::get_matmul_kernel_quant8(device_type_)(get_input(0), get_weight(0), get_output(0),
                                                   group_size_, scales_,
                                                   cuda_config_ ? cuda_config_.get() : nullptr);
  } else {
    kernel::get_matmul_kernel(device_type_)(get_input(0), get_weight(0), get_output(0), 1.f,
                                            cuda_config_ ? cuda_config_.get() : nullptr);//需要根据不同类型返回不同的算子，然后再进行计算
  }

  if (has_bias_) {//如果有偏置，要执行加法
    kernel::get_add_kernel(device_type_)(get_output(0), get_bias(0), get_output(0),
                                            cuda_config_ ? cuda_config_->stream : nullptr);
  }

  return base::error::Success();
}

base::Status MatmulLayer::set_bias(int32_t idx, int32_t& dim, const void* bias_ptr,
                                   base::DeviceType device_type) {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, bias_.size());//根据索引
  CHECK_NE(bias_ptr, nullptr);

  size_t size = dim * sizeof(float);//这就是大小
  std::shared_ptr<base::Buffer> buffer =
      std::make_shared<base::Buffer>(size, nullptr, const_cast<void*>(bias_ptr), true);//创建buffer，在外面分配，不是在内部进行分配
  if (device_type != base::DeviceType::kDeviceUnknown) {
    buffer->set_device_type(device_type);//设置设备类型
  }

  if (!is_quant_layer_) {//非量化骗着
    tensor::Tensor bias(base::DataType::kDataTypeFp32, dim);
    bias.set_device_type(device_type);
    CHECK(bias.assign(buffer));//将buffer绑定进tensor里面
    // LOG(INFO) << "bias:" << bias.index<float>(0);
    bias_.at(idx) = bias;//放到指定的偏置里面
  } else {//如果有偏置可能量化相关参数就放在偏置数据后面
    // is quant layer
    tensor::Tensor bias(base::DataType::kDataTypeInt8, dim);//非量化就是数据类型不一样
    bias.set_device_type(device_type);
    CHECK(bias.assign(buffer));
    bias_.at(idx) = bias;

    const int32_t bias_size = static_cast<int32_t>(bias.size());
    CHECK(bias_size % group_size_ == 0);//每组多少个

    int32_t scale_nums = bias_size / group_size_;
    scales_ = tensor::Tensor{base::DataType::kDataTypeFp32, scale_nums, false, nullptr,
                             reinterpret_cast<float*>((int8_t*)bias_ptr + bias_size)};//创建量化比例,为什么在这里设定量化比例？，可能处理前必须设置bias
    scales_.set_device_type(device_type);//这个scale
  }

  return base::error::Success();
}

tensor::Tensor& MatmulLayer::get_bias(int32_t idx) {//根据位置获取偏置
  CHECK_GE(idx, 0);
  CHECK_LT(idx, bias_.size());
  return bias_.at(idx);
}

const tensor::Tensor& MatmulLayer::get_bias(int32_t idx) const {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, bias_.size());
  return bias_.at(idx);
}

void MatmulLayer::to_cuda() {
  LayerParam::to_cuda();//将权重等信息转为cuda
  if (has_bias_) {
    for (auto& bias : bias_) {//将偏置数据转换为gpu类型。
      bias.to_cuda(cuda_config_ ? cuda_config_->stream : nullptr);
    }
  }
}

}  // namespace op