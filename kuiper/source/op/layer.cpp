#include "op/layer.h"
#include <base/cuda_config.h>
#include <glog/logging.h>
#include <cstdarg>
#include <numeric>
#include <utility>

namespace op {
BaseLayer::BaseLayer(base::DeviceType device_type, LayerType layer_type, base::DataType data_type,
                     std::string layer_name)
    : device_type_(device_type),
      layer_type_(layer_type),
      data_type_(data_type),
      layer_name_(std::move(layer_name)) {}//构造函数

base::DataType BaseLayer::data_type() const { return data_type_; }//数据类型

LayerType BaseLayer::layer_type() const { return layer_type_; }//算子类型

base::Status BaseLayer::set_weight(int32_t idx, const tensor::Tensor& weight) {
  return base::error::FunctionNotImplement();//未实现错误
}

base::Status BaseLayer::set_weight(int32_t idx, const std::vector<int32_t>& dims,
                                   const void* weight_ptr, base::DeviceType device_type) {
  return base::error::FunctionNotImplement();//未实现错误
}

const std::string& BaseLayer::get_layer_name() const { return layer_name_; }//算子名

void BaseLayer::set_layer_name(const std::string& layer_name) { layer_name_ = layer_name; }
base::DeviceType BaseLayer::device_type() const { return device_type_; }//设备名

void BaseLayer::set_device_type(base::DeviceType device_type) { device_type_ = device_type; }

Layer::Layer(base::DeviceType device_type, LayerType layer_type, std::string layer_name)
    : BaseLayer(device_type, layer_type, base::DataType::kDataTypeFp32, std::move(layer_name)) {}//没参数算子的构造函数

base::Status Layer::init() { return base::error::Success(); }

base::Status Layer::forward() { return base::error::FunctionNotImplement(""); }//未实现，子类中实现

base::Status Layer::check_tensor(const tensor::Tensor& tensor, base::DeviceType device_type,
                                 base::DataType data_type) const {//基础张量校验
  if (tensor.is_empty()) {//空以及数据设备类型
    return base::error::InvalidArgument("The tensor parameter is empty.");
  }
  if (tensor.device_type() != device_type) {
    return base::error::InvalidArgument("The tensor has a wrong device type.");
  }
  if (tensor.data_type() != data_type) {
    return base::error::InvalidArgument("The tensor has a wrong data type.");
  }
  return base::error::Success();
}
//对张量的数据和设备类型进行检查
base::Status Layer::check_tensor_with_dim(const tensor::Tensor& tensor,
                                          base::DeviceType device_type, base::DataType data_type,
                                          ...) const {//增强版维度校验
  std::va_list args;//读取可变参数
  if (tensor.is_empty()) {//检查是否为空
    return base::error::InvalidArgument("The tensor parameter is empty.");
  }
  if (tensor.device_type() != device_type) {//检查设备是否在
    return base::error::InvalidArgument("The tensor has a wrong device type.");
  }
  if (tensor.data_type() != data_type) {//检查数据是否在
    return base::error::InvalidArgument("The tensor has a wrong data type.");
  }

  va_start(args, data_type);//初始化参数列表，data_type是最后一个固定参数
  int32_t dims = tensor.dims_size();//逐个读取int参数
  for (int32_t i = 0; i < dims; ++i) {
    int32_t dim = va_arg(args, int32_t);//从参数列表中按照int32_t读取一个值
    if (dim != tensor.get_dim(i)) {//挨个检查
      return base::error::InvalidArgument("The tensor has a wrong dim in dim" + std::to_string(i));
    }
  }
  va_end(args);//清理参数列表
  return base::error::Success();
}

void Layer::set_input(int32_t idx, const tensor::Tensor& input) {
  CHECK_GE(idx, 0);//检查是否大于等于
  CHECK_LT(idx, inputs_.size());//检查是否小于
  this->inputs_.at(idx) = input;//在张量第idx个索引放入input
}

void Layer::set_output(int32_t idx, const tensor::Tensor& output) {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, outputs_.size());//范围检查
  this->outputs_.at(idx) = output;
}

const tensor::Tensor& Layer::get_input(int32_t idx) const {//返回值不可以修改
  CHECK_GE(idx, 0);
  CHECK_LT(idx, inputs_.size());//范围检查
  return inputs_.at(idx);
}

tensor::Tensor& Layer::get_input(int32_t idx) {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, inputs_.size());
  return inputs_.at(idx);
}

tensor::Tensor& Layer::get_output(int32_t idx) {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, outputs_.size());
  return outputs_.at(idx);
}

base::Status Layer::check() const {
  return base::error::FunctionNotImplement("The check function is not implement yet");//在后面实现，这里不实现
}

const tensor::Tensor& Layer::get_output(int32_t idx) const {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, outputs_.size());
  return outputs_.at(idx);
}

void Layer::reset_input_size(size_t size) { inputs_.resize(size); }//重置大小，可能会截断

void Layer::reset_output_size(size_t size) { outputs_.resize(size); }

void Layer::to_cuda() {//cpu转到gpu
  for (auto& input : inputs_) {//输入输出张量转为gpu
    if (!input.is_empty()) {
      input.to_cuda(cuda_config_ ? cuda_config_->stream : nullptr);
    }
  }
  for (auto& output : outputs_) {
    if (!output.is_empty()) {
      output.to_cuda(cuda_config_ ? cuda_config_->stream : nullptr);
    }
  }
}

void Layer::set_cuda_config(std::shared_ptr<kernel::CudaConfig> config) {
  if (!config) {
    return;
  }
  this->cuda_config_ = config;//配置cuda的流
}

std::shared_ptr<kernel::CudaConfig> Layer::cuda_config() const { return cuda_config_; }

size_t Layer::input_size() const { return inputs_.size(); }//返回大小

size_t Layer::output_size() const { return outputs_.size(); }

LayerParam::LayerParam(base::DeviceType device_type, LayerType layer_type, bool is_quant_layer,
                       std::string layer_name)
    : Layer(device_type, layer_type, std::move(layer_name)), is_quant_layer_(is_quant_layer) {}//带参数算子基类的构造函数，里面多了量化有关的参数

base::Status LayerParam::set_weight(int32_t idx, const tensor::Tensor& weight) {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, weights_.size());
  CHECK(weight.data_type() == base::DataType::kDataTypeFp32);//类型需要为float32类型
  if (!weight.is_empty()) {
    CHECK(weight.device_type() == device_type_);
  }
  weights_.at(idx) = weight;//防止权重
  return base::error::Success();
}

const tensor::Tensor& LayerParam::get_weight(int32_t idx) const {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, weights_.size());
  return weights_.at(idx);//获取权重
}

void LayerParam::to_cuda() {//将各个参数转为cuda存储
  Layer::to_cuda();//输入输出的数据转到cuda上
  for (auto& weight : weights_) {
    weight.to_cuda(cuda_config_ ? cuda_config_->stream : nullptr);//权重转到cuda上
  }
  if (!scales_.is_empty()) {//变化的尺度
    scales_.to_cuda(cuda_config_ ? cuda_config_->stream : nullptr);
  }
}

base::Status LayerParam::set_weight(int32_t idx, const std::vector<int32_t>& dims,
                                    const void* weight_ptr, base::DeviceType device_type) {//加载权重系数，第三个参数是外部传入的权重，第二个参数是维度权重
  CHECK_GE(idx, 0);
  CHECK_LT(idx, weights_.size());//检测索引有没有超出边界
  CHECK_NE(weight_ptr, nullptr);
  //计算数据大小
  size_t size = std::accumulate(dims.begin(), dims.end(), sizeof(float), std::multiplies<>());//计算权重张量总字节数
  std::shared_ptr<base::Buffer> buffer =
      std::make_shared<base::Buffer>(size, nullptr, const_cast<void*>(weight_ptr), true);//创建buffer,weight_ptr指向权重指针
  if (device_type != base::DeviceType::kDeviceUnknown) {
    buffer->set_device_type(device_type);//设置设备类型
  }

  if (!is_quant_layer_) {//不是量化的
    tensor::Tensor weight(base::DataType::kDataTypeFp32, dims);//将内存中权重数据封装到权重列表中
    weight.set_device_type(device_type);
    CHECK(weight.assign(buffer));//将数据挂载到tensor上面
    weights_.at(idx) = weight;//将tensor放入列表中
  } else {
    // is quant layer
    tensor::Tensor weight(base::DataType::kDataTypeInt8, dims);
    weight.set_device_type(device_type);
    CHECK(weight.assign(buffer));//将这个buffer赋值给这个算子
    weights_.at(idx) = weight;
    //如果是量化还需要设置比例
    const int32_t weight_size = static_cast<int32_t>(weight.size());//权重大小
    CHECK(weight_size % group_size_ == 0);

    int32_t scale_nums = weight_size / group_size_;//缩放因子的数量
    scales_ = tensor::Tensor{base::DataType::kDataTypeFp32, scale_nums, false, nullptr,
                             reinterpret_cast<float*>((int8_t*)weight_ptr + weight_size)};//这里面存储的是量化系数，放在weight后面
    scales_.set_device_type(device_type);
  }

  return base::error::Success();
}

void LayerParam::set_scales(const tensor::Tensor& scales) {
  CHECK(!scales.is_empty());
  this->scales_ = scales;//设置量化比例
}

void LayerParam::set_group_size(int32_t group_size) { this->group_size_ = group_size; }//设置量化组内大小

int32_t LayerParam::get_scale_num() const {
  CHECK(!scales_.is_empty());
  return static_cast<int32_t>(scales_.size());
}

void LayerParam::reset_weight_size(size_t size) { weights_.resize(size); }

size_t LayerParam::weight_size() const { return weights_.size(); }

base::Status Layer::forward(const tensor::Tensor& input1, const tensor::Tensor& output1) {//不同个数输入的实现
  this->set_input(0, input1);
  this->set_output(0, output1);
  return this->forward();
}

base::Status Layer::forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                            const tensor::Tensor& output1) {
  this->set_input(0, input1);//两个输入放到input中
  this->set_input(1, input2);

  this->set_output(0, output1);//输出放到output中
  return this->forward();//调用这个类实际的计算
}

base::Status Layer::forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                            const tensor::Tensor& input3, const tensor::Tensor& output1) {
  this->set_input(0, input1);
  this->set_input(1, input2);
  this->set_input(2, input3);

  this->set_output(0, output1);
  return this->forward();
}

base::Status Layer::forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                            const tensor::Tensor& input3, const tensor::Tensor& input4,
                            const tensor::Tensor& output1) {
  this->set_input(0, input1);
  this->set_input(1, input2);
  this->set_input(2, input3);
  this->set_input(3, input4);

  this->set_output(0, output1);
  return this->forward();
}

base::Status Layer::forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                            const tensor::Tensor& input3, const tensor::Tensor& input4,
                            const tensor::Tensor& input5, const tensor::Tensor& output1) {
  this->set_input(0, input1);
  this->set_input(1, input2);
  this->set_input(2, input3);
  this->set_input(3, input4);
  this->set_input(4, input5);

  this->set_output(0, output1);
  return this->forward();
}

tensor::Tensor& LayerParam::get_weight(int32_t idx) {//获取对应位置的权重
  CHECK_GE(idx, 0);
  CHECK_LT(idx, weights_.size());
  return weights_.at(idx);
}

}  // namespace op