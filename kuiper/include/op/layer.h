#ifndef KUIPER_INCLUDE_OP_LAYER_H_
#define KUIPER_INCLUDE_OP_LAYER_H_
#include <base/cuda_config.h>
#include <string>
#include <vector>
#include "base/base.h"
#include "tensor/tensor.h"

namespace op {
class Layer;
enum class LayerType : uint8_t {//标记不同层的类型
  kLayerUnknown = 0,
  kLayerLinear = 1,
  kLayerEncode = 2,
  kLayerEmbedding = 3,
  kLayerRMSNorm = 4,
  kLayerMatmul = 5,
  kLayerRoPe = 6,
  kLayerMHA = 7,
  kLayerSoftmax = 8,
  kLayerAdd = 9,
  kLayerSwiGLU = 10,
};

class BaseLayer {//算子基类
 public:
  explicit BaseLayer(base::DeviceType device_type, LayerType layer_type, base::DataType data_type,
                     std::string layer_name = "");//设备类型、层类型、数据类型、类名

  base::DataType data_type() const;//数据类型

  LayerType layer_type() const;//获取算子类型

  virtual base::Status init() = 0;//初始化

  virtual base::Status forward() = 0;//进行计算，根据不同的输入

  virtual base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& output1) = 0;

  virtual base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                               const tensor::Tensor& output1) = 0;

  virtual base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                               const tensor::Tensor& input3, const tensor::Tensor& output1) = 0;

  virtual base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                               const tensor::Tensor& input3, const tensor::Tensor& input4,
                               const tensor::Tensor& output1) = 0;

  virtual base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                               const tensor::Tensor& input3, const tensor::Tensor& input4,
                               const tensor::Tensor& input5, const tensor::Tensor& output1) = 0;

  virtual void set_input(int32_t idx, const tensor::Tensor& input) = 0;//设置输入输出张量

  virtual void set_output(int32_t idx, const tensor::Tensor& output) = 0;

  virtual size_t input_size() const = 0;//输入输出大小

  virtual size_t output_size() const = 0;

  virtual base::Status check() const = 0;

  virtual tensor::Tensor& get_input(int32_t idx) = 0;//获取对应索引的输入输出

  virtual tensor::Tensor& get_output(int32_t idx) = 0;

  virtual const tensor::Tensor& get_input(int32_t idx) const = 0;

  virtual const tensor::Tensor& get_output(int32_t idx) const = 0;

  virtual base::Status set_weight(int32_t idx, const tensor::Tensor& weight);//对应索引位置上设置权重张量

  virtual base::Status set_weight(int32_t idx, const std::vector<int32_t>& dims,
                                  const void* weight_ptr,
                                  base::DeviceType device_type = base::DeviceType::kDeviceUnknown);//在内部建立权重张量

  const std::string& get_layer_name() const;//返回层的名字

  void set_layer_name(const std::string& layer_name);//设置层的名字

  base::DeviceType device_type() const;//获取设备类型

  void set_device_type(base::DeviceType device_type);//设置设备类型

 protected:
  std::string layer_name_;//层名
  LayerType layer_type_ = LayerType::kLayerUnknown;//层类型
  base::DataType data_type_ = base::DataType::kDataTypeUnknown;//层数据类型
  base::DeviceType device_type_ = base::DeviceType::kDeviceUnknown;
};

class Layer : public BaseLayer {//不带参数的派生算子类
 public:
  explicit Layer(base::DeviceType device_type, LayerType layer_type, std::string layer_name = "");
  //构造函数
  base::Status init() override;

  base::Status check_tensor(const tensor::Tensor& tensor, base::DeviceType device_type,
                            base::DataType data_type) const;//检验张量的数据格式和设备

  base::Status check_tensor_with_dim(const tensor::Tensor& tensor, base::DeviceType device_type,
                                     base::DataType data_type, ...) const;//进行维度验证

  base::Status check() const override;

  base::Status forward() override;//forward是每一个算子都要写的

  base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& output1) override;

  base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                       const tensor::Tensor& output1) override;

  base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                       const tensor::Tensor& input3, const tensor::Tensor& output1) override;

  base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                       const tensor::Tensor& input3, const tensor::Tensor& input4,
                       const tensor::Tensor& output1) override;

  base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                       const tensor::Tensor& input3, const tensor::Tensor& input4,
                       const tensor::Tensor& input5, const tensor::Tensor& output1) override;

  void set_input(int32_t idx, const tensor::Tensor& input) override;//传入输入变量，两个变量是张量索引和具体张量

  void set_output(int32_t idx, const tensor::Tensor& output) override;//传入输出

  const tensor::Tensor& get_input(int32_t idx) const override;//获取输入(无法修改)

  const tensor::Tensor& get_output(int32_t idx) const override;//获取输出

  tensor::Tensor& get_input(int32_t idx) override;

  tensor::Tensor& get_output(int32_t idx) override;

  size_t input_size() const override;//获取输入的个数

  size_t output_size() const override;//获取输出的个数

  void reset_input_size(size_t size);//重置输入容器的大小

  void reset_output_size(size_t size);

  virtual void to_cuda();//可能是将cpu上数据迁移到gpu上

  void set_cuda_config(std::shared_ptr<kernel::CudaConfig> config);//配置cuda流信息

  std::shared_ptr<kernel::CudaConfig> cuda_config() const;//获取cuda流配置

 protected:
  std::vector<tensor::Tensor> inputs_;//存放输出输入张量的数组
  std::vector<tensor::Tensor> outputs_;
  std::shared_ptr<kernel::CudaConfig> cuda_config_;
};

class LayerParam : public Layer {//带参数的算子类实现，继承自不带参的
 public:
  explicit LayerParam(base::DeviceType device_type, LayerType layer_type,
                      bool is_quant_layer = false, std::string layer_name = "");//构造函数

  size_t weight_size() const;//获取权重个数

  void reset_weight_size(size_t size);//重置权重次数

  tensor::Tensor& get_weight(int32_t idx);//获取权重

  const tensor::Tensor& get_weight(int32_t idx) const;//获取的权重不可以修改

  void to_cuda() override;//迁移到gpu

  base::Status set_weight(int32_t idx, const tensor::Tensor& weight) override;//设置权重

  base::Status set_weight(int32_t idx, const std::vector<int32_t>& dims, const void* weight_ptr,
                          base::DeviceType device_type = base::DeviceType::kDeviceUnknown) override;

  void set_scales(const tensor::Tensor& scales);//设置量化缩放因子

  void set_group_size(int32_t group_size);//设置量化的group数

  int32_t get_scale_num() const;//获取量化缩放因子

 protected:
  int32_t group_size_ = 0;
  bool is_quant_layer_ = false;
  tensor::Tensor scales_;
  std::vector<tensor::Tensor> weights_;//用来存放权重张量
};
}  // namespace op
#endif  // KUIPER_INCLUDE_OP_LAYER_H_
