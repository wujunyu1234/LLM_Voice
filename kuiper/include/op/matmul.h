//
// Created by hello on 2024/5/2.
//

#ifndef KUIPER_INCLUDE_OP_MATMUL_H_
#define KUIPER_INCLUDE_OP_MATMUL_H_
#include <base/cuda_config.h>
#include "layer.h"
namespace op {
class MatmulLayer : public LayerParam {//实现矩阵乘法类
 public:
  explicit MatmulLayer(base::DeviceType device_type, int32_t dim0, int32_t dim1,
                       bool is_quant_layer = false, bool has_bias = false);//构造函数，矩阵乘法维度，量化，是否有偏置

  base::Status check() const override;//检查是否合法

  base::Status forward() override;//前向计算

  base::Status set_bias(int32_t idx, int32_t& dims, const void* bias_ptr,
                          base::DeviceType device_type);//设定偏置数据

  tensor::Tensor& get_bias(int32_t idx);//获取偏置

  const tensor::Tensor& get_bias(int32_t idx) const;

  void to_cuda() override;//将数据移动到cuda上

 private:
  int32_t dim0_ = 0;//输入矩阵行数
  int32_t dim1_ = 0;//输入矩阵列数
  bool has_bias_ = false;//是否有偏置
  std::vector<tensor::Tensor> bias_;//存储偏置数据
};
}  // namespace op
#endif  // KUIPER_INCLUDE_OP_MATMUL_H_
