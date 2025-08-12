#ifndef LLAMA_INFER_INCLUDE_OP_SWIGLU_H_
#define LLAMA_INFER_INCLUDE_OP_SWIGLU_H_
#include "layer.h"
namespace op {
class SwiGLULayer : public op::Layer {//SwiGLU激活函数
 public:
  explicit SwiGLULayer(base::DeviceType device_type, int32_t hidden_dim);//隐藏层维度

  base::Status check() const override;//检查

  base::Status forward() override;//计算

 private:
  int32_t hidden_dim_ = 0;
};
}  // namespace op
#endif  // LLAMA_INFER_INCLUDE_OP_SWIGLU_H_
