#ifndef KUIPER_INCLUDE_OP_RMSNORM_H_
#define KUIPER_INCLUDE_OP_RMSNORM_H_
#include "layer.h"
namespace op {
class RmsNormLayer : public LayerParam {//实现； 一种RMS归一化层
 public:
  explicit RmsNormLayer(base::DeviceType device_type, int32_t dim);

  base::Status check() const override;//维度检查

  base::Status forward() override;//计算

 private:
  int32_t dim_ = 0;
};
}  // namespace op
#endif  // KUIPER_INCLUDE_OP_RMSNORM_H_
