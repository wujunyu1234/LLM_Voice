#ifndef KUIPER_INCLUDE_OP_ADD_H
#define KUIPER_INCLUDE_OP_ADD_H
#include "base/base.h"
#include "layer.h"
namespace op {
class VecAddLayer : public Layer {//向量加法层
 public:
  explicit VecAddLayer(base::DeviceType device_type);//指定计算机设备类型

  base::Status check() const override;//检查层的配置是否有效

  base::Status forward() override;//进行计算
};
}  // namespace op
#endif  // KUIPER_INCLUDE_OP_ADD_H