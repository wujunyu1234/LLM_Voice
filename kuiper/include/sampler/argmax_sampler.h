//
// Created by fss on 24-6-9.
//

#ifndef LLAMA_INFER_NON_SAMPLER_H
#define LLAMA_INFER_NON_SAMPLER_H
#include <base/base.h>
#include "sampler.h"
namespace sampler {
class ArgmaxSampler : public Sampler {//进行argmax采样
 public:
  explicit ArgmaxSampler(base::DeviceType device_type) : Sampler(device_type) {}//构造函数

  size_t sample(const float* logits, size_t size, void* stream) override;//进行采样
};
}  // namespace sampler
#endif  // LLAMA_INFER_NON_SAMPLER_H
