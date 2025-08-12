#include "sampler/argmax_sampler.h"
#include <algorithm>
#include "../op/kernels/cuda/argmax_kernel.cuh"
namespace sampler {
size_t ArgmaxSampler::sample(const float* logits, size_t size, void* stream) {//从一组元素中选择最大的元素索引
  if (device_type_ == base::DeviceType::kDeviceCPU) {//cou类型
    size_t next = std::distance(logits, std::max_element(logits, logits + size));//返回最大指针所在的词表中的索引
    return next;
  } else {//否则进行核计算
    size_t next = kernel::argmax_kernel_cu(logits, size, stream);
    return next;
  }
}
}  // namespace sampler