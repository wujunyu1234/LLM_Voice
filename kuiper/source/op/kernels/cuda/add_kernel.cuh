#ifndef ADD_CU_H
#define ADD_CU_H
#include "tensor/tensor.h"
namespace kernel {
void add_kernel_cu(const tensor::Tensor& input1, const tensor::Tensor& input2,
                   const tensor::Tensor& output, void* stream = nullptr);//声明cuda核函数
}  // namespace kernel
#endif  // ADD_CU_H
