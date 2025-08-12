#include "add_kernel.h"
#include <armadillo>
#include "base/base.h"
namespace kernel {
void add_kernel_cpu(const tensor::Tensor& input1, const tensor::Tensor& input2,
                    const tensor::Tensor& output, void* stream) {
  UNUSED(stream);
  CHECK_EQ(input1.is_empty(), false);//要进行非空检查
  CHECK_EQ(input2.is_empty(), false);
  CHECK_EQ(output.is_empty(), false);

  CHECK_EQ(input1.size(), input2.size());//要求张量尺寸一样
  CHECK_EQ(input1.size(), output.size());

  arma::fvec input_vec1(const_cast<float*>(input1.ptr<float>()), input1.size(), false, true);//数学库armdillo表示，将浮点数组转为指定的格式，方便后面的操作，false是不拷贝内存，true是结束后自己管理内存的释放
  arma::fvec input_vec2(const_cast<float*>(input2.ptr<float>()), input2.size(), false, true);
  arma::fvec output_vec(const_cast<float*>(output.ptr<float>()), output.size(), false, true);
  output_vec = input_vec1 + input_vec2;//调用armillo数学库的加法，这样会直接指向向量逐个加法，不用循环了
}

}  // namespace kernel
