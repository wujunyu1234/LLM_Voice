#include "rmsnorm_kernel.h"

namespace kernel {
  //该算子符合刚刚定义的函数指针的要求,cpu上的stream为空
void rmsnorm_kernel_cpu(const tensor::Tensor& input, const tensor::Tensor& weight,
                        const tensor::Tensor& output, void* stream) {//输入、权重、输出张量
  UNUSED(stream);
  CHECK(!input.is_empty());//数据检查
  CHECK(!weight.is_empty());
  CHECK(!output.is_empty());

  CHECK(input.device_type() == base::DeviceType::kDeviceCPU &&
        weight.device_type() == base::DeviceType::kDeviceCPU &&
        output.device_type() == base::DeviceType::kDeviceCPU);

  const float* in_ptr = input.ptr<float>();//输出权重输出的数组的指针
  const float* wei_ptr = weight.ptr<float>();
  const float* out_ptr = output.ptr<float>();
  const int32_t dim = static_cast<int32_t>(input.size());//维度大小

  arma::fvec in_tensor(const_cast<float*>(in_ptr), dim, false, true);//转为arma向量格式，方便计算
  arma::fvec out_tensor(const_cast<float*>(out_ptr), dim, false, true);
  arma::fvec wei_tensor(const_cast<float*>(wei_ptr), dim, false, true);

#if defined(QWEN2_SUPPORT) || defined(QWEN3_SUPPORT)//epsilon值
  const float eps = 1e-6f;
#else
  const float eps = 1e-5f;
#endif
 //执行rmsnorm公式
  const float mean = arma::as_scalar(arma::mean(arma::pow(in_tensor, 2))) + eps;//逐元素求平方 取均值
  const float rsqrt = 1.f / std::sqrt(mean);//归一化因子
  out_tensor = wei_tensor % (rsqrt * in_tensor);//%是arma里面的逐元素乘法
}
}  // namespace kernel