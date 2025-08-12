#include "matmul_kernel.h"
#include "../kernels_interface.h"
#include "base/base.h"
namespace kernel {
void matmul_kernel_cpu(const tensor::Tensor& input, const tensor::Tensor& weight,
                       const tensor::Tensor& output, float scale,
                       const CudaConfig* config) {//用cpu后端进行矩阵乘法
  UNUSED(config);//进行检查
  CHECK(input.is_empty() == false);//非空和设备类型检查
  CHECK(weight.is_empty() == false);
  CHECK(output.is_empty() == false);
  CHECK(input.device_type() == base::DeviceType::kDeviceCPU);
  CHECK(weight.device_type() == base::DeviceType::kDeviceCPU);
  CHECK(output.device_type() == base::DeviceType::kDeviceCPU);

  const float* input_ptr = input.ptr<float>();//输入
  const float* weight_ptr = weight.ptr<float>();//权重
  const float* output_ptr = output.ptr<float>();

  int32_t in_dim1 = 1;
  int32_t in_dim0 = 1;
  if (input.dims_size() == 2) {//支持两种输入维度，因为可能不只一行数据
    in_dim0 = input.get_dim(0);//取出两个维度
    in_dim1 = input.get_dim(1);
  } else if (input.dims_size() == 1) {
    in_dim0 = input.get_dim(0);
  } else {
    LOG(FATAL) << "The input tensor has a wrong dim size.";
  }

  CHECK_EQ(weight.dims_size(), 2);//乘法权重肯定是二维的
  const int32_t wei_dim0 = weight.get_dim(0);
  const int32_t wei_dim1 = weight.get_dim(1);
  CHECK_EQ(in_dim0, wei_dim1);//两个维度一定要相等

  CHECK_EQ(output.size(), wei_dim0 * in_dim1);//输出空间要足够
  arma::fmat input_mat(const_cast<float*>(input_ptr), in_dim1, in_dim0, false, true);//数据指针、行数、列数、不复制数据、严格检查矩阵尺寸
  arma::fmat weight_mat(const_cast<float*>(weight_ptr), wei_dim1, wei_dim0, false, true);
  arma::fmat output_mat(const_cast<float*>(output_ptr), in_dim1, wei_dim0, false, true);
  output_mat = ((input_mat * weight_mat)) * scale;//进行矩阵计算得到结果
}
}  // namespace kernel