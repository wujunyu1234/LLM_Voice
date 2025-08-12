#include <tensor/tensor.h>
#include <cub/block/block_reduce.cuh>
#include "../kernels_interface.h"
#include "matmul_kernel.cuh"
namespace kernel {
template <int THREAD_PER_BLOCK, int ROW_PER_BLOCK>//块中的线程数，以及每个线程块处理的行数
__global__ void matmul_kernel_cu_fp32(const float* input, const float* weight, float* output, int M,
                                      int K) {
  __shared__ float sdata[THREAD_PER_BLOCK];//共享数据
  unsigned int tid = threadIdx.x;//线程号

  int start_row = blockIdx.x * ROW_PER_BLOCK;//处理的行数范围
  int end_row = start_row + ROW_PER_BLOCK;//处理对应的行数
  if (start_row >= K) {//越界检查
    return;
  }

  constexpr int pack_size = 4;//每4字节来算，向量化读取
  const int pack_num = M / pack_size;//按照4数据一组的组数
  const int pack_off = pack_size * pack_num;//用于处理无法最后无法被4除的数
//提示编译器展开循环，将循环展开
#pragma unroll
  for (int p = start_row; p < end_row; ++p) {//如果是一行那么只会循环一次
    sdata[tid] = 0;
    int row_offset = p * M;//变到权重矩阵对应行
    float4* input_float4_ptr = (float4*)input;//转为float4类型以便于向量化读取
    float4* weight_float4_ptr = (float4*)(weight + row_offset);//变到对应行位置上的权重，根据threadIdx块号确定

#pragma unroll
    for (int i = tid; i < pack_num; i += blockDim.x) {//进行对应线程的处理
      float4 input_float4 = *(input_float4_ptr + i);//读取对应线程的所属数据，每个个数据取一个
      float4 weight_float4 = *(weight_float4_ptr + i);
      float part_sum = input_float4.x * weight_float4.x + input_float4.y * weight_float4.y +
                       input_float4.z * weight_float4.z + input_float4.w * weight_float4.w;//计算乘起来求和
      sdata[tid] += part_sum;//放到共享数据对应索引区域。
    }

    for (int i = pack_off + tid; i < M; i += blockDim.x) {//为了处理
      sdata[tid] += input[i] * weight[row_offset + i];//向量化读取，可能末尾的一些少于4，给前几个线程读取
    }

    __syncthreads();//同步，等所有的都结束
    //定义BlockReduce 进行指定线程块大小的规约
    using BlockReduce = cub::BlockReduce<float, THREAD_PER_BLOCK>;//在一个线程块中进行规约
    __shared__ typename BlockReduce::TempStorage temp;//需要的局部值
    float part_sum = BlockReduce(temp).Sum(sdata[tid]);//对一个线程块内进行求和
    __syncthreads();//规约时同步进行

    if (tid == 0) {//线程号是0
      output[p] = part_sum;//只需要一个线程写入
    }
    __syncthreads();//进行一下同步
  }
}

template <int THREAD_PER_BLOCK, int ROW_PER_BLOCK>
__global__ void matmul_kernel_cu_fp32int8(const float* input, const int8_t* weight,
                                          const float* scales, const int32_t group_size,
                                          float* output, int M, int K) {//这个是加入了量化之后的算子处理
  __shared__ float sdata[THREAD_PER_BLOCK];//共享数据，线程大小
  unsigned int tid = threadIdx.x;//线程号

  int start_row = blockIdx.x * ROW_PER_BLOCK;//处理线程的行开头
  int end_row = start_row + ROW_PER_BLOCK;
  if (start_row >= K) {
    return;
  }
  for (int p = start_row; p < end_row; ++p) {//我们只设定一行
    sdata[tid] = 0;
    for (int i = tid; i < M; i += THREAD_PER_BLOCK) {//没有向量化读取
      const int weight_idx = p * M + i;//权重值
      const int group_idx = weight_idx / group_size;//主要是为了得到量化群id
      sdata[tid] += input[i] * scales[group_idx] * static_cast<float>(weight[weight_idx]);//乘以量化后的值
    }
    __syncthreads();//块内所有线程进行同步

    using BlockReduce = cub::BlockReduce<float, THREAD_PER_BLOCK>;
    __shared__ typename BlockReduce::TempStorage temp;
    float part_sum = BlockReduce(temp).Sum(sdata[tid]);//块内规约
    __syncthreads();

    if (tid == 0) {
      output[p] = part_sum;//第一个线程放到指定输出上。
    }
    __syncthreads();
  }
}

void matmul_kernel_cu(const tensor::Tensor& input, const tensor::Tensor& weight,
                      const tensor::Tensor& output, const float scale, const CudaConfig* config) {//matmul的cuda算子
  CHECK(input.is_empty() == false && input.dims_size() <= 2);//cuda进行matmul算子
  CHECK(input.device_type() == base::DeviceType::kDeviceCUDA);

  CHECK(weight.is_empty() == false && weight.dims_size() == 2);
  CHECK(weight.device_type() == base::DeviceType::kDeviceCUDA);
  const int32_t K = weight.get_dim(0);  // 获取参数的行的维度
  const int32_t M = weight.get_dim(1);  // 获取列
  int packet_size = 4;//批处理
  // CHECK_EQ(M % packet_size, 0);

  CHECK_EQ(M, input.get_dim(0));//跟输入指定维度相等
  if (config && config->stream) {//指定流，就可以异步执行，不会阻塞主机线程
    matmul_kernel_cu_fp32<128, 1><<<K, 128, 0, config->stream>>>(//用行数作为线程块的数量
        input.ptr<float>(), weight.ptr<float>(), const_cast<float*>(output.ptr<float>()), M, K);
  } else {//同步执行
    matmul_kernel_cu_fp32<128, 1><<<K, 128>>>(input.ptr<float>(), weight.ptr<float>(),
                                              const_cast<float*>(output.ptr<float>()), M, K);
  }
}

void matmul_kernel_cu_qint8(const tensor::Tensor& input, const tensor::Tensor& weight,
                            const tensor::Tensor& output, int32_t group_size,
                            const tensor::Tensor& scale, const CudaConfig* config) {//量化后的算子处理
  CHECK(config != nullptr);
  CHECK(input.is_empty() == false && input.dims_size() <= 2);
  CHECK(input.device_type() == base::DeviceType::kDeviceCUDA);

  CHECK(weight.is_empty() == false && weight.dims_size() == 2);
  CHECK(weight.device_type() == base::DeviceType::kDeviceCUDA);
  const int32_t K = weight.get_dim(0);  // row
  const int32_t M = weight.get_dim(1);  // col
  int packet_size = 4;
  CHECK_EQ(M % packet_size, 0);//确保权重列数是4的倍数
  CHECK_EQ(M, input.get_dim(0));
  if (config->stream) {
    matmul_kernel_cu_fp32int8<128, 1><<<K, 128, 0, config->stream>>>(
        input.ptr<float>(), weight.ptr<int8_t>(), scale.ptr<float>(), group_size,
        const_cast<float*>(output.ptr<float>()), M, K);
  } else {
    matmul_kernel_cu_fp32int8<128, 1><<<K, 128>>>(input.ptr<float>(), weight.ptr<int8_t>(),
                                                  scale.ptr<float>(), group_size,
                                                  const_cast<float*>(output.ptr<float>()), M, K);
  }
}
}  // namespace kernel