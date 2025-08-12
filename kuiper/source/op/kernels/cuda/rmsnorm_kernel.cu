#include <device_launch_parameters.h>
#include <cub/block/block_reduce.cuh>
#include "rmsnorm_kernel.cuh"
namespace kernel {
/**
 * 计算多维输入 in = (dim1, dim2), 计算在dim2维度上的rmsnorm
 *///__global__表示在cpu上执行gpu运行的任务
static __global__ void row_rmsnorm_f32_dim(float* in, float* wei, float* out, int dim_size,
                                           int size, float eps) {//这个已经进行了向量化存取了
  const int bid = blockIdx.x;//block号，不同的块按照不同的处理
  const int tid = threadIdx.x;//线程id
  if (bid >= dim_size) {//block大于总block数，退出
    return;
  }

  float* block_in = in + bid * size;//找到数据所在行
  float* block_out = out + bid * size;//输出所在行
  constexpr int pack_size = 4;//向量化处理
  const int pack_num = size / pack_size;//向量化处理数量
  const int pack_off = pack_size * pack_num;//用于处理末尾不到向量化处理的数

  float sum = 0.0f;
  float4* in_pack = reinterpret_cast<float4*>(block_in);//float4是cuda的数据结构，包括4个float数据
  for (int i = tid; i < pack_num; i += blockDim.x) {//blockDim个线程4个一批次处理数据，数据可能远超过这个
    float4 in_float4 = *(in_pack + i);//取出4个连续的float
    sum += in_float4.x * in_float4.x;//处理不同的float数据块
    sum += in_float4.y * in_float4.y;
    sum += in_float4.z * in_float4.z;
    sum += in_float4.w * in_float4.w;
  }

  for (int i = pack_off + tid; i < size; i += blockDim.x) {//处理4个剩余的元素
    sum += block_in[i] * block_in[i];//向量化计算平方和
  }

  using BlockReduce = cub::BlockReduce<float, 128>;//cuda并行规约，在一个block对所有线程的sum进行求和，这表示块内规约，线程大小128
  __shared__ typename BlockReduce::TempStorage temp;//在共享内存中分配临时存储空间，存储规约之间结果
  __shared__ float shared_val;//共享内存中存储最终规约结果
  sum = BlockReduce(temp).Sum(sum);//返回所有线程的sum总和，只有线程0是准确的
  if (threadIdx.x == 0) {//主线程为0(主线程)规约结果写入内存shared_val
    shared_val = sum;
  }
  __syncthreads();//同步所有线程
  sum = shared_val;//所有线程读取最终的和
  const float scale = rsqrtf(sum / static_cast<float>(size) + eps);//这是倒数平方根

  float4* wei_pack = reinterpret_cast<float4*>(wei);
  float4* out_pack = reinterpret_cast<float4*>(block_out);
  for (int i = tid; i < pack_num; i += blockDim.x) {//与上面的同理
    float4 in_float4 = *(in_pack + i);
    float4 wei_float4 = *(wei_pack + i);
    *(out_pack + i) =
        make_float4(scale * in_float4.x * wei_float4.x, scale * in_float4.y * wei_float4.y,
                    scale * in_float4.z * wei_float4.z, scale * in_float4.w * wei_float4.w);//make_float4是创建float4类型
  }

  for (int i = pack_off + tid; i < size; i += blockDim.x) {
    block_out[i] = wei[i] * block_in[i] * scale;
  }
}

template <int32_t BLOCK_DIM>
static __global__ void row_rmsnorm_f32(float* in, float* wei, float* out, int size, float eps) {//标记为cuda核函数
  const int tid = threadIdx.x;//线程数

  constexpr int pack_size = 4;//每次操作4次
  const int pack_num = size / pack_size;//完整的float4块数
  const int pack_off = pack_size * pack_num;//剩余未对齐的起始偏移

  float sum = 0.0f;
  float4* in_pack = reinterpret_cast<float4*>(in);//将输入指针转为float4类型
  for (int i = tid; i < pack_num; i += blockDim.x) {//执行，每次加块的维度是为了多线程执行
    float4 in_float4 = *(in_pack + i);
    sum += in_float4.x * in_float4.x;
    sum += in_float4.y * in_float4.y;
    sum += in_float4.z * in_float4.z;
    sum += in_float4.w * in_float4.w;
  }

  for (int i = pack_off + tid; i < size; i += blockDim.x) {//末尾没有到4元素的进行计算
    sum += in[i] * in[i];
  }

  using BlockReduce = cub::BlockReduce<float, BLOCK_DIM>;//并行规约
  __shared__ typename BlockReduce::TempStorage temp;//存储临时变量
  __shared__ float shared_val;//存储最终规约结果的共享变量
  sum = BlockReduce(temp).Sum(sum);//对所有线程求和
  if (threadIdx.x == 0) {
    shared_val = sum;//只有线程号为1的写入共享内存
  }
  __syncthreads();//同步所有线程
  sum = shared_val;
  const float scale = rsqrtf(sum / static_cast<float>(size) + eps);//计算归一化因子

  float4* wei_pack = reinterpret_cast<float4*>(wei);//权重
  float4* out_pack = reinterpret_cast<float4*>(out);//输出
  for (int i = tid; i < pack_num; i += blockDim.x) {//逐4计算
    float4 in_float4 = *(in_pack + i);
    float4 wei_float4 = *(wei_pack + i);
    *(out_pack + i) =
        make_float4(scale * in_float4.x * wei_float4.x, scale * in_float4.y * wei_float4.y,
                    scale * in_float4.z * wei_float4.z, scale * in_float4.w * wei_float4.w);
  }

  for (int i = pack_off + tid; i < size; i += blockDim.x) {//剩余未对齐部分
    out[i] = wei[i] * in[i] * scale;
  }
}

void rmsnorm_kernel_cu(const tensor::Tensor& input, const tensor::Tensor& weight,
                       const tensor::Tensor& output, void* stream) {//输入权重输出
  CHECK(!input.is_empty());
  CHECK(!weight.is_empty());
  CHECK(!output.is_empty());

  CHECK(input.device_type() == base::DeviceType::kDeviceCUDA &&
        weight.device_type() == base::DeviceType::kDeviceCUDA &&
        output.device_type() == base::DeviceType::kDeviceCUDA);

#if defined(QWEN2_SUPPORT) || defined(QWEN3_SUPPORT)
  const float eps = 1e-6f;
#else
  const float eps = 1e-5f;//epsilon值
#endif
  const int32_t size = static_cast<int32_t>(input.size());//输出张量的元素总数
  float* in_ptr = const_cast<float*>(input.ptr<float>());
  float* wei_ptr = const_cast<float*>(weight.ptr<float>());
  float* out_ptr = const_cast<float*>(output.ptr<float>());
  constexpr int threads_num = 128;//每个块的线程数
  if (stream) {
    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);//启用一个块，每个块128线程，共享内存字节数是0
    row_rmsnorm_f32<128><<<1, threads_num, 0, stream_>>>(in_ptr, wei_ptr, out_ptr, size, eps);
  } else {
    row_rmsnorm_f32<128><<<1, threads_num>>>(in_ptr, wei_ptr, out_ptr, size, eps);
  }
}

void rmsnorm_kernel_cu_dim(const tensor::Tensor& input, const tensor::Tensor& weight,
                           const tensor::Tensor& output, int32_t dim, void* stream) {
  CHECK(!input.is_empty());
  CHECK(!weight.is_empty());
  CHECK(!output.is_empty());

  CHECK(input.device_type() == base::DeviceType::kDeviceCUDA &&
        weight.device_type() == base::DeviceType::kDeviceCUDA &&
        output.device_type() == base::DeviceType::kDeviceCUDA);

  const float eps = 1e-6f;
  const int32_t total_size = static_cast<int32_t>(input.size());//总维度
  const int32_t size = input.get_dim(input.dims_size() - 1);//获取每一行的元素个数
  const int32_t dim_size = total_size / size;//block的块数，多维情况下，一行一个block

  float* in_ptr = const_cast<float*>(input.ptr<float>());
  float* wei_ptr = const_cast<float*>(weight.ptr<float>());
  float* out_ptr = const_cast<float*>(output.ptr<float>());
  constexpr int threads_num = 128;//线程数量
  if (stream) {
    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);//行数为块数，线程数为128
    row_rmsnorm_f32_dim<<<dim_size, threads_num, 0, stream_>>>(in_ptr, wei_ptr, out_ptr, dim_size,
                                                               size, eps);//<<<>>>里面block,每个block线程数
  } else {
    row_rmsnorm_f32_dim<<<dim_size, threads_num>>>(in_ptr, wei_ptr, out_ptr, dim_size, size, eps);//dim_size是数据总行数，size是每行数据大小
  }
}
}  // namespace kernel