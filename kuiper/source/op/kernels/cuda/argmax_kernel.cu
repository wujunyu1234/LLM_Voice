#include "../kernels_interface.h"
#include "argmax_kernel.cuh"
#include "tensor/tensor.h"
namespace kernel {
__forceinline__ __device__ void warp_reduce_argmax(float& val, size_t& ptr) {//wrap级别规约
  float tmp_val;
  size_t tmp_ptr;
  unsigned int mask = __ballot_sync(0xFFFFFFFF, true);//生成一个32位掩码，指定哪些线程需要参与计算
  for (unsigned int k = (warpSize >> 1); k > 0; k >>= 1) {//在wrap内交换数据，将当前活跃的val核ptr与相隔k的线程的值相比较
    tmp_val = __shfl_down_sync(mask, val, k, warpSize);//当前线程的值移动指定的位置，得到指定线程的值
    tmp_ptr = __shfl_down_sync(mask, ptr, k, warpSize);
    if (ptr == SIZE_MAX || tmp_ptr == SIZE_MAX) continue;//索引无效，就跳过
    if (tmp_val > val) {//更新
      val = tmp_val;
      ptr = tmp_ptr;
    } else if (tmp_val == val && tmp_ptr < ptr) {
      ptr = tmp_ptr;//值相等，优先选择索引比较小的
    }
  }
}

__forceinline__ __device__ void block_reduce_argmax(float& val, size_t& ptr, float* shared_value,
                                                    size_t* shared_ptr) {//block级别规约
  int lane_id = threadIdx.x % warpSize;//在一个wrap中的id
  int warp_id = threadIdx.x / warpSize;//wrap的id

  warp_reduce_argmax(val, ptr);//在一个wrap里面就行规约

  __syncthreads();//进行同步
  if (lane_id == 0) {//每一个wrap的第一个才进行存储
    shared_value[warp_id] = val;
    shared_ptr[warp_id] = ptr;
  }

  __syncthreads();//所有线程进行同步
  if (threadIdx.x < blockDim.x / warpSize) {//再利用线程处理放在共享内存中的每个warp的第一个值
    val = shared_value[lane_id];//放入对应线程的值中。
    ptr = shared_ptr[lane_id];
  } else {
    val = 0;
    ptr = SIZE_MAX;
  }

  if (warp_id == 0) {//只有第一个wrap参与计算
    warp_reduce_argmax(val, ptr);//再次进行warp规约，最后得出来的就是ptr
  }
}

__global__ void argmax_kernel_fp32(const float* input_ptr, size_t size, size_t* output_idx) {//cuda核函数
  __shared__ size_t shared_max_ptr[32];//存储局部最大值的索引
  __shared__ float shared_max_value[32];//存储局部最大值的数值
  uint32_t tid = threadIdx.x;//线程号
  if (tid >= size) {//线程号超过大小
    return;
  }

  size_t max_index = threadIdx.x;
  float max_value = input_ptr[max_index];
  for (size_t i = tid; i < size; i += blockDim.x) {//每个线程处理数据的一部分
    if (input_ptr[i] > max_value) {
      max_index = i;
      max_value = input_ptr[i];
    }
  }

  block_reduce_argmax(max_value, max_index, shared_max_value, shared_max_ptr);//就行规约操作
  __syncthreads();//同步，保证所有线程完成规约
  if (threadIdx.x == 0) {
    *output_idx = max_index;//线程0负责写入最终结果
  }
}

size_t argmax_kernel_cu(const float* input_ptr, size_t size, void* stream) {
  std::shared_ptr<base::DeviceAllocator> alloc_cu =
      base::CUDADeviceAllocatorFactory::get_instance();
  size_t* index = static_cast<size_t*>(alloc_cu->allocate(sizeof(size_t)));//获取一个cuda设备分配器并分配size_t大小的内存空间
  size_t output_index = 0;//输出
  if (!stream) {
    argmax_kernel_fp32<<<1, 512>>>(input_ptr, size, index);//一个线程块，512个线程
    cudaMemcpy(&output_index, index, sizeof(size_t), cudaMemcpyDeviceToHost);//将gpu上的值转移到cpu上存储
  } else {
    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    argmax_kernel_fp32<<<1, 512, 0, stream_>>>(input_ptr, size, index);
    cudaMemcpyAsync(&output_index, index, sizeof(size_t), cudaMemcpyDeviceToHost, stream_);
  }
  return output_index;
}
}  // namespace kernel