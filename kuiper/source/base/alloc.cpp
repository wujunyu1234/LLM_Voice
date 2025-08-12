#include "base/alloc.h"
#include <cuda_runtime_api.h>
namespace base {
  //通用的内存/显存拷贝方法
void DeviceAllocator::memcpy(const void* src_ptr, void* dest_ptr, size_t byte_size,
                             MemcpyKind memcpy_kind, void* stream, bool need_sync) const {//原指针，目标指针，字节大小，转换类型，cuda流，是否强制同步
  //对内存/显存的拷贝
  CHECK_NE(src_ptr, nullptr);//检查是否为非空
  CHECK_NE(dest_ptr, nullptr);
  if (!byte_size) {//没有字节直接返回
    return;
  }

  cudaStream_t stream_ = nullptr;//定义cuda流对象，cudaStream_t是别名
  if (stream) {
    stream_ = static_cast<CUstream_st*>(stream);//强制流指针类型
  }
  if (memcpy_kind == MemcpyKind::kMemcpyCPU2CPU) {//根据不同的复制类型进行不同的操作
    std::memcpy(dest_ptr, src_ptr, byte_size);//cputocpu直接用这个就行了，标准内存拷贝
  } else if (memcpy_kind == MemcpyKind::kMemcpyCPU2CUDA) {//从cpu到cuda显存
    if (!stream_) {//没有设置stream_
      cudaMemcpy(dest_ptr, src_ptr, byte_size, cudaMemcpyHostToDevice);//同步拷贝，直到拷贝完成
    } else {
      //指定流，就可以进行异步拷贝
      cudaMemcpyAsync(dest_ptr, src_ptr, byte_size, cudaMemcpyHostToDevice, stream_);//这个是需要异步拷贝，必须显示指定流，流是一个任务队列，不指定流就会退化为同步的
    }
  } else if (memcpy_kind == MemcpyKind::kMemcpyCUDA2CPU) {//gpu->cpu
    if (!stream_) {
      cudaMemcpy(dest_ptr, src_ptr, byte_size, cudaMemcpyDeviceToHost);
    } else {
      cudaMemcpyAsync(dest_ptr, src_ptr, byte_size, cudaMemcpyDeviceToHost, stream_);
    }
  } else if (memcpy_kind == MemcpyKind::kMemcpyCUDA2CUDA) {//gpu之间进行转换
    if (!stream_) {
      cudaMemcpy(dest_ptr, src_ptr, byte_size, cudaMemcpyDeviceToDevice);
    } else {
      cudaMemcpyAsync(dest_ptr, src_ptr, byte_size, cudaMemcpyDeviceToDevice, stream_);
    }
  } else {
    LOG(FATAL) << "Unknown memcpy kind: " << int(memcpy_kind);//错误，未知转换类型
  }
  if (need_sync) {//同步控制
    cudaDeviceSynchronize();//用来进行同步的，阻塞当前cpu进程然后等待gpu完成的
  }
}

void DeviceAllocator::memset_zero(void* ptr, size_t byte_size, void* stream,
                                  bool need_sync) {//内存/显存清空
  CHECK(device_type_ != base::DeviceType::kDeviceUnknown);//检查设备类型
  if (device_type_ == base::DeviceType::kDeviceCPU) {
    std::memset(ptr, 0, byte_size);//cpu内存清空
  } else {//gpu内存清空
    if (stream) {//设置流，需要异步清空
      cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
      cudaMemsetAsync(ptr, 0, byte_size, stream_);
    } else {
      cudaMemset(ptr, 0, byte_size);
    }
    if (need_sync) {//同步控制
      cudaDeviceSynchronize();//所有cpu等待，直到gpu的完成
    }
  }
}

}  // namespace base