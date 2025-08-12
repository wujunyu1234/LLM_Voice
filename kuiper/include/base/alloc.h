#ifndef KUIPER_INCLUDE_BASE_ALLOC_H_
#define KUIPER_INCLUDE_BASE_ALLOC_H_
#include <map>
#include <memory>
#include "base.h"
namespace base {//封装在命名空间里面避免冲突
enum class MemcpyKind {//强类型枚举，定义数据不同的拷贝方向
  kMemcpyCPU2CPU = 0,
  kMemcpyCPU2CUDA = 1,
  kMemcpyCUDA2CPU = 2,
  kMemcpyCUDA2CUDA = 3,
};

class DeviceAllocator {//资源申请器的一个抽象类
 public:
  explicit DeviceAllocator(DeviceType device_type) : device_type_(device_type) {}//构造函数设置设备类型

  virtual DeviceType device_type() const { return device_type_; }//获得设备类型

  virtual void release(void* ptr) const = 0;//释放内存

  virtual void* allocate(size_t byte_size) const = 0;//申请内存

  virtual void memcpy(const void* src_ptr, void* dest_ptr, size_t byte_size,
                      MemcpyKind memcpy_kind = MemcpyKind::kMemcpyCPU2CPU, void* stream = nullptr,
                      bool need_sync = false) const;//进行拷贝
  //内存置为0
  virtual void memset_zero(void* ptr, size_t byte_size, void* stream, bool need_sync = false);

 private:
  DeviceType device_type_ = DeviceType::kDeviceUnknown;//所属的设备类型
};

class CPUDeviceAllocator : public DeviceAllocator {//cpu内存分配器
 public:
  explicit CPUDeviceAllocator();//构造函数

  void* allocate(size_t byte_size) const override;//cpu是用malloc分配内存

  void release(void* ptr) const override;
};

struct CudaMemoryBuffer {//管理cuda内存的简单封装类
  void* data;//数据
  size_t byte_size;//大小
  bool busy;//是否被占用

  CudaMemoryBuffer() = default;

  CudaMemoryBuffer(void* data, size_t byte_size, bool busy)
      : data(data), byte_size(byte_size), busy(busy) {}//带参构造函数
};

class CUDADeviceAllocator : public DeviceAllocator {//gpu上面的内存分配器
 public:
  explicit CUDADeviceAllocator();

  void* allocate(size_t byte_size) const override;//封装了N卡中的cudamalloc申请显存

  void release(void* ptr) const override;

 private:
  mutable std::map<int, size_t> no_busy_cnt_;//管理空闲显存大小的映射表
  mutable std::map<int, std::vector<CudaMemoryBuffer>> big_buffers_map_;//管理大块内存的映射表
  mutable std::map<int, std::vector<CudaMemoryBuffer>> cuda_buffers_map_;//管理常规大小内存的映射表
};

class CPUDeviceAllocatorFactory {//cpu分配器的单例工厂实现
 public:
  static std::shared_ptr<CPUDeviceAllocator> get_instance() {//获取分配器实例
    if (instance == nullptr) {
      instance = std::make_shared<CPUDeviceAllocator>();//适用分配器
    }
    return instance;
  }

 private:
  static std::shared_ptr<CPUDeviceAllocator> instance;
};

class CUDADeviceAllocatorFactory {//cuda分配器的单例工厂实现
 public:
  static std::shared_ptr<CUDADeviceAllocator> get_instance() {
    if (instance == nullptr) {
      instance = std::make_shared<CUDADeviceAllocator>();
    }
    return instance;
  }

 private:
  static std::shared_ptr<CUDADeviceAllocator> instance;
};
}  // namespace base
#endif  // KUIPER_INCLUDE_BASE_ALLOC_H_