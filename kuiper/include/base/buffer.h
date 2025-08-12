#ifndef KUIPER_INCLUDE_BASE_BUFFER_H_
#define KUIPER_INCLUDE_BASE_BUFFER_H_
#include <memory>
#include "base/alloc.h"
namespace base {
class Buffer : public NoCopyable, std::enable_shared_from_this<Buffer> {//继承表明禁止拷贝构造和赋值
 private:
  size_t byte_size_ = 0;//块内存的大小
  void* ptr_ = nullptr;//块内存的地址，有外部得到和内部获得两种来源，内部获得的需要内部进行释放
  bool use_external_ = false;//是否使用外部内存
  DeviceType device_type_ = DeviceType::kDeviceUnknown;//内存资源所属的设备类型
  std::shared_ptr<DeviceAllocator> allocator_;//不同设备类型对应的分配器，可以是cpu和cuda

 public:
  explicit Buffer() = default;

  explicit Buffer(size_t byte_size, std::shared_ptr<DeviceAllocator> allocator = nullptr,
                  void* ptr = nullptr, bool use_external = false);//默认是false

  virtual ~Buffer();

  bool allocate();//分配内存

  void copy_from(const Buffer& buffer) const;//将buffer的数据拷贝到当前内存

  void copy_from(const Buffer* buffer) const;

  void* ptr();//获取内存指针

  const void* ptr() const;

  size_t byte_size() const;//内存大小

  std::shared_ptr<DeviceAllocator> allocator() const;//获取分配器

  DeviceType device_type() const;

  void set_device_type(DeviceType device_type);

  std::shared_ptr<Buffer> get_shared_from_this();//安全获取当前对象的智能指针

  bool is_external() const;
};
}  // namespace base

#endif