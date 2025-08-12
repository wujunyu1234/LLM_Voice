#include "base/buffer.h"
#include <glog/logging.h>

namespace base {
Buffer::Buffer(size_t byte_size, std::shared_ptr<DeviceAllocator> allocator, void* ptr,
               bool use_external)
    : byte_size_(byte_size),//初始化内存大小
      allocator_(allocator),//资源分配器
      ptr_(ptr),//初始化内存指针
      use_external_(use_external) {
  if (!ptr_ && allocator_) {//还没有分配内存
    device_type_ = allocator_->device_type();//设备类型
    use_external_ = false;
    ptr_ = allocator_->allocate(byte_size);//进行内存的分配
  }
}

Buffer::~Buffer() {
  if (!use_external_) {//当前buffer拥有该内存，需要该内存手动进行管理
    if (ptr_ && allocator_) {
      allocator_->release(ptr_);//调用allocator方法来释放这块内存
      ptr_ = nullptr;
    }
  }
}

void* Buffer::ptr() {//获取内存地址
  return ptr_;
}

const void* Buffer::ptr() const {
  return ptr_;
}

size_t Buffer::byte_size() const {
  return byte_size_;
}

bool Buffer::allocate() {//分配内存
  if (allocator_ && byte_size_ != 0) {//分配器存在
    use_external_ = false;//表示资源不属于外部，需要被管理
    ptr_ = allocator_->allocate(byte_size_);//进行内存分配
    if (!ptr_) {
      return false;
    } else {
      return true;
    }
  } else {
    return false;
  }
}

std::shared_ptr<DeviceAllocator> Buffer::allocator() const {
  return allocator_;//返回分配器
}

void Buffer::copy_from(const Buffer& buffer) const {//跨设备内存拷贝
  CHECK(allocator_ != nullptr);
  CHECK(buffer.ptr_ != nullptr);

  size_t byte_size = byte_size_ < buffer.byte_size_ ? byte_size_ : buffer.byte_size_;//取两个buffer中小尺寸
  const DeviceType& buffer_device = buffer.device_type();
  const DeviceType& current_device = this->device_type();
  CHECK(buffer_device != DeviceType::kDeviceUnknown &&
        current_device != DeviceType::kDeviceUnknown);//双方设备类型明确

  if (buffer_device == DeviceType::kDeviceCPU &&
      current_device == DeviceType::kDeviceCPU) {
    return allocator_->memcpy(buffer.ptr(), this->ptr_, byte_size);//根据不同的设备类型之间进行转换
  } else if (buffer_device == DeviceType::kDeviceCUDA &&
             current_device == DeviceType::kDeviceCPU) {
    return allocator_->memcpy(buffer.ptr(), this->ptr_, byte_size,
                              MemcpyKind::kMemcpyCUDA2CPU);
  } else if (buffer_device == DeviceType::kDeviceCPU &&
             current_device == DeviceType::kDeviceCUDA) {
    return allocator_->memcpy(buffer.ptr(), this->ptr_, byte_size,
                              MemcpyKind::kMemcpyCPU2CUDA);
  } else {
    return allocator_->memcpy(buffer.ptr(), this->ptr_, byte_size,
                              MemcpyKind::kMemcpyCUDA2CUDA);
  }
}

void Buffer::copy_from(const Buffer* buffer) const {//通过指针，跟上面类似
  CHECK(allocator_ != nullptr);
  CHECK(buffer != nullptr || buffer->ptr_ != nullptr);

  size_t dest_size = byte_size_;
  size_t src_size = buffer->byte_size_;
  size_t byte_size = src_size < dest_size ? src_size : dest_size;

  const DeviceType& buffer_device = buffer->device_type();
  const DeviceType& current_device = this->device_type();
  CHECK(buffer_device != DeviceType::kDeviceUnknown &&
        current_device != DeviceType::kDeviceUnknown);

  if (buffer_device == DeviceType::kDeviceCPU &&
      current_device == DeviceType::kDeviceCPU) {
    return allocator_->memcpy(buffer->ptr_, this->ptr_, byte_size);
  } else if (buffer_device == DeviceType::kDeviceCUDA &&
             current_device == DeviceType::kDeviceCPU) {
    return allocator_->memcpy(buffer->ptr_, this->ptr_, byte_size,
                              MemcpyKind::kMemcpyCUDA2CPU);
  } else if (buffer_device == DeviceType::kDeviceCPU &&
             current_device == DeviceType::kDeviceCUDA) {
    return allocator_->memcpy(buffer->ptr_, this->ptr_, byte_size,
                              MemcpyKind::kMemcpyCPU2CUDA);
  } else {
    return allocator_->memcpy(buffer->ptr_, this->ptr_, byte_size,
                              MemcpyKind::kMemcpyCUDA2CUDA);
  }
}

DeviceType Buffer::device_type() const {
  return device_type_;
}

void Buffer::set_device_type(DeviceType device_type) {
  device_type_ = device_type;
}

std::shared_ptr<Buffer> Buffer::get_shared_from_this() {//当前对象的智能指针
  return shared_from_this();
}

bool Buffer::is_external() const {
  return this->use_external_;
}

}  // namespace base