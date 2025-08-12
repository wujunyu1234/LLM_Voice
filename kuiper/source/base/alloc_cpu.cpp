#include <glog/logging.h>
#include <cstdlib>
#include "base/alloc.h"

#if (defined(_POSIX_ADVISORY_INFO) && (_POSIX_ADVISORY_INFO >= 200112L))//判断是否能够支持内存对齐
#define KUIPER_HAVE_POSIX_MEMALIGN
#endif

namespace base {
CPUDeviceAllocator::CPUDeviceAllocator() : DeviceAllocator(DeviceType::kDeviceCPU) {//构造函数
}

void* CPUDeviceAllocator::allocate(size_t byte_size) const {//cpu分配内存
  if (!byte_size) {//字节数为0肯定返回空
    return nullptr;
  }
#ifdef KUIPER_HAVE_POSIX_MEMALIGN//是否定义了标准的内存对齐分配
  void* data = nullptr;
  const size_t alignment = (byte_size >= size_t(1024)) ? size_t(32) : size_t(16);//请求大于1024字节，32字节对齐，否则16字节对齐
  int status = posix_memalign((void**)&data,
                              ((alignment >= sizeof(void*)) ? alignment : sizeof(void*)),
                              byte_size);//内存对齐分配的函数，第一个参数是指向分配内存地址的指针，对齐要求，分配字节数
  if (status != 0) {
    return nullptr;
  }
  return data;
#else
  void* data = malloc(byte_size);//用malloc分配内存
  return data;
#endif
}

void CPUDeviceAllocator::release(void* ptr) const {//释放内存空间
  if (ptr) {
    free(ptr);//释放内存
  }
}

std::shared_ptr<CPUDeviceAllocator> CPUDeviceAllocatorFactory::instance = nullptr;//static成员变量需要在类外做初始化
}  // namespace base