#include "tensor/tensor.h"
#include <cuda_device_runtime_api.h>
#include <cuda_runtime.h>
#include <glog/logging.h>
#include <numeric>

namespace tensor {
template <typename T, typename Tp>
static size_t reduce_dimension(T begin, T end, Tp init) {//计算多维张量总元素数量，迭代器范围和初始值
  if (begin >= end) {
    return 0;
  }
  size_t size = std::accumulate(begin, end, init, std::multiplies<>());//标准库算法，这里表示乘法
  return size;
}

static size_t data_type_size(base::DataType data_type) {//返回数据对应字节大小
  switch (data_type) {//根据不同类型返回
    case base::DataType::kDataTypeFp32: {
      return 4;
    }
    case base::DataType::kDataTypeInt8: {
      return 1;
    }
    case base::DataType::kDataTypeInt32: {
      return 4;
    }
    default: {
      LOG(FATAL) << "Unknown data type size for " << int(data_type);
      return 0;
    }
  }
}
//用于创建一个一维张量
Tensor::Tensor(base::DataType data_type, int32_t dim0, bool need_alloc,
               std::shared_ptr<base::DeviceAllocator> alloc, void* ptr)//数据类型、
    : data_type_(data_type) {
  dims_.push_back(dim0);//存入张量维度，可以有多个
  size_ = dim0;//数据的总个数
  if (need_alloc && alloc) {//判断是否需要分配内存？通过才会分配内存
    allocate(alloc);//调用分配器进行分配
  } else {
    if (ptr != nullptr) {
      CHECK(need_alloc == false)//若ptr非空，need_alloc必须为false.
          << "The need_alloc is is true when ptr parameter is not a null pointer.";
      init_buffer(alloc, data_type_, need_alloc, ptr);//初始化外部内存
    }
  }
}
//下面几个都是同理
Tensor::Tensor(base::DataType data_type, int32_t dim0, int32_t dim1, bool need_alloc,
               std::shared_ptr<base::DeviceAllocator> alloc, void* ptr)
    : data_type_(data_type) {
  dims_.push_back(dim0);
  dims_.push_back(dim1);
  size_ = dim0 * dim1;
  if (need_alloc && alloc) {
    allocate(alloc);
  } else {
    init_buffer(alloc, data_type_, need_alloc, ptr);
  }
}

Tensor::Tensor(base::DataType data_type, int32_t dim0, int32_t dim1, int32_t dim2, bool need_alloc,
               std::shared_ptr<base::DeviceAllocator> alloc, void* ptr)//注意力机制的k v需要用到这个tenser
    : data_type_(data_type) {
  dims_.push_back(dim0);//维度插进去
  dims_.push_back(dim1);
  dims_.push_back(dim2);
  size_ = dim0 * dim1 * dim2;//尺寸
  if (need_alloc && alloc) {
    allocate(alloc);
  } else {
    init_buffer(alloc, data_type_, need_alloc, ptr);
  }
}

Tensor::Tensor(base::DataType data_type, int32_t dim0, int32_t dim1, int32_t dim2, int32_t dim3,
               bool need_alloc, std::shared_ptr<base::DeviceAllocator> alloc, void* ptr)
    : data_type_(data_type) {
  dims_.push_back(dim0);
  dims_.push_back(dim1);
  dims_.push_back(dim2);
  dims_.push_back(dim3);
  size_ = dim0 * dim1 * dim2 * dim3;
  if (need_alloc && alloc) {
    allocate(alloc);
  } else {
    init_buffer(alloc, data_type_, need_alloc, ptr);
  }
}

Tensor::Tensor(base::DataType data_type, std::vector<int32_t> dims, bool need_alloc,
               std::shared_ptr<base::DeviceAllocator> alloc, void* ptr)//创建任意维度的张量
    : dims_(std::move(dims)), data_type_(data_type) {
  size_ = reduce_dimension(dims_.begin(), dims_.end(), 1);//计算总元素数
  if (need_alloc && alloc) {
    allocate(alloc);
  } else {
    init_buffer(alloc, data_type_, need_alloc, ptr);
  }
}

void Tensor::to_cuda(cudaStream_t stream) {//将cpu类型tensor转为gpu类型的tensor
  CHECK_NE(buffer_, nullptr);
  const base::DeviceType device_type = this->device_type();//获取设备类型
  if (device_type == base::DeviceType::kDeviceUnknown) {
    LOG(ERROR) << "The device type of the tensor is unknown.";
  } else if (device_type == base::DeviceType::kDeviceCPU) {//原设备类型是cpu，这个时候才需要该
    size_t byte_size = this->byte_size();//内存大小
    auto cu_alloc = base::CUDADeviceAllocatorFactory::get_instance();//获得cuda分配器
    auto cu_buffer = std::make_shared<base::Buffer>(byte_size, cu_alloc);//申请byte_size大小的显存
    cu_alloc->memcpy(buffer_->ptr(), cu_buffer->ptr(), byte_size, base::MemcpyKind::kMemcpyCPU2CUDA,
                     stream);//数据从内存移动到显存中
    this->buffer_ = cu_buffer;
  } else {
    LOG(INFO) << "The device type of the tensor is already cuda.";
  }
}

void Tensor::to_cpu() {//与上面是相反的
  CHECK_NE(buffer_, nullptr);
  const base::DeviceType device_type = this->device_type();

  if (device_type == base::DeviceType::kDeviceUnknown) {
    LOG(ERROR) << "The device type of the tensor is unknown.";
  } else if (device_type == base::DeviceType::kDeviceCUDA) {//cuda类型
    size_t byte_size = this->byte_size();
    auto cpu_alloc = base::CPUDeviceAllocatorFactory::get_instance();
    auto cpu_buffer = std::make_shared<base::Buffer>(byte_size, cpu_alloc);//分配cpu内存
    cpu_alloc->memcpy(buffer_->ptr(), cpu_buffer->ptr(), byte_size,
                      base::MemcpyKind::kMemcpyCUDA2CPU);//gpu->cpu
    this->buffer_ = cpu_buffer;
  } else {
    LOG(INFO) << "The device type of the tensor is already cpu.";
  }
}

size_t Tensor::size() const { return this->size_; }//返回实际大小

int32_t Tensor::get_dim(int32_t idx) const {//返回张量的某个维度
  CHECK_GE(idx, 0);//保证在范围内
  CHECK_LT(idx, this->dims_.size());
  return this->dims_.at(idx);
}

base::DeviceType Tensor::device_type() const {
  if (!buffer_) {
    return base::DeviceType::kDeviceUnknown;
  }
  return buffer_->device_type();//返回所属设备类型
}

bool Tensor::assign(std::shared_ptr<base::Buffer> buffer) {//将外部buffer对象分配给当前张量
  if (!buffer) {
    LOG(ERROR) << "The buffer parameter in the assign function is null pointer!";
    return false;
  }
  if (buffer_) {
    if (buffer_->device_type() != buffer->device_type()) {//设备一致性检查
      LOG(ERROR) << "The device type of the new buffer is different from the original one.";
    }
  }

  size_t byte_size = this->byte_size();
  if (byte_size > buffer->byte_size()) {//缓冲区大于实际的也不行
    LOG(ERROR) << "The size of buffer is too small for the tensor!";
    return false;
  }
  buffer_ = buffer;//进行替换
  return true;
}
//张量内存分配
bool Tensor::allocate(std::shared_ptr<base::DeviceAllocator> allocator, bool need_realloc) {
  if (!allocator) {//如果没有分配器，没有意义
    LOG(ERROR) << "The allocator parameter in the allocate function is null "
                  "pointer!";
    return false;
  }

  size_t byte_size = this->byte_size();//字节大小是size乘所属类型的大小
  if (!byte_size) {
    LOG(ERROR) << "The byte_size parameter in the allocate function is equal to zero!";
    return false;
  }

  if (buffer_ && byte_size <= buffer_->byte_size()) {//现有缓冲区的检查，判断是否buffer_已经有了，避免重新分配
    if (!need_realloc) {
      return true;
    }
  }

  buffer_ = std::make_shared<base::Buffer>(byte_size, allocator, nullptr);//创建buffer对象
  if (!buffer_->ptr()) {//成功和失败的判断
    LOG(ERROR) << "The memory allocated is a null pointer!";
    return false;
  }
  return true;
}

const std::vector<int32_t>& Tensor::dims() const { return this->dims_; }//返回tensor的维度

void Tensor::set_device_type(base::DeviceType device_type) const {
  if (buffer_) {
    buffer_->set_device_type(device_type);//设置设备信息
  }
}

void Tensor::reset(base::DataType data_type, const std::vector<int32_t>& dims) {//重置张量基本属性和状态
  this->data_type_ = data_type;//类型
  this->dims_ = dims;//新的维度
  this->size_ = reduce_dimension(dims.begin(), dims.end(), 1);//大小
  this->buffer_ = nullptr;//buffer
}

int32_t Tensor::dims_size() const { return static_cast<int32_t>(dims_.size()); }//维度大小

base::DataType Tensor::data_type() const { return data_type_; }//数据类型

void Tensor::reshape(const std::vector<int32_t>& dims) {//改变张量的维度
  size_t size = reduce_dimension(dims.begin(), dims.end(), 1);//计算新形状总元素数
  if (!buffer_) {//未分配内存
    this->dims_ = dims;//重新设置
    this->size_ = size;
    return;
  }

  if (size > size_) {//需要扩容的清空
    auto new_buffer = std::make_shared<base::Buffer>(size * base::DataTypeSize(this->data_type_),
                                                     buffer_->allocator());//创建新缓冲区
    CHECK(new_buffer->allocate());//分配内存
    new_buffer->copy_from(buffer_.get());//拷贝数据
    this->buffer_ = new_buffer;//替换数据
  }
  this->dims_ = dims;
  this->size_ = size;
}

std::shared_ptr<base::Buffer> Tensor::get_buffer() const { return buffer_; }//获取buffer

Tensor Tensor::clone() const {//创建张量的深拷贝
  Tensor new_tensor = *this;//只进行了浅拷贝，通过默认构造函数
  size_t byte_size = this->byte_size();

  auto allocator = buffer_->allocator();
  new_tensor.buffer_ = std::make_shared<base::Buffer>(byte_size, allocator);//重新设立buffer,是深拷贝
  new_tensor.buffer_->copy_from(buffer_.get());//创建缓冲区并拷贝数据
  return new_tensor;
}

size_t Tensor::byte_size() const { return this->size() * DataTypeSize(data_type_); }//返回数据的字节大小

std::vector<size_t> Tensor::strides() const {//计算张量的步长数组
  std::vector<size_t> strides;
  if (!dims_.empty()) {
    for (int32_t i = 0; i < dims_.size() - 1; ++i) {
      size_t stride = reduce_dimension(dims_.begin() + i + 1, dims_.end(), 1);
      strides.push_back(stride);//循环插入
    }
    strides.push_back(1);
  }
  return strides;
}

bool Tensor::is_empty() const {//多个角度判断是否为空
  return size_ == 0 || buffer_ == nullptr || buffer_->ptr() == nullptr;
}

void Tensor::init_buffer(std::shared_ptr<base::DeviceAllocator> alloc, base::DataType data_type,
                         bool need_alloc, void* ptr) {//张量内存初始化方法
  if (!alloc && !need_alloc) {//没有设定alloc也表示不需要重新分配内存
    std::shared_ptr<base::Buffer> buffer =
        std::make_shared<base::Buffer>(data_type_size(data_type) * size_, nullptr, ptr, true);//不需要在里面重新分配内存
    this->buffer_ = buffer;
  } else {
    allocate(alloc, true);//分配内存
  }
}
}  // namespace tensor