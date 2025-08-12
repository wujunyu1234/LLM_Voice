#ifndef KUIPER_INCLUDE_TENSOR_TENSOR_H_
#define KUIPER_INCLUDE_TENSOR_TENSOR_H_
#include <driver_types.h>
#include <glog/logging.h>
#include <armadillo>
#include <memory>
#include <vector>
#include "base/base.h"
#include "base/buffer.h"
namespace tensor {

class Tensor {//张量是一个多维数组，张量的类
 public:
  explicit Tensor() = default;//默认构造函数
  //下面是1到4维的张量构造函数
  explicit Tensor(base::DataType data_type, int32_t dim0, bool need_alloc = false,
                  std::shared_ptr<base::DeviceAllocator> alloc = nullptr, void* ptr = nullptr);//数据类型，第0维大小，是否分配内存，分配器，外部数据指针

  explicit Tensor(base::DataType data_type, int32_t dim0, int32_t dim1, bool need_alloc = false,
                  std::shared_ptr<base::DeviceAllocator> alloc = nullptr, void* ptr = nullptr);

  explicit Tensor(base::DataType data_type, int32_t dim0, int32_t dim1, int32_t dim2,
                  bool need_alloc = false, std::shared_ptr<base::DeviceAllocator> alloc = nullptr,
                  void* ptr = nullptr);

  explicit Tensor(base::DataType data_type, int32_t dim0, int32_t dim1, int32_t dim2, int32_t dim3,
                  bool need_alloc = false, std::shared_ptr<base::DeviceAllocator> alloc = nullptr,
                  void* ptr = nullptr);

  explicit Tensor(base::DataType data_type, std::vector<int32_t> dims, bool need_alloc = false,
                  std::shared_ptr<base::DeviceAllocator> alloc = nullptr, void* ptr = nullptr);

  void to_cpu();//gpu数据变为cpu

  void to_cuda(cudaStream_t stream = nullptr);

  bool is_empty() const;//看张量是否为空

  void init_buffer(std::shared_ptr<base::DeviceAllocator> alloc, base::DataType data_type,
                   bool need_alloc, void* ptr);//初始化底层内存缓冲区

  template <typename T>
  T* ptr();//返回张量数据的可写指针

  template <typename T>
  const T* ptr() const;//返回张量数据只读指针

  void reshape(const std::vector<int32_t>& dims);//改变张量的形状

  std::shared_ptr<base::Buffer> get_buffer() const;//获取里面的缓冲区

  size_t size() const;//元素总数

  size_t byte_size() const;//字节大小

  int32_t dims_size() const;//维度数量

  base::DataType data_type() const;//数据类型

  int32_t get_dim(int32_t idx) const;//指定维度的大小

  const std::vector<int32_t>& dims() const;//返回维度向量

  std::vector<size_t> strides() const;//返回某个维度上面的步长

  bool assign(std::shared_ptr<base::Buffer> buffer);//分配一个新的缓冲区

  void reset(base::DataType data_type, const std::vector<int32_t>& dims);//重置张量，数据类型、维度

  void set_device_type(base::DeviceType device_type) const;//设置张量的设备类型

  base::DeviceType device_type() const;//返回设备类型

  bool allocate(std::shared_ptr<base::DeviceAllocator> allocator, bool need_realloc = false);//分配内存，第二个参数要为true

  template <typename T>
  T* ptr(int64_t index);//指定索引的指针

  template <typename T>
  const T* ptr(int64_t index) const;

  template <typename T>
  T& index(int64_t offset);//不是返回指针而是返回完整的数据

  template <typename T>
  const T& index(int64_t offset) const;

  tensor::Tensor clone() const;//返回张量的深拷贝

 private:
  size_t size_ = 0;//张量中数据的个数
  std::vector<int32_t> dims_;//张量中的维度信息
  std::shared_ptr<base::Buffer> buffer_;//buffer运用到智能指针管理分配器申请到的内存，可能通过赋值构造函数，多个tenser共享一个buffer,当所有tensor销毁才被释放
  base::DataType data_type_ = base::DataType::kDataTypeUnknown;//数据类型
};

template <typename T>
T& Tensor::index(int64_t offset) {//这两个都是通过偏移量访问张量数据,T需要调用者显示指定
  CHECK_GE(offset, 0);//范围是否合理
  CHECK_LT(offset, this->size());
  T& val = *(reinterpret_cast<T*>(buffer_->ptr()) + offset);//计算出地址并解引用
  return val;
}

template <typename T>
const T& Tensor::index(int64_t offset) const {//const版本
  CHECK_GE(offset, 0);
  CHECK_LT(offset, this->size());
  const T& val = *(reinterpret_cast<T*>(buffer_->ptr()) + offset);
  return val;
}

template <typename T>
const T* Tensor::ptr() const {
  if (!buffer_) {//检查buffer是否存在
    return nullptr;
  }
  return const_cast<const T*>(reinterpret_cast<T*>(buffer_->ptr()));//将原始指针转换为T*类型
}

template <typename T>
T* Tensor::ptr() {//对张量数据的访问
  if (!buffer_) {
    return nullptr;
  }
  return reinterpret_cast<T*>(buffer_->ptr());//返回起始位置的数据
}

template <typename T>
T* Tensor::ptr(int64_t index) {//返回指定索引的元素
  CHECK(buffer_ != nullptr && buffer_->ptr() != nullptr)
      << "The data area buffer of this tensor is empty or it points to a null pointer.";
  return const_cast<T*>(reinterpret_cast<const T*>(buffer_->ptr())) + index;//将void*转为T*是因为两者之间的步长不一致，避免void*+1只向后移动一个位置
}

template <typename T>
const T* Tensor::ptr(int64_t index) const {
  CHECK(buffer_ != nullptr && buffer_->ptr() != nullptr)
      << "The data area buffer of this tensor is empty or it points to a null pointer.";
  return reinterpret_cast<const T*>(buffer_->ptr()) + index;
}
}  // namespace tensor
#endif  // KUIPER_INCLUDE_TENSOR_TENSOR_H_
