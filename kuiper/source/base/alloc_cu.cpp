#include <cuda_runtime_api.h>
#include "base/alloc.h"
namespace base {

CUDADeviceAllocator::CUDADeviceAllocator() : DeviceAllocator(DeviceType::kDeviceCUDA) {}//构造函数

void* CUDADeviceAllocator::allocate(size_t byte_size) const {//cuda分配内存
  int id = -1;
  cudaError_t state = cudaGetDevice(&id);//获取gpu设备的id，放到id中
  CHECK(state == cudaSuccess);
  if (byte_size > 1024 * 1024) {//申请字节数大于1M
    auto& big_buffers = big_buffers_map_[id];//键是id，值是vector数组存放显存
    int sel_id = -1;//表示能不能从显存集合中取出
    for (int i = 0; i < big_buffers.size(); i++) {//显存集合之中遍历
      //遍历big buffer里面每一个项目，满足要求(内存块大小大于所需要的)
      if (big_buffers[i].byte_size >= byte_size && !big_buffers[i].busy &&
          big_buffers[i].byte_size - byte_size < 1 * 1024 * 1024) {//还要要求空闲的小于1mb，避免内存浪费，还要求未被占用，大小足够
        if (sel_id == -1 || big_buffers[sel_id].byte_size > big_buffers[i].byte_size) {//新的显存区域更小，肯定优先选择显存区域更小的，避免浪费
          sel_id = i;
        }
      }
    }
    //直接返回所需要的
    if (sel_id != -1) {
      big_buffers[sel_id].busy = true;//busy表示为正在使用
      return big_buffers[sel_id].data;//返回所需要的显存
    }
   //没有满足要求的，再去调用cudaMalloc
    void* ptr = nullptr;//所分配的指针
    state = cudaMalloc(&ptr, byte_size);//cuda获取指针，没有上述步骤，很容易出现重复的显存的申请和释放
    if (cudaSuccess != state) {//看结果是不是cudaSuccess,表示cuda操作完成
      char buf[256];//错误处理
      snprintf(buf, 256,
               "Error: CUDA error when allocating %lu MB memory! maybe there's no enough memory "
               "left on  device.",
               byte_size >> 20);//将错误信息格式化到缓存中
      LOG(ERROR) << buf;//将缓冲区错误输出到日志系统
      return nullptr;
    }
    big_buffers.emplace_back(ptr, byte_size, true);//那个vector里面加入新申请到的显存
    return ptr;
  }

  auto& cuda_buffers = cuda_buffers_map_[id];//不是大于imb，就从普通buffer中去取
  for (int i = 0; i < cuda_buffers.size(); i++) {//这里类似于上面的
    if (cuda_buffers[i].byte_size >= byte_size && !cuda_buffers[i].busy) {//块要大于指定字节数，且没有占用
      cuda_buffers[i].busy = true;
      no_busy_cnt_[id] -= cuda_buffers[i].byte_size;//在申请的回收中，一块表的显存被申请了，空闲的数量也会减少，不知道为什么大显存中没有出现
      return cuda_buffers[i].data;
    }
  }
  void* ptr = nullptr;//否则重新申请
  state = cudaMalloc(&ptr, byte_size);//直接这样申请会造成重复的申请何释放
  if (cudaSuccess != state) {
    char buf[256];
    snprintf(buf, 256,
             "Error: CUDA error when allocating %lu MB memory! maybe there's no enough memory "
             "left on  device.",
             byte_size >> 20);//安全版本字符串格式函数，右移byte_size字节转为mb
    LOG(ERROR) << buf;//日志系统记录错误
    return nullptr;
  }
  cuda_buffers.emplace_back(ptr, byte_size, true);//申请到的小块显存放到cuda_buffers表中。
  return ptr;
}

void CUDADeviceAllocator::release(void* ptr) const {
  if (!ptr) {
    return;
  }
  if (cuda_buffers_map_.empty()) {//无缓存显存也直接返回
    return;
  }
  cudaError_t state = cudaSuccess;
  for (auto& it : cuda_buffers_map_) {//小显存集合，这里逻辑是空闲显存太多，清理
    if (no_busy_cnt_[it.first] > 1024 * 1024 * 1024) {//空闲显存太多，需要进行清空，大于1GB
      auto& cuda_buffers = it.second;
      std::vector<CudaMemoryBuffer> temp;//临时显存集合
      for (int i = 0; i < cuda_buffers.size(); i++) {
        if (!cuda_buffers[i].busy) {//如果这个表为空闲
          state = cudaSetDevice(it.first);//切换cuda设备,避免出现在a上分配显存在b上释放
          state = cudaFree(cuda_buffers[i].data);//释放显存
          CHECK(state == cudaSuccess)
              << "Error: CUDA error when release memory on device " << it.first;
        } else {
          temp.push_back(cuda_buffers[i]);//否则加入temp，避免将忙的内存不进行标识
        }
      }
      cuda_buffers.clear();
      it.second = temp;
      no_busy_cnt_[it.first] = 0;//清理之后就置为0
    }
  }

  for (auto& it : cuda_buffers_map_) {//小显存集合
    auto& cuda_buffers = it.second;//存放显存的vector
    for (int i = 0; i < cuda_buffers.size(); i++) {
      if (cuda_buffers[i].data == ptr) {//找到对应的指针
        no_busy_cnt_[it.first] += cuda_buffers[i].byte_size;//增加空闲显存的大小
        cuda_buffers[i].busy = false;//设为不忙
        return;
      }
    }
    auto& big_buffers = big_buffers_map_[it.first];//大块显存
    for (int i = 0; i < big_buffers.size(); i++) {
      if (big_buffers[i].data == ptr) {
        big_buffers[i].busy = false;//置为false
        return;
      }
    }
  }
  state = cudaFree(ptr);//释放显存
  CHECK(state == cudaSuccess) << "Error: CUDA error when release memory on device";
}
std::shared_ptr<CUDADeviceAllocator> CUDADeviceAllocatorFactory::instance = nullptr;

}  // namespace base