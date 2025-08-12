#ifndef KUIPER_INCLUDE_BASE_BASE_H_
#define KUIPER_INCLUDE_BASE_BASE_H_
#include <glog/logging.h>
#include <cstdint>
#include <string>
//显示标记未使用变量？，避免报错，转为void类型，丢弃该值，这样设计避免展宏在复杂语句中出现的问题
#define UNUSED(expr) \
  do {               \
    (void)(expr);    \
  } while (0)

namespace model {
enum class ModelBufferType {//枚举类，表示模型不同缓冲区的类型，代指不同的存放结果
  kInputTokens = 0,
  kInputEmbeddings = 1,
  kOutputRMSNorm = 2,
  kKeyCache = 3,
  kValueCache = 4,
  kQuery = 5,
  kInputPos = 6,
  kScoreStorage = 7,
  kOutputMHA = 8,
  kAttnOutput = 9,
  kW1Output = 10,
  kW2Output = 11,
  kW3Output = 12,
  kFFNRMSNorm = 13,
  kForwardOutput = 15,
  kForwardOutputCPU = 16,

  kSinCache = 17,
  kCosCache = 18,
};
}

namespace base {
enum class DeviceType : uint8_t {//设备类型
  kDeviceUnknown = 0,
  kDeviceCPU = 1,
  kDeviceCUDA = 2,
};

enum class DataType : uint8_t {//数据类型
  kDataTypeUnknown = 0,
  kDataTypeFp32 = 1,
  kDataTypeInt8 = 2,
  kDataTypeInt32 = 3,
};

enum class ModelType : uint8_t {//模型类型
  kModelTypeUnknown = 0,
  kModelTypeLLama2 = 1,
};

inline size_t DataTypeSize(DataType data_type) {//根据数据类型返回对应数据类型的字节大小
  if (data_type == DataType::kDataTypeFp32) {
    return sizeof(float);
  } else if (data_type == DataType::kDataTypeInt8) {
    return sizeof(int8_t);
  } else if (data_type == DataType::kDataTypeInt32) {
    return sizeof(int32_t);
  } else {
    return 0;
  }
}

class NoCopyable {//一个禁止拷贝的基类实现
 protected:
  NoCopyable() = default;

  ~NoCopyable() = default;

  NoCopyable(const NoCopyable&) = delete;//将拷贝构造函数和拷贝赋值函数delete了

  NoCopyable& operator=(const NoCopyable&) = delete;
};

enum StatusCode : uint8_t {//状态枚举
  kSuccess = 0,
  kFunctionUnImplement = 1,
  kPathNotValid = 2,
  kModelParseError = 3,
  kInternalError = 5,
  kKeyValueHasExist = 6,
  kInvalidArgument = 7,
};

enum class TokenizerType {//编码类型枚举
  kEncodeUnknown = -1,
  kEncodeSpe = 0,
  kEncodeBpe = 1,
};

class Status {//表示操作状态或错误条件的c++类
 public:
  Status(int code = StatusCode::kSuccess, std::string err_message = "");//状态码、错误信息

  Status(const Status& other) = default;

  Status& operator=(const Status& other) = default;

  Status& operator=(int code);//运算符重载

  bool operator==(int code) const;

  bool operator!=(int code) const;

  operator int() const;//可转为整数，这是类型转换运算符，函数名就是返回值类型

  operator bool() const;

  int32_t get_err_code() const;//获取状态码

  const std::string& get_err_msg() const;//获取错误信息

  void set_err_msg(const std::string& err_msg);//设置错误信息

 private:
  int code_ = StatusCode::kSuccess;//状态码
  std::string message_;//错误信息
};

namespace error {//下面宏是检查函数调用的返回状态，失败则记录致命错误并中止程序
#define STATUS_CHECK(call)                                                                 \
  do {                                                                                     \
    const base::Status& status = call;                                                     \
    if (!status) {                                                                         \
      const size_t buf_size = 512;                                                         \
      char buf[buf_size];                                                                  \
      snprintf(buf, buf_size - 1,                                                          \
               "Infer error\n File:%s Line:%d\n Error code:%d\n Error msg:%s\n", __FILE__, \
               __LINE__, int(status), status.get_err_msg().c_str());                       \
      LOG(FATAL) << buf;                                                                   \
    }                                                                                      \
  } while (0)
//上面的宏如果状态失败，就输出错误信息
Status Success(const std::string& err_msg = "");//成功状态

Status FunctionNotImplement(const std::string& err_msg = "");//功能未实现错误

Status PathNotValid(const std::string& err_msg = "");//路径无效错误

Status ModelParseError(const std::string& err_msg = "");//模型解析错误

Status InternalError(const std::string& err_msg = "");

Status KeyHasExits(const std::string& err_msg = "");

Status InvalidArgument(const std::string& err_msg = "");

}  // namespace error

std::ostream& operator<<(std::ostream& os, const Status& x);//将status对象输出到标准输出流

}  // namespace base
#endif  // KUIPER_INCLUDE_BASE_BASE_H_
