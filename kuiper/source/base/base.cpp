#include "base/base.h"

#include <string>
namespace base {
Status::Status(int code, std::string err_message)
    : code_(code), message_(std::move(err_message)) {}//构造函数

Status& Status::operator=(int code) {//赋值运算符
  code_ = code;//传入的整数进行赋值
  return *this;//返回支持链式赋值
};

bool Status::operator==(int code) const {
  if (code_ == code) {//进行比较
    return true;
  } else {
    return false;
  }
};

bool Status::operator!=(int code) const {
  if (code_ != code) {//也是和内部的code进行比较
    return true;
  } else {
    return false;
  }
};

Status::operator int() const { return code_; }//可以直接通过对象给一个int进行赋值

Status::operator bool() const {//可以给一个bool类型进行赋值
  return code_ == kSuccess;
}

int32_t Status::get_err_code() const {//返回错误码
  return code_;
}

const std::string& Status::get_err_msg() const { return message_; }//返回错误信息

void Status::set_err_msg(const std::string& err_msg) { message_ = err_msg; }

namespace error {
Status Success(const std::string& err_msg) { return Status{kSuccess, err_msg}; }//返回各种状态的函数

Status FunctionNotImplement(const std::string& err_msg) {
  return Status{kFunctionUnImplement, err_msg};
}

Status PathNotValid(const std::string& err_msg) {
  return Status{kPathNotValid, err_msg};
}

Status ModelParseError(const std::string& err_msg) {
  return Status{kModelParseError, err_msg};
}

Status InternalError(const std::string& err_msg) {
  return Status{kInternalError, err_msg};
}

Status InvalidArgument(const std::string& err_msg) {
  return Status{kInvalidArgument, err_msg};
}

Status KeyHasExits(const std::string& err_msg) {
  return Status{kKeyValueHasExist, err_msg};
}
}  // namespace error

std::ostream& operator<<(std::ostream& os, const Status& x) {//主要是输出错误信息
  os << x.get_err_msg();
  return os;
}

}  // namespace base