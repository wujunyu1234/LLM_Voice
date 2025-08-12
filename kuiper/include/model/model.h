#ifndef KUIPER_INCLUDE_MODEL_MODEL_H_
#define KUIPER_INCLUDE_MODEL_MODEL_H_
#include <op/embedding.h>
#include <map>
#include <string>
#include "config.h"
#include "op/encode.h"
#include "op/layer.h"
#include "raw_model_data.h"
#include "sampler/argmax_sampler.h"
#include "sentencepiece_processor.h"
#include "tensor/tensor.h"

namespace model {
class Model {//定义深度学习模型的核心接口和调用功能
 public:
  explicit Model(base::TokenizerType tokenizer_type, base::ModelType model_type,
                 std::string token_path, std::string model_path, bool is_quant_model);

  virtual base::Status init(base::DeviceType device_type) = 0;//纯虚函数，初始化模型

  virtual base::Status predict(const tensor::Tensor& input, const tensor::Tensor& pos_tensor,
                               bool is_prompt, int& next) const = 0;//完成生成流程

  virtual base::Status forward(const tensor::Tensor& input, const tensor::Tensor& pos_tensor,
                               int& next) const = 0;//单步计算

  base::ModelType model_type() const;//获得该模型的一些属性

  const std::string& token_path() const;

  const std::string& model_path() const;

  virtual tensor::Tensor& get_buffer(ModelBufferType buffer_idx);//根据类型访问中间结果缓冲区

  virtual const tensor::Tensor& get_buffer(ModelBufferType buffer_idx) const;

  virtual bool is_sentence_ending(int32_t token_idx) const;//给定tokenId是否代表结束标志

  virtual std::string decode(int32_t token_idx) const;//编码解码

  virtual std::string decode(std::vector<int32_t> token_idxs) const;

  /////////////////////////////////////////////////////
  /////////////////////////////////////////////////////
  virtual std::vector<int32_t> encode(const std::string& sentence) const;
  //kv存储管理
  virtual std::pair<tensor::Tensor, tensor::Tensor> slice_kv_cache(int32_t layer_idx,
                                                                   int32_t token_pos) const;

  virtual op::EmbeddingOutput embedding(const std::vector<int>& tokens) const = 0;//转换为词嵌入向量

  virtual tensor::Tensor fill_input(const tensor::Tensor& pos_tensor,
                                    const op::EmbeddingOutput& embedding_output,
                                    bool is_prompt) const;//填充单词的输入，获得实际的嵌入层

 protected:
  virtual base::Status insert_buffer(ModelBufferType buffer_idx, const tensor::Tensor& tensor);//插入到模型缓冲区中

  virtual base::Status read_model_file();//从文件加载权重

  virtual base::Status create_encode_layer();

  virtual base::Status gen_model_from_file();//解析模型权重文件

  virtual base::Status generate_model_infos(const ModelConfig& config) const;//根据配置文件生成运行时参数
  //后处理(采样等)
  virtual int32_t post_processing(const tensor::Tensor& pos, bool is_prompt) const = 0;

 private:
  virtual void init_mem() = 0;//预分配模型所需的内存

  virtual base::Status create_layers() = 0;//四个都是模型结构构建

  virtual void create_param_layers() = 0;

  virtual void create_nonparam_layers() = 0;

  virtual void create_param_quant_layers() = 0;

 protected:
  int32_t group_size_ = 1;
  bool is_quant_model_ = false;//量化
  std::unique_ptr<TransformerConfig> config_;//配置信息

  std::string token_path_;//词表路径
  std::string model_path_;//模型权重路径
  std::unique_ptr<op::EncodeLayerBase> encode_layer_;//词编码层
  std::map<ModelBufferType, tensor::Tensor> buffers_;//中间结果键值对
  std::unique_ptr<sampler::Sampler> sampler_;//采样器
  std::shared_ptr<RawModelData> raw_model_data_;//原始模型权重数据
  base::DeviceType device_type_ = base::DeviceType::kDeviceUnknown;//设备类型
  base::ModelType model_type_ = base::ModelType::kModelTypeUnknown;//模型类型
  base::TokenizerType tokenizer_type_ = base::TokenizerType::kEncodeUnknown;//编码类型
};
}  // namespace model
#endif  // KUIPER_INCLUDE_MODEL_MODEL_H_
