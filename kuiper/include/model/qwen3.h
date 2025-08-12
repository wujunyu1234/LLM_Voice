#ifndef KUIPER_INCLUDE_MODEL_LLAMA_H_
#define KUIPER_INCLUDE_MODEL_LLAMA_H_
#include <base/cuda_config.h>
#include "model.h"
#include "op/add.h"
#include "op/embedding.h"
#include "op/rope.h"
#include "op/swiglu.h"
namespace model {
struct QWen3TransformerConfig {//模型配置结构体
  int32_t kv_dim_ = 0;//k/v的维度
  int32_t kv_mul_ = 0;
  int32_t head_size_ = 0;//注意力头的尺寸
  int32_t immediate_size_ = 0;//中间层尺寸
  int32_t vocab_size_ = 0;//词表大小

  int32_t dim_ = 0;//模型维度
  int32_t hidden_dim_ = 0;//隐藏层维度
  int32_t layer_num_ = 0;//transformer层数
  int32_t head_num_ = 0;//注意力头数量
  int32_t kv_head_num_ = 0;//kv头数量
  int32_t seq_len_ = 0;//序列长度
  bool is_shared_weight_ = false;//是否共享权重
};

struct Qwen3Layers {
  std::shared_ptr<op::Layer> add_layer_;//基础层
  std::shared_ptr<op::Layer> rope_layer_;
  std::shared_ptr<op::Layer> swiglu_layer_;
  std::shared_ptr<op::Layer> mha_layer_;

  std::vector<std::shared_ptr<op::Layer>> wq_layers_;//注意力相关层
  std::vector<std::shared_ptr<op::Layer>> wk_layers_;
  std::vector<std::shared_ptr<op::Layer>> wv_layers_;
  std::vector<std::shared_ptr<op::Layer>> wo_layers_;

  std::vector<std::shared_ptr<op::Layer>> w1_layers_;//前馈网络层
  std::vector<std::shared_ptr<op::Layer>> w2_layers_;
  std::vector<std::shared_ptr<op::Layer>> rmsnorm_layers_;//归一化层
  std::vector<std::shared_ptr<op::Layer>> w3_layers_;
  std::shared_ptr<op::Layer> cls_layer_;//分类层

  std::shared_ptr<op::Layer> embedding_layer_;//嵌入层

  void to_cuda(std::shared_ptr<kernel::CudaConfig> config);
};

class Qwen3Model : public Model {
 public:
  explicit Qwen3Model(base::TokenizerType tokenizer_type, std::string token_path,
                      std::string model_path, bool is_quant_model);

  base::Status init(base::DeviceType device_type) override;//初始化模型

  base::Status predict(const tensor::Tensor& input, const tensor::Tensor& pos_tensor,
                       bool is_prompt, int& next) const override;//执行预测

  base::Status forward(const tensor::Tensor& input, const tensor::Tensor& pos_tensor,
                       int& next) const override;//前向传播

  op::EmbeddingOutput embedding(const std::vector<int>& tokens) const override;//获取词嵌入

 private:
  void init_mem() override;//初始化各个内存

  base::Status create_layers() override;//创建所有层

  void create_param_layers() override;

  void create_nonparam_layers() override;

  void create_param_quant_layers() override;

  void attention_mha(int32_t layer_idx, const tensor::Tensor& pos_tensor) const;//各种注意力机制相关算法

  void attention_rms(int32_t layer_idx, const tensor::Tensor& input) const;

  void feed_forward(int32_t layer_idx, const tensor::Tensor& input) const;

  void attention_qkv(int32_t layer_idx, const tensor::Tensor& pos_tensor) const;

  void cls_logits(const tensor::Tensor& input) const;

  int32_t post_processing(const tensor::Tensor& pos, bool is_prompt) const override;//后处理

 private:
  std::shared_ptr<kernel::CudaConfig> cuda_config_;//cuda配置，主要是配置了一些流
  std::unique_ptr<Qwen3Layers> qwen_layers_;//模型层结构，应该包含了模型所有层
};
}  // namespace model

#endif