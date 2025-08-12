
#ifndef KUIPER_INCLUDE_OP_EMBEDDING_H_
#define KUIPER_INCLUDE_OP_EMBEDDING_H_
#include <utility>
#include "layer.h"
namespace op {
struct EmbeddingOutput {//定义了一个结构体，就是embedding层的输出内容
  tensor::Tensor input_tokens;//输入的token id序列
  tensor::Tensor input_embeddings;//输出的嵌入向量
  tensor::Tensor input_token_num;//实际
  explicit EmbeddingOutput(tensor::Tensor input_tokens, tensor::Tensor input_embeddings,
                           tensor::Tensor input_token_num)//分别是token Id集合  对应嵌入式层集合 和 大小。
      : input_tokens(std::move(input_tokens)),
        input_embeddings(std::move(input_embeddings)),
        input_token_num(std::move(input_token_num)) {}
};

class EmbeddingLayer : public LayerParam {
 public:
  explicit EmbeddingLayer(base::DeviceType device_type, int32_t dim, int32_t seq_len,
                          int32_t vocab_size);//构造函数，指定设备类型、向量维度(每个token映射到的连续向量空间维度)、单次处理最大token数量和词汇表大小

  base::Status check() const override;//检查有效性

  base::Status forward() override;//计算

 private:
  int32_t dim_ = 0;
  int32_t seq_len_ = 0;
  int32_t vocab_size_ = 0;
};
}  // namespace op
#endif  // KUIPER_INCLUDE_OP_EMBEDDING_H_
