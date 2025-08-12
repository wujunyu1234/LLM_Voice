#include <base/base.h>
#include <base/tick.h>
#include <glog/logging.h>
#include "model/llama3.h"
int32_t generate(const model::LLama2Model& model, const std::string& sentence, int total_steps,
                 bool need_output = false) {
  auto tokens = model.encode(sentence);//sentence是用户初始输入，转换为单词的编码数组
  int32_t prompt_len = tokens.size();//提示词的大小
  LOG_IF(FATAL, tokens.empty()) << "The tokens is empty.";

  int32_t pos = 0;//当前生成的位置
  int32_t next = -1;//下一个生成的token
  bool is_prompt = true;
  const auto& prompt_embedding = model.embedding(tokens);//获取输入token的embedding
  tensor::Tensor pos_tensor = model.get_buffer(model::ModelBufferType::kInputPos);//获取当前生成的位置

  std::vector<int32_t> words;
  while (pos < total_steps) {//直到总步长
    pos_tensor.index<int32_t>(0) = pos;
    if (pos < prompt_len - 1) {//prompt部分
      tensor::Tensor input = model.fill_input(pos_tensor, prompt_embedding, is_prompt);//获得实际输入的嵌入层
      model.predict(input, pos_tensor, is_prompt, next);
    } else {//进入生成阶段
      is_prompt = false;//表示为生成模式
      tokens = std::vector<int32_t>{next};//上一个生成的token作为输入
      const auto& token_embedding = model.embedding(tokens);
      tensor::Tensor input = model.fill_input(pos_tensor, token_embedding, is_prompt);//填充输入，用于构造tensor
      model.predict(input, pos_tensor, is_prompt, next);//预测下一个
    }
    if (model.is_sentence_ending(next)) {
      break;//结束则退出
    }
    if (is_prompt) {
      next = tokens.at(pos + 1);
      words.push_back(next);//放到输出中
    } else {
      words.push_back(next);
    }

    pos += 1;
  }
  if (need_output) {//将结果解码并输出
    printf("%s ", model.decode(words).data());
    fflush(stdout);
  }
  return std::min(pos, total_steps);
}


int main(int argc, char* argv[]) {//这是小demo，用来测试的，输入一个文本，输出一段话
  if (argc != 3) {
    LOG(INFO) << "Usage: ./demo checkpoint path tokenizer path";
    return -1;
  }
  const char* checkpoint_path = argv[1];  // e.g. out/model.bin 模型位置
  const char* tokenizer_path = argv[2];  //词表位置

  model::LLama2Model model(base::TokenizerType::kEncodeBpe, tokenizer_path,
    checkpoint_path, false);//最后一个参数为true表示加载的是量化后的模型
  auto init_status = model.init(base::DeviceType::kDeviceCUDA);//模型初始化
  if (!init_status) {
    LOG(FATAL) << "The model init failed, the error code is: " << init_status.get_err_code();
  }
  const std::string& sentence = "hello";//输入hello期待产生输出

  auto start = std::chrono::steady_clock::now();
  printf("Generating...\n");
  fflush(stdout);
  int steps = generate(model, sentence, 128, true);//调用生成函数
  auto end = std::chrono::steady_clock::now();
  auto duration = std::chrono::duration<double>(end - start).count();
  printf("\nsteps/s:%lf\n", static_cast<double>(steps) / duration);//返回每秒的token数。
  fflush(stdout);
  return 0;
}
