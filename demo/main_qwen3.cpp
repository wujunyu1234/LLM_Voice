#include <base/base.h>
#include <base/tick.h>
#include <glog/logging.h>
#include "model/qwen3.h"
int32_t generate(const model::Qwen3Model& model, const std::string& sentence, int total_steps,
                 bool need_output = false) {
  auto tokens = model.encode(sentence);//编码为tokenId序列//
  int32_t prompt_len = tokens.size();//token长度
  LOG_IF(FATAL, tokens.empty()) << "The tokens is empty.";//表明如果为空记录错误日志

  int32_t pos = 0;//当前处理的token的位置
  int32_t next = tokens.at(pos);//初始token
  bool is_prompt = true;//标记是否正在处理输入
  const auto& prompt_embedding = model.embedding(tokens);//输入token的嵌入向量
  tensor::Tensor pos_tensor = model.get_buffer(model::ModelBufferType::kInputPos);//位置编码tensor，专门存储当前token索引的缓冲区

  std::vector<int32_t> words;//存储生成的tokenId
  while (pos < total_steps) {
    pos_tensor.index<int32_t>(0) = pos;//更新当前位置编码
    if (pos < prompt_len - 1) {//表明在提示阶段
      tensor::Tensor input = model.fill_input(pos_tensor, prompt_embedding, is_prompt);
      model.predict(input, pos_tensor, is_prompt, next);//分别是输入的token嵌入向量、当前处理的位置、是否是输入阶段、预测下一个tokenId用引用
    } else {
      //生成阶段用上一个预测的token作为新输入，输入还剩一个token就进入这里。
      is_prompt = false;
      tokens = std::vector<int32_t>{next};//上一个预测出来的next
      const auto& token_embedding = model.embedding(tokens);//转为嵌入向量
      tensor::Tensor input = model.fill_input(pos_tensor, token_embedding, is_prompt);//输入，当前处理的是第几个
      model.predict(input, pos_tensor, is_prompt, next);
      //过滤特殊token
      if (next != 151645 && next != 151644) {
        words.push_back(next);
      }
    }
    //终止条件检查
    if (model.is_sentence_ending(next)) {
      break;
    }
    if (is_prompt) {
      next = tokens.at(pos + 1);//输入阶段读取下一个token.
    }
    pos += 1;
  }
  if (need_output) {//是否输出推理结果
    printf("%s ", model.decode(words).data());//输出答案
    fflush(stdout);
  }
  return std::min(pos, total_steps);//应该是返回总的生成数
}

std::string fill_template(const std::string& content) {//生成qwen要求的问答输入格式
  const std::string format =
      "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n";//预定义的对话模板，%s是占位符
  std::string result = format;
  size_t pos = result.find("%s");//找到占位符的位置
  if (pos != std::string::npos) {//表示不是未找到
    result.replace(pos, 2, content);//将占位符替换为用户输入内容
  }
  return result;
}

int main(int argc, char* argv[]) {//qwen3大模型操作的主函数
  if (argc != 3) {//参数是否为2
    LOG(INFO) << "Usage: ./demo checkpoint path tokenizer path";
    return -1;
  }
  const char* checkpoint_path = argv[1];  //模型权重路径
  const char* tokenizer_path = argv[2];  //分词器配置路径

  model::Qwen3Model model(base::TokenizerType::kEncodeBpe, tokenizer_path, checkpoint_path, false);//BPE分词，分词器路径、模型权重路径、是否是量化
  auto init_status = model.init(base::DeviceType::kDeviceCUDA);//初始化模型
  if (!init_status) {
    LOG(FATAL) << "The model init failed, the error code is: " << init_status.get_err_code();
  }

  std::string hi = "What is AI?";//
  std::cout << hi << "\n";
  const std::string& sentence = fill_template(hi);//增加对话前缀，让这个能够实现问答
  auto start = std::chrono::steady_clock::now();
  fflush(stdout);//清空输出缓冲区
  int steps = generate(model, sentence, 2560, true);//生成文本
  auto end = std::chrono::steady_clock::now();
  auto duration = std::chrono::duration<double>(end - start).count();//时间间隔
  printf("\nsteps:%d\n", steps);//总生成token数
  printf("\nduration:%lf\n", duration);//总耗时
  printf("\nsteps/s:%lf\n", static_cast<double>(steps) / duration);//每秒token数
  fflush(stdout);
  return 0;
}