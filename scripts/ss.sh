# 使用Tokenized数据进行训练

本文档说明如何使用预处理的tokenized数据来替代JSONL格式的数据进行训练，以提高训练效率。

## 🎯 优势

使用tokenized数据的优势：
- **更快的数据加载**: 跳过训练时的实时tokenization过程
- **节省内存**: 避免重复的数据预处理开销
- **更好的可重现性**: 预处理一次，多次使用
- **便于实验**: 可以快速尝试不同的训练参数

## 📁 文件说明

- `scripts/preprocess_tokenized_data.py` - 完整的数据预处理脚本
- `scripts/simple_tokenize.py` - 简化版tokenization脚本
- `run_script/run_qwen3_8b_sft_tokenized.sh` - 专用于tokenized数据的训练脚本
- `run_script/full_pipeline_tokenized.sh` - 完整流程示例脚本
- `run_script/run_qwen3_8b_sft.sh` - 修改后的原始训练脚本(支持两种模式)

## 🚀 使用方法

### 方法1: 使用简化脚本 (推荐)

#### 步骤1: 数据预处理
```bash
python scripts/simple_tokenize.py \
    --model_path "/gemini/space/tianshuyu/models/Qwen3-8B-Base" \
    --data_path "/path/to/your/data.json" \
    --output_path "/gemini/space/tianshuyu/data/tokenized_qwen3_sft" \
    --max_length 4096 \
    --template default \
    --val_ratio 0.1
```

#### 步骤2: 开始训练
```bash
# 方式A: 使用专用脚本
bash run_script/run_qwen3_8b_sft_tokenized.sh

# 方式B: 使用修改后的原始脚本
export TOKENIZED_DATA_PATH="/gemini/space/tianshuyu/data/tokenized_qwen3_sft"
bash run_script/run_qwen3_8b_sft.sh
```

### 方法2: 使用完整脚本

#### 一键完成整个流程
```bash
# 编辑 full_pipeline_tokenized.sh 中的路径配置
# 然后运行:
bash run_script/full_pipeline_tokenized.sh
```

### 方法3: 使用完整预处理脚本

```bash
python scripts/preprocess_tokenized_data.py \
    --model_path "/gemini/space/tianshuyu/models/Qwen3-8B-Base" \
    --input_data "/path/to/your/data.json" \
    --output_path "/gemini/space/tianshuyu/data/tokenized_qwen3_sft" \
    --data_format sharegpt \
    --template default \
    --cutoff_len 4096 \
    --val_size 0.1 \
    --mask_history
```

## 📊 支持的数据格式

### ShareGPT格式
```json
[
  {
    "conversations": [
      {"from": "human", "value": "你好"},
      {"from": "gpt", "value": "你好！有什么可以帮助你的吗？"}
    ]
  }
]
```

### Alpaca格式
```json
[
  {
    "instruction": "请解释什么是机器学习",
    "input": "",
    "output": "机器学习是人工智能的一个分支..."
  }
]
```

### OpenAI Messages格式
```json
[
  {
    "messages": [
      {"role": "user", "content": "你好"},
      {"role": "assistant", "content": "你好！有什么可以帮助你的吗？"}
    ]
  }
]
```

## ⚙️ 配置参数

### 预处理参数
- `--model_path`: 模型路径（用于获取tokenizer）
- `--data_path`/`--input_data`: 输入数据文件路径
- `--output_path`: 输出tokenized数据的路径
- `--max_length`/`--cutoff_len`: 最大序列长度（默认4096）
- `--template`: 对话模板（默认default）
- `--val_ratio`/`--val_size`: 验证集比例（默认0.1）
- `--data_format`: 数据格式（sharegpt/alpaca/jsonl）

### 训练参数
在训练脚本中，主要区别是使用`--tokenized_path`替代`--dataset`:

```bash
# 传统方式
--dataset qwen_train_data

# Tokenized方式  
--tokenized_path /path/to/tokenized/data
```

## 🔧 修改现有训练脚本

要让现有的训练脚本支持tokenized数据，只需要做以下修改：

### 1. 添加tokenized数据路径变量
```bash
# 在脚本开头添加
TOKENIZED_DATA_PATH="/path/to/your/tokenized/data"  # 可选
```

### 2. 修改数据参数逻辑
```bash
# 替换原来的 --dataset 参数
if [ -n "$TOKENIZED_DATA_PATH" ] && [ -d "$TOKENIZED_DATA_PATH" ]; then
    DATASET_ARGS="--tokenized_path $TOKENIZED_DATA_PATH"
else
    DATASET_ARGS="--dataset your_dataset_name --overwrite_cache"
fi

# 在torchrun命令中使用
torchrun $DISTRIBUTED_ARGS src/train.py \
    ... \
    $DATASET_ARGS \
    ...
```

## 💡 最佳实践

1. **数据预处理**: 
   - 首次使用时先预处理数据
   - 预处理完成后可以重复使用

2. **路径管理**: 
   - 使用绝对路径避免路径错误
   - 为不同实验使用不同的输出目录

3. **参数调优**: 
   - `cutoff_len`要与训练时保持一致
   - 模板选择要匹配模型类型

4. **存储空间**: 
   - Tokenized数据会占用额外存储空间
   - 但换来的是训练效率的显著提升

## 🐛 常见问题

### Q: 预处理后的数据能否用于不同的训练配置？
A: 可以，只要模型、模板和cutoff_len相同即可。

### Q: 如何验证tokenized数据的正确性？
A: 预处理脚本会自动显示样本示例，可以检查tokenization结果。

### Q: 是否支持多GPU预处理？
A: 是的，预处理脚本支持`--num_proc`参数进行多进程处理。

### Q: 原始数据更新后如何处理？
A: 重新运行预处理脚本，覆盖旧的tokenized数据。

## 📈 性能对比

| 方式 | 数据加载时间 | 内存使用 | 训练启动时间 |
|------|-------------|----------|-------------|
| JSONL实时处理 | 较慢 | 较高 | 较慢 |
| Tokenized预处理 | 快 | 较低 | 快 |

使用tokenized数据通常可以将数据加载时间减少60-80%，特别是在大数据集上效果更明显。
