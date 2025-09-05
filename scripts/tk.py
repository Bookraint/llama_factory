#!/bin/bash

# 完整的tokenized数据训练流程示例
# 此脚本展示了从原始数据到训练的完整流程

set -e  # 遇到错误立即退出

# ========== 配置参数 ==========
MODEL_PATH="/gemini/space/tianshuyu/models/Qwen3-8B-Base"
RAW_DATA_PATH="/gemini/space/tianshuyu/data/raw/qwen_sft_sharegpt.json"  # 原始数据路径
TOKENIZED_DATA_PATH="/gemini/space/tianshuyu/data/tokenized_qwen3_sft"   # tokenized数据保存路径
OUTPUT_PATH="/gemini/space/tianshuyu/output/qwen3-8b-sft-tokenized"     # 训练输出路径

# 数据预处理参数
DATA_FORMAT="sharegpt"  # 数据格式: sharegpt, alpaca, jsonl
TEMPLATE="default"      # 模板名称
CUTOFF_LEN=4096        # 最大序列长度
VAL_SIZE=0.1           # 验证集比例

# 训练参数
BATCH_SIZE=4
GRAD_ACCUM_STEPS=4
LEARNING_RATE=5e-6
NUM_EPOCHS=3
SAVE_STEPS=1000

echo "=========================================="
echo "🚀 开始完整的tokenized数据训练流程"
echo "=========================================="
echo "模型路径: $MODEL_PATH"
echo "原始数据: $RAW_DATA_PATH"
echo "Tokenized数据: $TOKENIZED_DATA_PATH"
echo "输出路径: $OUTPUT_PATH"
echo "=========================================="

# ========== 步骤1: 数据预处理 ==========
echo "📝 步骤1: 数据预处理 (原始数据 -> tokenized数据)"

if [ ! -f "$RAW_DATA_PATH" ]; then
    echo "❌ 错误: 原始数据文件不存在: $RAW_DATA_PATH"
    echo "请确保原始数据文件存在并且路径正确"
    exit 1
fi

if [ -d "$TOKENIZED_DATA_PATH" ]; then
    echo "⚠️  警告: Tokenized数据目录已存在，是否要重新生成? (y/n)"
    read -r response
    if [[ "$response" =~ ^[Yy]$ ]]; then
        echo "🗑️  删除现有tokenized数据..."
        rm -rf "$TOKENIZED_DATA_PATH"
    else
        echo "⏭️  跳过数据预处理步骤"
        goto_training=true
    fi
fi

if [ "$goto_training" != "true" ]; then
    echo "🔄 开始数据预处理..."
    python scripts/preprocess_tokenized_data.py \
        --model_path "$MODEL_PATH" \
        --input_data "$RAW_DATA_PATH" \
        --output_path "$TOKENIZED_DATA_PATH" \
        --data_format "$DATA_FORMAT" \
        --template "$TEMPLATE" \
        --cutoff_len "$CUTOFF_LEN" \
        --val_size "$VAL_SIZE" \
        --mask_history
    
    echo "✅ 数据预处理完成!"
fi

# ========== 步骤2: 训练模型 ==========
echo ""
echo "🎯 步骤2: 开始模型训练"

# 检查tokenized数据
if [ ! -d "$TOKENIZED_DATA_PATH" ]; then
    echo "❌ 错误: Tokenized数据不存在: $TOKENIZED_DATA_PATH"
    exit 1
fi

# 设置分布式训练参数
MASTER_ADDR=localhost
MASTER_PORT=$(shuf -n 1 -i 10000-65535)
NNODES=1
NODE_RANK=0
NPROC_PER_NODE=`python -c "import torch; print(torch.cuda.device_count())"`

DISTRIBUTED_ARGS="
    --nproc_per_node $NPROC_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

echo "GPU数量: $NPROC_PER_NODE"
echo "Master Port: $MASTER_PORT"

# 创建输出目录
mkdir -p "$OUTPUT_PATH"

# 开始训练
echo "🚀 启动训练..."
torchrun $DISTRIBUTED_ARGS src/train.py \
    --deepspeed examples/deepspeed/ds_z3_config.json \
    --stage sft \
    --do_train \
    --use_fast_tokenizer \
    --flash_attn auto \
    --model_name_or_path "$MODEL_PATH" \
    --tokenized_path "$TOKENIZED_DATA_PATH" \
    --template "$TEMPLATE" \
    --finetuning_type full \
    --lora_target q_proj,v_proj \
    --output_dir "$OUTPUT_PATH" \
    --overwrite_output_dir \
    --warmup_steps 100 \
    --weight_decay 0.1 \
    --per_device_train_batch_size "$BATCH_SIZE" \
    --gradient_accumulation_steps "$GRAD_ACCUM_STEPS" \
    --ddp_timeout 9000 \
    --learning_rate "$LEARNING_RATE" \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --cutoff_len "$CUTOFF_LEN" \
    --save_steps "$SAVE_STEPS" \
    --plot_loss \
    --num_train_epochs "$NUM_EPOCHS" \
    --bf16

echo ""
echo "🎉 训练完成!"
echo "=========================================="
echo "📁 模型输出路径: $OUTPUT_PATH"
echo "📊 训练日志和图表已保存"
echo "=========================================="

# ========== 步骤3: 显示结果摘要 ==========
echo ""
echo "📋 训练摘要:"
echo "  - 使用了预处理的tokenized数据"
echo "  - 避免了训练时的实时tokenization开销"
echo "  - 数据加载速度更快，训练效率更高"
echo ""
echo "💡 后续使用建议:"
echo "  1. 可以重复使用tokenized数据进行多次训练实验"
echo "  2. 如需修改数据，重新运行预处理脚本即可"
echo "  3. 可以使用不同的训练参数快速进行消融实验"
echo ""
echo "✨ 流程完成!"
