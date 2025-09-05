#!/bin/bash

# Qwen3 8B SFT训练脚本 - 使用预先tokenized的数据
# 使用方法:
# 1. 先运行预处理脚本生成tokenized数据
# 2. 运行此脚本进行训练

MASTER_ADDR=localhost
MASTER_PORT=$(shuf -n 1 -i 10000-65535)
NNODES=1
NODE_RANK=0
NPROC_PER_NODE=`python -c "import torch; print(torch.cuda.device_count())"`

# 配置路径
DS_CONFIG_PATH="examples/deepspeed/ds_z3_config.json"
MODEL_PATH="/gemini/space/tianshuyu/models/Qwen3-8B-Base"
TOKENIZED_DATA_PATH="/gemini/space/tianshuyu/data/tokenized_qwen3_sft"  # 预处理后的tokenized数据路径
OUTPUT_PATH="/gemini/space/tianshuyu/output/qwen3-8b-sft-tokenized"

# 分布式训练参数
DISTRIBUTED_ARGS="
    --nproc_per_node $NPROC_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

echo "=== 开始训练 Qwen3 8B (使用预处理的tokenized数据) ==="
echo "模型路径: $MODEL_PATH"
echo "Tokenized数据路径: $TOKENIZED_DATA_PATH"
echo "输出路径: $OUTPUT_PATH"
echo "GPU数量: $NPROC_PER_NODE"
echo "=================================================="

# 检查tokenized数据是否存在
if [ ! -d "$TOKENIZED_DATA_PATH" ]; then
    echo "❌ 错误: Tokenized数据路径不存在: $TOKENIZED_DATA_PATH"
    echo "请先运行数据预处理脚本:"
    echo "python scripts/preprocess_tokenized_data.py \\"
    echo "    --model_path $MODEL_PATH \\"
    echo "    --input_data /path/to/your/raw/data.json \\"
    echo "    --output_path $TOKENIZED_DATA_PATH \\"
    echo "    --data_format sharegpt \\"
    echo "    --template default \\"
    echo "    --cutoff_len 4096"
    exit 1
fi

# 启动训练
torchrun $DISTRIBUTED_ARGS src/train.py \
    --deepspeed $DS_CONFIG_PATH \
    --stage sft \
    --do_train \
    --use_fast_tokenizer \
    --flash_attn auto \
    --model_name_or_path $MODEL_PATH \
    --tokenized_path $TOKENIZED_DATA_PATH \
    --template default \
    --finetuning_type full \
    --lora_target q_proj,v_proj \
    --output_dir $OUTPUT_PATH \
    --overwrite_output_dir \
    --warmup_steps 100 \
    --weight_decay 0.1 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --ddp_timeout 9000 \
    --learning_rate 5e-6 \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --cutoff_len 4096 \
    --save_steps 1000 \
    --plot_loss \
    --num_train_epochs 3 \
    --bf16

echo "=== 训练完成! ==="
echo "输出模型保存在: $OUTPUT_PATH"
