conda activate llama
llamafactory-cli train run_yaml/qwen3_8b_sft_0902_baseline.yaml

# infer
llamafactory-cli chat run_yaml/infer/infer_qwen3_8b_sft.yaml

wandb: 328d83bbbbd0822e2cc22d5a5d401fcfefdd19e7