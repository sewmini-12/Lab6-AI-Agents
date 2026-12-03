# Lab 4 - LoRA / optional QLoRA

Use Python 3.12, preferably a supported CUDA GPU notebook.
```powershell
pip install -r requirements.txt
python train.py
# Optional supported NVIDIA GPU mode:
python train.py --qlora
```

The model is Qwen/Qwen2.5-0.5B-Instruct. `qa.json` contains 32 original fictional
computer-shop QA pairs, exceeding the minimum 30. `holdout.json` contains five
unseen questions, including an unknown-information test. These holdouts are
never used for training. Their reference answers derive from the same fictional
policies; this is not a claim of broad generalization.

GPU availability/name/memory are measured and saved to `outputs/hardware.json`.
A GPU accelerates the parallel matrix operations in training; QLoRA reduces
base-weight memory using 4-bit NF4 and trains low-rank adapters. CPU LoRA is
available but slow. The environment was not claimed to have any particular GPU.

LoRA settings: rank 8, alpha 16, dropout .05, query/value projection adapters.
The model's original weights stay frozen. TRL SFTTrainer uses chat-formatted
system/user/assistant messages, batch 1, accumulation 4 and three epochs.
Training uses full-sequence loss (not assistant-only masking).

Original and tuned models use the same questions, prompt, greedy decoding and
generation length. The original comparison disables the adapter. Results,
references and seen/unseen labels are saved in `outputs/comparison.json`.
Tasks 7 and 8 in the sheet repeat the same instruction; one paired comparison
covers both. Inspect factual agreement, unknown-answer handling and verbosity.
No accuracy gain is asserted without running and scoring these outputs.

Adapters and tokenizer save in `outputs/adapter`. Reload with PEFT's
`AutoPeftModelForCausalLM.from_pretrained('outputs/adapter')` and the saved
tokenizer; retain access to the original Hugging Face base model.

Training was not executed during preparation. Small data may memorize policies,
overfit or hallucinate. RAG is often preferable for frequently changing facts.
Fictional policies are educational examples, not legal/commercial advice.

Sources: https://huggingface.co/docs/trl/sft_trainer
and https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
