"""Fine-tune a small instruction model with LoRA; optional CUDA-only QLoRA."""
import argparse
import json
from pathlib import Path
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parent
SYSTEM = 'You are a helpful assistant for the fictional ByteCampus computer shop. Do not invent policies you do not know.'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--qlora', action='store_true')
    parser.add_argument('--epochs', type=int, default=3)
    args = parser.parse_args()
    cuda = torch.cuda.is_available()
    if args.qlora and not cuda:
        parser.error('QLoRA mode requires a supported CUDA GPU. Use ordinary LoRA on CPU or a GPU notebook.')
    out = ROOT / 'outputs'
    out.mkdir(exist_ok=True)
    hardware = {'cuda_available': cuda, 'gpu': torch.cuda.get_device_name(0) if cuda else None,
                'memory_gb': torch.cuda.get_device_properties(0).total_memory / 2**30 if cuda else None}
    (out / 'hardware.json').write_text(json.dumps(hardware, indent=2))
    print(hardware)
    set_seed(42)
    name = 'Qwen/Qwen2.5-0.5B-Instruct'
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    dtype = torch.float16 if cuda else torch.float32
    kwargs = {'torch_dtype': dtype}
    if args.qlora:
        kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype), device_map='auto')
    base = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    if not args.qlora:
        base.to('cuda' if cuda else 'cpu')
    if args.qlora:
        base = prepare_model_for_kbit_training(base)
    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=.05, target_modules=['q_proj', 'v_proj'], bias='none', task_type='CAUSAL_LM')
    model = get_peft_model(base, lora)
    model.print_trainable_parameters()
    records = json.loads((ROOT / 'qa.json').read_text())
    # The separate holdout is never used by SFTTrainer or for checkpoint selection.
    train = [{'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': r['question']}, {'role': 'assistant', 'content': r['answer']}]} for r in records]
    tests = json.loads((ROOT / 'holdout.json').read_text())
    tests += [dict(records[0], kind='seen_training_question')]

    def answer(question):
        messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': question}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors='pt').to(model.get_input_embeddings().weight.device)
        model.eval()
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=100, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(generated[0, inputs.input_ids.size(1):], skip_special_tokens=True)

    with model.disable_adapter():
        before = [answer(r['question']) for r in tests]
    model.config.use_cache = False
    config = SFTConfig(output_dir=str(out / 'trainer'), num_train_epochs=args.epochs,
                       per_device_train_batch_size=1, gradient_accumulation_steps=4,
                       learning_rate=2e-4, max_length=256, logging_steps=1,
                       save_strategy='no', report_to='none', fp16=cuda, bf16=False,
                       gradient_checkpointing=False, seed=42)
    trainer = SFTTrainer(model=model, args=config, train_dataset=Dataset.from_list(train), processing_class=tokenizer)
    trainer.train()
    model.config.use_cache = True
    after = [answer(r['question']) for r in tests]
    results = [dict(r, original=a, fine_tuned=b) for r, a, b in zip(tests, before, after)]
    (out / 'comparison.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    (out / 'training_log.json').write_text(json.dumps(trainer.state.log_history, indent=2))
    model.save_pretrained(out / 'adapter')
    tokenizer.save_pretrained(out / 'adapter')
    print(json.dumps(results, indent=2))

if __name__ == '__main__':
    main()
