"""Train the QLoRA adapter (same validated recipe as the ticket-triage
project), merge it into the base weights, and publish the merged model to
HF Hub for the FastAPI backend to load directly.

Loads training data from the private HF dataset uploaded by
data/upload_dataset.py - not local files - so this script exercises the
actual data layer this project is demonstrating, not a shortcut around it.

Usage (on a GPU box):
    python backend/train_and_publish.py --hf-username <your-username>
"""

import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DataCollatorForCompletionOnlyLM, SFTConfig, SFTTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--hf-username", required=True)
    parser.add_argument("--dataset-repo", default=None,
                         help="Defaults to <hf-username>/it-ticket-triage")
    parser.add_argument("--output-model-name", default="ticket-triage-qwen2.5-1.5b-merged")
    parser.add_argument("--adapter-dir", default="checkpoints/adapter")
    parser.add_argument("--merged-dir", default="checkpoints/merged")
    args = parser.parse_args()

    dataset_repo = args.dataset_repo or f"{args.hf_username}/it-ticket-triage"

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, quantization_config=bnb_config, device_map="auto")
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print(f"Loading training data from HF dataset: {dataset_repo}")
    train_ds = load_dataset(dataset_repo, split="train")
    val_ds = load_dataset(dataset_repo, split="val")

    def format_example(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}

    train_ds = train_ds.map(format_example, remove_columns=train_ds.column_names)
    val_ds = val_ds.map(format_example, remove_columns=val_ds.column_names)

    collator = DataCollatorForCompletionOnlyLM("<|im_start|>assistant\n", tokenizer=tokenizer)

    sft_config = SFTConfig(
        output_dir=args.adapter_dir,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=3,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_seq_length=512,
        dataset_text_field="text",
        bf16=True,
        optim="paged_adamw_8bit",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=25,
        save_strategy="steps",
        save_steps=25,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to=["tensorboard"],
        seed=42,
    )

    trainer = SFTTrainer(
        model=model, args=sft_config, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=collator, tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model(args.adapter_dir)
    tokenizer.save_pretrained(args.adapter_dir)
    print(f"Best eval_loss: {trainer.state.best_metric}")

    # Merge: reload the base model in bf16 (not 4-bit - PEFT's 4-bit merge
    # is precision-lossy/fragile, the same reasoning as the ticket-triage
    # project's merged-latency benchmark), attach the trained adapter, fold
    # it into the base weights, and push the result as a plain model - no
    # PEFT wrapper needed at inference time, and no unmerged-adapter
    # matmul overhead on every forward pass.
    print("Merging adapter into base weights (bf16)...")
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="auto")
    merged = PeftModel.from_pretrained(base, args.adapter_dir)
    merged = merged.merge_and_unload()
    merged.save_pretrained(args.merged_dir)
    tokenizer.save_pretrained(args.merged_dir)

    repo_id = f"{args.hf_username}/{args.output_model_name}"
    print(f"Publishing merged model to {repo_id}...")
    merged.push_to_hub(repo_id)
    tokenizer.push_to_hub(repo_id)
    print(f"Done: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
