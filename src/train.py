"""Parameterized QLoRA training script for Qwen2.5-3B-Instruct on Spider."""

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict

from src.schema_utils import append_sample_values, build_messages, get_db_path

SKIP_BACKUP_FILES = {
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "scaler.pt",
    "training_args.bin",
}


def copy_adapter_only(src_dir: Path, dst_dir: Path) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.is_file() and item.name not in SKIP_BACKUP_FILES:
            shutil.copy2(item, dst_dir / item.name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-3B-Instruct with QLoRA.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model-name", default="unsloth/Qwen2.5-3B-Instruct-bnb-4bit")
    parser.add_argument("--train-path", required=True)
    parser.add_argument("--val-path", required=True)
    parser.add_argument("--db-dir", default="spider_data/database")
    parser.add_argument("--output-dir", default="outputs_run")
    parser.add_argument("--backup-dir", default=None, help="Optional Drive dir for adapter backups.")
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-values", action="store_true", help="Include sample values in prompts.")
    parser.add_argument("--max-sample-vals", type=int, default=5)
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument("--experiment-name", default="spider-text-to-sql-qwen2.5-3b")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from datasets import load_dataset
    from transformers import DataCollatorForSeq2Seq, TrainerCallback
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only

    backup_dir = Path(args.backup_dir) / args.run_name if args.backup_dir else None
    if backup_dir:
        backup_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        dtype=torch.float16,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_ds = load_dataset(
        "json",
        data_files={"train": args.train_path, "validation": args.val_path},
    )
    db_dir = Path(args.db_dir)
    schema_cache: Dict[str, str] = {}

    def format_chat_batch(examples):
        texts = []
        for db_id, schema, question, sql in zip(
            examples["db_id"], examples["schema"], examples["question"], examples["gold_sql"]
        ):
            if args.use_values:
                if db_id not in schema_cache:
                    schema_cache[db_id] = append_sample_values(
                        schema, get_db_path(db_dir, db_id), max_vals=args.max_sample_vals
                    )
                schema = schema_cache[db_id]
            messages = build_messages(schema, question, gold_sql=sql)
            texts.append(
                tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
            )
        return {"text": texts}

    def keep_within_max_len(batch):
        token_ids = tokenizer(list(batch["text"]), add_special_tokens=False)["input_ids"]
        return [len(ids) <= args.max_seq_length for ids in token_ids]

    train_clean = raw_ds["train"].map(format_chat_batch, batched=True).filter(keep_within_max_len, batched=True)
    val_clean = raw_ds["validation"].map(format_chat_batch, batched=True).filter(keep_within_max_len, batched=True)
    dropped_train = len(raw_ds["train"]) - len(train_clean)
    print(
        f"Filtered (<= {args.max_seq_length} tokens) -> "
        f"train: {len(train_clean)} (dropped {dropped_train}) | val: {len(val_clean)}"
    )

    class AdapterBackupCallback(TrainerCallback):
        def on_save(self, cb_args, state, control, **kwargs):
            if backup_dir is None:
                return
            ckpt_dir = Path(cb_args.output_dir) / f"checkpoint-{state.global_step}"
            if ckpt_dir.is_dir():
                dst = backup_dir / f"step_{state.global_step}"
                copy_adapter_only(ckpt_dir, dst)
                print(f"[Backup] Saved adapter checkpoint to {dst}")

    if os.path.exists(args.output_dir):
        shutil.rmtree(args.output_dir)

    training_args = SFTConfig(
        output_dir=args.output_dir,
        dataset_text_field="text",
        max_length=args.max_seq_length,
        packing=False,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        optim="adamw_8bit",
        weight_decay=0.01,
        fp16=True,
        bf16=False,
        train_sampling_strategy="group_by_length",
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=5,
        load_best_model_at_end=False,
        seed=args.seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_clean,
        eval_dataset=val_clean,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
        args=training_args,
        callbacks=[AdapterBackupCallback()],
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    sample_labels = trainer.train_dataset[0]["labels"]
    unmasked = [tok for tok in sample_labels if tok != -100]
    assert len(unmasked) > 0, "All labels are -100; check chat template markers."

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    train_output = trainer.train()
    train_minutes = (time.perf_counter() - t0) / 60.0
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    final_eval = trainer.evaluate()
    final_step = int(trainer.state.global_step)
    eval_by_step = {
        int(e["step"]): float(e["eval_loss"])
        for e in trainer.state.log_history
        if "step" in e and "eval_loss" in e
    }
    eval_by_step[final_step] = float(final_eval["eval_loss"])
    best_loss_step = min(eval_by_step, key=lambda s: eval_by_step[s])

    final_adapter_dir = (
        (backup_dir / "final_adapter") if backup_dir else (Path(args.output_dir) / "final_adapter")
    )
    if final_adapter_dir.exists():
        shutil.rmtree(final_adapter_dir)
    final_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    summary = {
        "run_name": args.run_name,
        "final_step": final_step,
        "final_train_loss": round(float(train_output.training_loss), 4),
        "eval_loss_by_step": {str(k): round(v, 4) for k, v in sorted(eval_by_step.items())},
        "best_loss_step": best_loss_step,
        "best_eval_loss": round(eval_by_step[best_loss_step], 4),
        "train_minutes": round(train_minutes, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "use_sample_values": args.use_values,
        "final_adapter_path": str(final_adapter_dir),
    }
    summary_path = final_adapter_dir.parent / "train_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if args.mlflow_uri:
        import mlflow

        if mlflow.active_run():
            mlflow.end_run()
        mlflow.set_tracking_uri(args.mlflow_uri)
        mlflow.set_experiment(args.experiment_name)
        with mlflow.start_run(run_name=args.run_name):
            mlflow.log_params({
                "stage": "finetune",
                "base_model": args.model_name,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "epochs": args.epochs,
                "learning_rate": args.lr,
                "train_examples": len(train_clean),
                "dropped_over_max_len": dropped_train,
                "use_sample_values": args.use_values,
                "train_sampling_strategy": "group_by_length",
                "seed": args.seed,
            })
            for step, val in sorted(eval_by_step.items()):
                mlflow.log_metric("eval_loss", val, step=step)
            mlflow.log_metrics({
                "final_train_loss": summary["final_train_loss"],
                "best_eval_loss": summary["best_eval_loss"],
                "train_minutes": summary["train_minutes"],
                "peak_vram_gb": summary["peak_vram_gb"],
            })
            mlflow.log_artifact(str(summary_path), artifact_path="training")

    print("\n=== TRAINING SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
