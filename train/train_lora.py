"""BF16 LoRA fine-tuning of Qwen3-0.6B (non-thinking mode) on RTX 5060 8GB.

Trains strictly on assistant JSON completion tokens (prompt tokens masked with -100),
evaluates validation loss every epoch, saves the best LoRA adapter, and merges it into
a clean standalone HF directory ready for GGUF Q4_K_M export.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model


class PrintLogCallback(TrainerCallback):
    def __init__(self):
        self.t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            print(f"[{time.time() - self.t0:.1f}s | vram={vram_mb:.0f}MB | step {state.global_step}/{state.max_steps}] {logs}", flush=True)


class MaskedAnswerTrainer(Trainer):
    """Compute lm_head + fp32 CE loss strictly on non-(-100) answer tokens to avoid huge logits VRAM paging."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        causal_lm = model.base_model.model if hasattr(model, "base_model") else model
        out = causal_lm.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            use_cache=False,
        )
        shift_hidden = out.last_hidden_state[:, :-1, :]
        shift_labels = labels[:, 1:]
        mask = shift_labels.ne(-100)
        valid_hidden = shift_hidden[mask]
        valid_labels = shift_labels[mask]
        logits = causal_lm.lm_head(valid_hidden)
        if num_items_in_batch is not None:
            loss = torch.nn.functional.cross_entropy(logits.float(), valid_labels, reduction="sum") / num_items_in_batch
        else:
            loss = torch.nn.functional.cross_entropy(logits.float(), valid_labels)
        if return_outputs:
            return loss, {"loss": loss}
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            loss = self.compute_loss(model, inputs, return_outputs=False)
        return (loss.detach(), None, None)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train"))
from schema import SYSTEM_PROMPT, dumps_compact, full_to_compact


class RepairOrderSFTDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_len: int = 1536):
        self.samples: list[dict[str, list[int]]] = []
        eos_id = tokenizer.eos_token_id
        for row in rows:
            if "messages" in row:
                msgs = row["messages"]
            else:
                comp = row.get("compact") or full_to_compact(row["label"])
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": row["layout_text"]},
                    {"role": "assistant", "content": dumps_compact(comp)},
                ]

            prompt_msgs = msgs[:-1]
            answer_text = msgs[-1]["content"]

            # Use Qwen3 non-thinking chat template so inference needs zero <think> tokens
            prompt_str = tokenizer.apply_chat_template(
                prompt_msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            answer_ids = tokenizer.encode(answer_text, add_special_tokens=False) + [eos_id]

            input_ids = prompt_ids + answer_ids
            labels = [-100] * len(prompt_ids) + answer_ids
            if len(input_ids) > max_len:
                # Truncate from end of OCR prompt rather than cutting the JSON target
                keep_prompt = max(64, max_len - len(answer_ids))
                input_ids = prompt_ids[:keep_prompt] + answer_ids
                labels = [-100] * keep_prompt + answer_ids
                input_ids = input_ids[:max_len]
                labels = labels[:max_len]

            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_l = max(len(x["input_ids"]) for x in batch)
        # Pad to multiple of 8 for Tensor Core efficiency
        max_l = ((max_l + 7) // 8) * 8
        input_ids, attn, labels = [], [], []
        for x in batch:
            pad = max_l - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [self.pad_id] * pad)
            attn.append(x["attention_mask"] + [0] * pad)
            labels.append(x["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def load_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=os.path.join(ROOT, "models", "base", "Qwen3-0.6B"))
    parser.add_argument("--train-file", default=os.path.join(ROOT, "data", "splits", "train_sft.jsonl"))
    parser.add_argument("--val-file", default=os.path.join(ROOT, "data", "splits", "val.jsonl"))
    parser.add_argument("--output-dir", default=os.path.join(ROOT, "models", "lora_qwen3_0.6b"))
    parser.add_argument("--merged-dir", default=os.path.join(ROOT, "models", "merged_qwen3_0.6b"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=2560)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU is required for training"
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = RepairOrderSFTDataset(load_jsonl(args.train_file), tokenizer, max_len=args.max_len)
    val_ds = RepairOrderSFTDataset(load_jsonl(args.val_file), tokenizer, max_len=args.max_len)
    print(f"Dataset sizes: train={len(train_ds)}, val={len(val_ds)}")

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map="auto",
        use_kernels=False,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    is_smoke = args.max_steps > 0
    train_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=15,
        weight_decay=0.01,
        optim="adamw_torch_fused",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1 if is_smoke else 10,
        eval_strategy="no" if is_smoke else "epoch",
        save_strategy="no" if is_smoke else "epoch",
        load_best_model_at_end=not is_smoke,
        metric_for_best_model="eval_loss",
        save_total_limit=2,
        prediction_loss_only=True,
        disable_tqdm=True,
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = MaskedAnswerTrainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=PadCollator(tokenizer.pad_token_id),
        callbacks=[PrintLogCallback()],
    )
    trainer.train()

    best_lora = Path(args.output_dir) / "best_adapter"
    model.save_pretrained(str(best_lora))
    tokenizer.save_pretrained(str(best_lora))

    print(f"Merging LoRA into {args.merged_dir} ...")
    merged = model.merge_and_unload()
    Path(args.merged_dir).mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.merged_dir)
    print("Done!")


if __name__ == "__main__":
    main()
