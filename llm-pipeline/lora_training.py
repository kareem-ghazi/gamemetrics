#!/usr/bin/env python3
"""GameMetrics - Phase 3: Standard FP16/BF16 LoRA Fine-Tuning Pipeline."""

import json
import logging
import os
import re
import shutil
import time

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from datasets import Dataset
from dotenv import load_dotenv
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
load_dotenv(os.path.join(PARENT_DIR, ".env"))
logging.getLogger("transformers").setLevel(logging.ERROR)

# --- Configurable Parameters ---
MODEL_ID = "Qwen/Qwen3.5-0.8B"
DATA_DIR = os.path.join(PARENT_DIR, "cleaned_data")
OUTPUT_DIR = os.path.join(PARENT_DIR, "saved_models", "llm_adapters", "gamemetrics_lora_adapter")
SEED = 42

MAX_TRAIN_SAMPLES = None      # Set an int (e.g. 500) to subsample, or None for all 22,248 games
MAX_EVAL_SAMPLES = 20
EPOCHS = 1
BATCH_SIZE = 4
GRAD_ACCUM = 2
LEARNING_RATE = 2e-4
LORA_R = 32
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
MAX_LENGTH = 512
EVAL_BATCH_SIZE = 16
TOP_P = 0.9
TEMPERATURE = 0.7
TOLERANCE = 0.5

VIBE_KEYS = ("hype_score", "story_score", "nostalgia_score")
RESULTS_PATH = os.path.join(CURRENT_DIR, "baseline_results", "lora_training_results.json")
SYSTEM_PROMPT = (
    "You are an expert video game industry analyst. Evaluate a game's concept and description, "
    "then output three vibe scores on a scale from 1.0 to 10.0:\n"
    "1. hype_score: community excitement, viral potential, or multiplayer buzz.\n"
    "2. story_score: narrative depth, lore, worldbuilding, or emotional engagement.\n"
    "3. nostalgia_score: retro aesthetic, classic genre homage, or legacy appeal.\n\n"
    "Respond ONLY with valid JSON:\n"
    '{\n  "hype_score": float,\n  "story_score": float,\n  "nostalgia_score": float\n}'
)


def format_prompt(tokenizer, game_name, genres, description, target_scores=None):
    user_msg = f"Game: {game_name}\nGenres: {genres}\nDescription:\n{description.strip()[:1200]}"
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    
    if target_scores is None:
        return prompt, None

    completion = json.dumps({k: round(float(target_scores[k]), 1) for k in VIBE_KEYS})
    return prompt, completion


def parse_vibe_json(raw_text):
    clean = re.sub(r"<\|im_end\|>.*", "", raw_text, flags=re.DOTALL)
    clean = re.sub(r"<think>.*?</think>", "", clean, flags=re.DOTALL).strip()
    match = re.search(r"\{[^{}]*\}", clean)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        if not all(k in data for k in VIBE_KEYS):
            return None
        return {k: round(max(1.0, min(10.0, float(data[k]))), 2) for k in VIBE_KEYS}
    except Exception:
        return None


def load_split(data_dir, split, max_samples=None):
    df_g = pd.read_csv(os.path.join(data_dir, split, "games.csv"))
    df_d = pd.read_csv(os.path.join(data_dir, split, "games_descriptions.csv"))
    merged = pd.merge(df_g, df_d, on="appid")
    merged["clean_description"] = merged["clean_description"].fillna("").astype(str).str.strip()
    merged = merged[merged["clean_description"].str.len() >= 20].copy()
    for col in VIBE_KEYS:
        merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(5.0)
    if max_samples and max_samples < len(merged):
        merged = merged.sample(n=max_samples, random_state=SEED).reset_index(drop=True)
    return merged


def prepare_dataset(df, tokenizer):
    raw_ds = Dataset.from_dict({
        "name": df["name"].fillna("Unknown Game").tolist(),
        "genres": df["genres"].fillna("Indie").tolist(),
        "clean_description": df["clean_description"].tolist(),
        **{k: df[k].tolist() for k in VIBE_KEYS},
    })

    def _encode(batch):
        prompts, completions = [], []
        for n, g, d, h, s, no in zip(
            batch["name"], batch["genres"], batch["clean_description"],
            batch["hype_score"], batch["story_score"], batch["nostalgia_score"],
        ):
            p, c = format_prompt(
                tokenizer, str(n), str(g), str(d),
                {"hype_score": h, "story_score": s, "nostalgia_score": no},
            )
            prompts.append(p)
            completions.append(c)
        return {"prompt": prompts, "completion": completions}

    return raw_ds.map(_encode, batched=True, remove_columns=raw_ds.column_names)


def evaluate(model, tokenizer, df_eval, device, label):
    tokenizer.padding_side = "left"
    model.eval()
    set_seed(SEED)

    valid_count, errors, latencies, predictions = 0, [], [], []
    use_sampling = TEMPERATURE > 0.0

    for start in tqdm(range(0, len(df_eval), EVAL_BATCH_SIZE), desc=label, unit="batch"):
        batch = df_eval.iloc[start:start + EVAL_BATCH_SIZE]
        prompts = [
            format_prompt(
                tokenizer,
                str(r.get("name", "Unknown")),
                str(r.get("genres", "Indie")),
                str(r.get("clean_description", "")),
            )[0]
            for _, r in batch.iterrows()
        ]
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
        ).to(device)

        gen_kwargs = {"max_new_tokens": MAX_LENGTH, "pad_token_id": tokenizer.pad_token_id}
        if use_sampling:
            gen_kwargs.update({"do_sample": True, "top_p": TOP_P, "temperature": TEMPERATURE})

        t0 = time.time()
        with torch.no_grad():
            outputs = model.generate(**inputs, **gen_kwargs)
        per_sample_lat = (time.time() - t0) / len(batch)

        for idx, (out_ids, in_ids) in enumerate(zip(outputs, inputs.input_ids)):
            text = tokenizer.decode(out_ids[len(in_ids):], skip_special_tokens=True).strip()
            row = batch.iloc[idx]
            gt = {k: float(row[k]) for k in VIBE_KEYS}
            parsed = parse_vibe_json(text)
            if parsed:
                valid_count += 1
                errors.extend(abs(parsed[k] - gt[k]) for k in VIBE_KEYS)
            latencies.append(per_sample_lat)
            predictions.append({"appid": int(row["appid"]), "name": str(row["name"]), "ground_truth": gt, "predicted": parsed})

    tokenizer.padding_side = "right"
    mae = float(np.mean(errors)) if errors else 0.0
    acc_pct = float(np.mean([e <= TOLERANCE for e in errors]) * 100.0) if errors else 0.0
    validity_pct = (valid_count / len(df_eval)) * 100.0 if len(df_eval) else 0.0
    avg_lat = float(np.mean(latencies)) if latencies else 0.0
    print(f"{label} -> Valid: {validity_pct:.1f}% | MAE: {mae:.2f} | Acc(+/-{TOLERANCE}): {acc_pct:.1f}% | Latency: {avg_lat:.3f}s")
    return {
        "validity_rate_pct": round(validity_pct, 2),
        "mae": round(mae, 2),
        "accuracy_within_tolerance_pct": round(acc_pct, 2),
        "avg_latency_sec": round(avg_lat, 3),
        "predictions": predictions[:5],
    }


def _setup_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    rank = int(os.environ.get("RANK", 0))
    is_dist = world_size > 1 and local_rank >= 0
    if is_dist:
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
        dist.init_process_group(backend="nccl", device_id=torch.device(device))
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return is_dist, rank, world_size, device


def train():
    is_dist, rank, world_size, device = _setup_distributed()
    is_main = rank == 0

    try:
        set_seed(SEED)
        if is_main:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
        if is_dist:
            dist.barrier()

        use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
        use_fp16 = torch.cuda.is_available() and not use_bf16
        dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

        df_train = load_split(DATA_DIR, "train", MAX_TRAIN_SAMPLES)
        df_eval = load_split(DATA_DIR, "test", MAX_EVAL_SAMPLES)

        if is_dist and not is_main:
            dist.barrier()
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
        if is_dist and is_main:
            dist.barrier()

        before_metrics = evaluate(base_model, tokenizer, df_eval, device, "Before Fine-Tuning") if is_main else None
        if is_dist:
            dist.barrier()

        peft_model = get_peft_model(
            base_model,
            LoraConfig(
                r=LORA_R,
                lora_alpha=LORA_ALPHA,
                lora_dropout=LORA_DROPOUT,
                target_modules="all-linear",
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
        if use_fp16:
            for p in peft_model.parameters():
                if p.requires_grad and p.dtype != torch.float32:
                    p.data = p.data.float()
        if is_main:
            peft_model.print_trainable_parameters()

        train_ds = prepare_dataset(df_train, tokenizer)
        steps_per_epoch = max(1, int(np.ceil(len(train_ds) / (BATCH_SIZE * GRAD_ACCUM * world_size))))
        total_steps = steps_per_epoch * EPOCHS
        warmup_steps = max(2, int(0.05 * total_steps))

        ckpt_dir = os.path.join(OUTPUT_DIR, "_checkpoints")
        sft_kwargs = {
            "output_dir": ckpt_dir,
            "num_train_epochs": EPOCHS,
            "per_device_train_batch_size": BATCH_SIZE,
            "gradient_accumulation_steps": GRAD_ACCUM,
            "learning_rate": LEARNING_RATE,
            "warmup_steps": warmup_steps,
            "lr_scheduler_type": "cosine",
            "max_grad_norm": 1.0,
            "logging_steps": max(1, min(20, total_steps // 10 or 1)),
            "save_strategy": "no",
            "max_length": MAX_LENGTH,
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
        }
        if SEED != 42:
            sft_kwargs["seed"] = SEED
        if use_fp16:
            sft_kwargs["fp16"] = True
        elif use_bf16:
            sft_kwargs["bf16"] = True
        if is_dist:
            sft_kwargs["ddp_find_unused_parameters"] = False

        trainer = SFTTrainer(model=peft_model, train_dataset=train_ds, args=SFTConfig(**sft_kwargs), processing_class=tokenizer)

        t0 = time.time()
        train_result = trainer.train()
        duration = time.time() - t0
        trainer.accelerator.wait_for_everyone()

        if is_main:
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            unwrapped = trainer.accelerator.unwrap_model(trainer.model)
            unwrapped.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)

            after_metrics = evaluate(unwrapped, tokenizer, df_eval, device, "After Fine-Tuning")
            os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
            summary = {
                "model_id": MODEL_ID,
                "precision": "bf16" if use_bf16 else "fp16",
                "world_size": world_size,
                "training_epochs": EPOCHS,
                "training_samples": len(df_train),
                "final_train_loss": round(float(train_result.training_loss), 4),
                "training_duration_sec": round(duration, 2),
                "before_finetuning": before_metrics,
                "after_finetuning": after_metrics,
                "improvement": {
                    "mae_reduction": round(before_metrics["mae"] - after_metrics["mae"], 2),
                    "accuracy_gain_pct": round(after_metrics["accuracy_within_tolerance_pct"] - before_metrics["accuracy_within_tolerance_pct"], 2),
                },
            }
            with open(RESULTS_PATH, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(f"Saved adapter to '{OUTPUT_DIR}' and metrics to '{RESULTS_PATH}'.")

        trainer.accelerator.wait_for_everyone()
    finally:
        if is_dist and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    train()