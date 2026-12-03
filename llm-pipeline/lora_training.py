#!/usr/bin/env python3
"""
Steam Hit Predictor - Phase 3: Standard LoRA Fine-Tuning Pipeline (No Quantization)
Fine-tunes Qwen/Qwen3.5-0.8B in native FP16/BF16 mixed precision using PEFT LoRA
to predict game vibe scores (hype_score, story_score, nostalgia_score) from descriptions.

Supports single-GPU local execution (e.g. RTX 4060 BF16) and multi-GPU DDP execution
via torchrun (e.g. Kaggle 2x Tesla T4 FP16).
"""

import os
import sys
import re
import json
import time
import shutil
import inspect
import argparse
import logging
from datetime import timedelta
from typing import Dict, Any, List, Optional, Tuple

import pandas as pd
import numpy as np
import torch
import torch.distributed as dist
from dotenv import load_dotenv

from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
from datasets import Dataset
from tqdm import tqdm

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
for p in [CURRENT_DIR, PARENT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

for p in [os.path.join(PARENT_DIR, ".env"), os.path.join(CURRENT_DIR, ".env"), ".env"]:
    if os.path.exists(p):
        load_dotenv(p)

logging.getLogger("transformers").setLevel(logging.ERROR)


def is_running_on_kaggle() -> bool:
    """Returns True when executed inside a Kaggle notebook or kernel container."""
    return (
        os.path.exists("/kaggle/working")
        or "KAGGLE_KERNEL_RUN_TYPE" in os.environ
        or "KAGGLE_URL_BASE" in os.environ
    )


def get_dist_info() -> Tuple[bool, int, int, int]:
    """Returns (is_distributed, rank, local_rank, world_size) from environment."""
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    rank = int(os.environ.get("RANK", 0))
    is_distributed = world_size > 1 and local_rank >= 0
    return is_distributed, rank, local_rank, world_size


def resolve_data_dir(data_dir: str = "cleaned_data") -> str:
    """
    Resolves dataset directory across local workspaces and Kaggle /kaggle/input mounts.
    """
    data_dir_str = str(data_dir).strip()

    if "/" in data_dir_str and not os.path.exists(data_dir_str) and not data_dir_str.startswith(("/", "\\", ".")):
        parts = data_dir_str.split("/")
        if len(parts) == 2 and not any(p in parts[0] for p in [":", "\\"]):
            candidate = f"/kaggle/input/{parts[1]}"
            if os.path.exists(candidate):
                data_dir_str = candidate

    if os.path.exists(data_dir_str):
        if os.path.exists(os.path.join(data_dir_str, "train", "games.csv")):
            return data_dir_str if data_dir_str.startswith("/kaggle") else os.path.abspath(data_dir_str)
        for root, dirs, files in os.walk(data_dir_str):
            if "games.csv" in files and os.path.basename(root) in ["train", "valid", "test"]:
                split_dir = os.path.dirname(root)
                return split_dir if split_dir.startswith("/kaggle") else os.path.abspath(split_dir)
            if os.path.basename(root) == "cleaned_data" and any(d in dirs for d in ["train", "test"]):
                return root if root.startswith("/kaggle") else os.path.abspath(root)

    if is_running_on_kaggle() and os.path.exists("/kaggle/input"):
        for root, dirs, files in os.walk("/kaggle/input"):
            if "games.csv" in files and os.path.basename(root) in ["train", "valid", "test"]:
                return os.path.dirname(root)
            if os.path.basename(root) == "cleaned_data" and any(d in dirs for d in ["train", "test"]):
                return root

    candidates = [
        data_dir_str,
        os.path.join(PARENT_DIR, data_dir_str),
        os.path.join(CURRENT_DIR, "..", data_dir_str),
        os.path.join(CURRENT_DIR, data_dir_str),
        "cleaned_data",
        os.path.join(PARENT_DIR, "cleaned_data"),
    ]
    for c in candidates:
        if os.path.exists(c):
            if os.path.exists(os.path.join(c, "train", "games.csv")):
                return os.path.abspath(c)
            for root, dirs, files in os.walk(c):
                if "games.csv" in files and os.path.basename(root) in ["train", "valid", "test"]:
                    return os.path.abspath(os.path.dirname(root))

    return data_dir_str if data_dir_str.startswith("/kaggle") else os.path.abspath(data_dir_str)


def resolve_output_dir(output_dir: str = "saved_models/llm_adapters/gamemetrics_lora_adapter") -> str:
    """Resolves output adapter directory (routes to /kaggle/working on Kaggle)."""
    if is_running_on_kaggle():
        if not output_dir.startswith("/kaggle/working"):
            basename = os.path.basename(output_dir.rstrip("/\\"))
            return os.path.join("/kaggle/working", basename)
        return output_dir
    if os.path.isabs(output_dir):
        return output_dir
    return os.path.abspath(os.path.join(PARENT_DIR, output_dir))


def load_cleaned_data_split(
    data_dir: str = "cleaned_data",
    split: str = "train",
    max_samples: Optional[int] = None,
    seed: int = 42,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Loads games and descriptions from cleaned_data/<split>/ (games.csv + games_descriptions.csv).
    """
    resolved_dir = resolve_data_dir(data_dir)
    games_path = os.path.join(resolved_dir, split, "games.csv")
    desc_path = os.path.join(resolved_dir, split, "games_descriptions.csv")

    if not os.path.exists(games_path) or not os.path.exists(desc_path):
        raise FileNotFoundError(
            f"Split '{split}' files not found in '{resolved_dir}'. "
            f"Expected '{games_path}' and '{desc_path}'."
        )

    df_g = pd.read_csv(games_path)
    df_d = pd.read_csv(desc_path)
    merged = pd.merge(df_g, df_d, on="appid", how="inner")

    if "clean_description" not in merged.columns or merged["clean_description"].isna().all():
        merged["clean_description"] = merged.get("short_description", "")
    merged["clean_description"] = merged["clean_description"].fillna("").astype(str).str.strip()
    merged = merged[merged["clean_description"].str.len() >= 20].copy()

    for col in ["hype_score", "story_score", "nostalgia_score"]:
        merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(5.0)

    if max_samples and max_samples < len(merged):
        merged = merged.sample(n=max_samples, random_state=seed).reset_index(drop=True)

    if verbose:
        print(f"Loaded '{split}' split from '{resolved_dir}': {len(merged):,} games.")
    return merged


def build_system_instruction() -> str:
    return (
        "You are an expert video game industry analyst. Your task is to evaluate a game's concept "
        "and description, then output three vibe scores on a scale from 1.0 to 10.0:\n"
        "1. hype_score: anticipated community excitement, viral potential, or multiplayer buzz.\n"
        "2. story_score: narrative depth, lore, worldbuilding, or emotional engagement.\n"
        "3. nostalgia_score: retro aesthetic, classic genre homage, or legacy franchise appeal.\n\n"
        "You MUST respond ONLY with a valid JSON object matching this exact schema:\n"
        '{\n  "hype_score": float,\n  "story_score": float,\n  "nostalgia_score": float\n}\n'
        "Do NOT include markdown formatting, code fences, or any explanation outside the JSON."
    )


def format_vibe_prompt_parts(
    tokenizer: AutoTokenizer,
    game_name: str,
    genres: str,
    description: str,
    target_scores: Optional[Dict[str, float]] = None,
    max_desc_chars: int = 1200
) -> Tuple[str, Optional[str]]:
    """
    Formats prompt and completion strings using Qwen3.5 non-thinking chat template.
    Capping description length before template assembly guarantees the JSON target never truncates.
    """
    system_inst = build_system_instruction()
    clipped_desc = description.strip()[:max_desc_chars]
    user_content = (
        f"Game: {game_name}\n"
        f"Genres: {genres}\n"
        f"Description:\n{clipped_desc}"
    )

    messages = [
        {"role": "system", "content": system_inst},
        {"role": "user", "content": user_content},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt = (
                f"<|im_start|>system\n{system_inst}<|im_end|>\n"
                f"<|im_start|>user\n{user_content}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
    else:
        prompt = (
            f"<|im_start|>system\n{system_inst}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    completion = None
    if target_scores is not None:
        completion = json.dumps({
            "hype_score": round(float(target_scores["hype_score"]), 1),
            "story_score": round(float(target_scores["story_score"]), 1),
            "nostalgia_score": round(float(target_scores["nostalgia_score"]), 1),
        })

    return prompt, completion


def parse_vibe_scores_from_text(raw_text: str) -> Optional[Dict[str, float]]:
    """Extracts and validates JSON vibe scores from model generation."""
    clean = re.sub(r"<\|im_end\|>.*", "", raw_text, flags=re.DOTALL)
    clean = re.sub(r"<think>.*?</think>", "", clean, flags=re.DOTALL).strip()
    match = re.search(r"\{[^{}]*\}", clean)
    if not match:
        return None

    try:
        data = json.loads(match.group(0))
        required_keys = ["hype_score", "story_score", "nostalgia_score"]
        if not all(k in data for k in required_keys):
            return None

        result = {}
        for k in required_keys:
            val = float(data[k])
            val = max(1.0, min(10.0, val))
            result[k] = round(val, 2)
        return result
    except Exception:
        return None


def prepare_hf_training_dataset(
    df: pd.DataFrame,
    tokenizer: AutoTokenizer,
    verbose: bool = True
) -> Dataset:
    """Builds prompt-completion Dataset so SFTTrainer masks loss strictly to JSON outputs."""
    if verbose:
        print(f"Preparing HF prompt-completion dataset ({len(df):,} samples)...")

    records = {
        "name": df["name"].fillna("Unknown Game").tolist(),
        "genres": df["genres"].fillna("Indie").tolist(),
        "clean_description": df["clean_description"].fillna("").tolist(),
        "hype_score": df["hype_score"].tolist(),
        "story_score": df["story_score"].tolist(),
        "nostalgia_score": df["nostalgia_score"].tolist(),
    }
    raw_dataset = Dataset.from_dict(records)

    def _batch_format(batch):
        prompts, completions = [], []
        for name, genres, desc, hype, story, nost in zip(
            batch["name"], batch["genres"], batch["clean_description"],
            batch["hype_score"], batch["story_score"], batch["nostalgia_score"]
        ):
            p, c = format_vibe_prompt_parts(
                tokenizer=tokenizer,
                game_name=str(name),
                genres=str(genres),
                description=str(desc),
                target_scores={
                    "hype_score": float(hype),
                    "story_score": float(story),
                    "nostalgia_score": float(nost),
                },
            )
            prompts.append(p)
            completions.append(c)
        return {"prompt": prompts, "completion": completions}

    is_distributed, _, _, _ = get_dist_info()
    num_procs = 1 if (is_distributed or os.name == "nt" or len(df) < 2000) else min(4, os.cpu_count() or 1)
    mapped_dataset = raw_dataset.map(
        _batch_format,
        batched=True,
        batch_size=500,
        num_proc=num_procs,
        remove_columns=raw_dataset.column_names,
        desc="Formatting Prompt-Completion Pairs" if verbose else None,
    )

    if verbose:
        print(f"HF Dataset ready: {len(mapped_dataset):,} samples.")
    return mapped_dataset


def evaluate_model_on_dataset(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    df_eval: pd.DataFrame,
    device: str = "cuda",
    top_p: float = 0.9,
    temperature: float = 0.7,
    eval_batch_size: int = 8,
    label: str = "Evaluation"
) -> Dict[str, Any]:
    """Batched evaluation on holdout dataset measuring JSON validity, MAE, accuracy, and latency."""
    print(f"\n--- Running Batched Evaluation: {label} (N={len(df_eval)}, batch_size={eval_batch_size}) ---")

    orig_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    valid_count = 0
    errors = []
    latencies = []
    evaluated_games = []
    total_samples = len(df_eval)

    was_training = model.training
    model.eval()
    set_seed(42)
    num_batches = int(np.ceil(total_samples / eval_batch_size))

    for b in tqdm(range(num_batches), desc=f"Evaluating ({label})", unit="batch"):
        start_idx = b * eval_batch_size
        end_idx = min(start_idx + eval_batch_size, total_samples)
        batch = df_eval.iloc[start_idx:end_idx]

        prompts = [
            format_vibe_prompt_parts(
                tokenizer=tokenizer,
                game_name=str(row.get("name", "Unknown Game")),
                genres=str(row.get("genres", "Indie")),
                description=str(row.get("clean_description", "")),
                target_scores=None,
            )[0]
            for _, row in batch.iterrows()
        ]

        batch_inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)

        batch_t0 = time.time()
        with torch.no_grad():
            use_sampling = temperature is not None and temperature > 0.0
            gen_kwargs = {
                "max_new_tokens": 64,
                "do_sample": use_sampling,
                "pad_token_id": tokenizer.pad_token_id,
            }
            if use_sampling:
                gen_kwargs["top_p"] = top_p
                gen_kwargs["temperature"] = temperature
            outputs = model.generate(**batch_inputs, **gen_kwargs)
        batch_duration = time.time() - batch_t0
        per_sample_latency = batch_duration / len(batch)

        for idx, (out_ids, in_ids) in enumerate(zip(outputs, batch_inputs.input_ids)):
            gen_tokens = out_ids[len(in_ids):]
            gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
            row = batch.iloc[idx]
            ground_truth = {
                "hype_score": float(row["hype_score"]),
                "story_score": float(row["story_score"]),
                "nostalgia_score": float(row["nostalgia_score"]),
            }
            parsed = parse_vibe_scores_from_text(gen_text)
            is_valid = parsed is not None

            if is_valid:
                valid_count += 1
                for k in ["hype_score", "story_score", "nostalgia_score"]:
                    errors.append(abs(parsed[k] - ground_truth[k]))

            latencies.append(per_sample_latency)
            evaluated_games.append({
                "appid": int(row.get("appid", 0)),
                "name": str(row.get("name", "Unknown")),
                "is_valid": is_valid,
                "ground_truth": ground_truth,
                "predicted": parsed,
            })

    tokenizer.padding_side = orig_pad_side
    if was_training:
        model.train()

    mae = float(np.mean(errors)) if errors else 0.0
    acc_pct = float(np.mean([e <= 2.0 for e in errors]) * 100.0) if errors else 0.0
    validity_rate = (valid_count / total_samples) * 100.0 if total_samples else 0.0
    avg_latency = float(np.mean(latencies)) if latencies else 0.0

    print(f"Results for {label}:")
    print(f"  * JSON Validity Rate: {validity_rate:.1f}% ({valid_count}/{total_samples})")
    print(f"  * Mean Absolute Error (MAE): {mae:.2f}")
    print(f"  * Accuracy (+/- 2.0 tolerance): {acc_pct:.1f}%")
    print(f"  * Avg Latency: {avg_latency:.3f}s / game")

    return {
        "label": label,
        "total_samples": total_samples,
        "valid_count": valid_count,
        "validity_rate_pct": round(validity_rate, 2),
        "mae": round(mae, 2),
        "accuracy_within_tolerance_pct": round(acc_pct, 2),
        "avg_latency_sec": round(avg_latency, 3),
        "predictions": evaluated_games[:5],
    }


def disable_incompatible_peft_torchao(verbose: bool = True) -> None:
    """Prevents peft from raising ImportError on unsupported preinstalled torchao (<0.16.0) during unquantized LoRA."""
    import importlib

    try:
        import peft.import_utils as peft_import_utils
        peft_import_utils.is_torchao_available()
    except ImportError as exc:
        if verbose:
            print(f"Notice: Ignoring incompatible preinstalled torchao for standard FP16/BF16 LoRA ({exc}).")
        _disabled = lambda: False  # noqa: E731
        for mod_name in (
            "peft.import_utils",
            "peft.tuners.lora.torchao",
            "peft.utils.quantization_utils",
        ):
            try:
                mod = importlib.import_module(mod_name)
                if hasattr(mod, "is_torchao_available"):
                    setattr(mod, "is_torchao_available", _disabled)
            except ImportError:
                continue


def detect_precision_config() -> Tuple[bool, bool, torch.dtype, str]:
    """Selects native BF16 on Ampere/Ada+ or FP16 on Turing (e.g. Kaggle Tesla T4)."""
    if not torch.cuda.is_available():
        return False, False, torch.float32, "fp32 (CPU)"

    cc_major = torch.cuda.get_device_capability(0)[0]
    if cc_major >= 8 and torch.cuda.is_bf16_supported():
        return True, False, torch.bfloat16, "bf16=True (Hardware bfloat16)"
    return False, True, torch.float16, "fp16=True (Mixed-precision float16)"


def run_lora_training(
    model_id: str = "Qwen/Qwen3.5-0.8B",
    data_dir: str = "cleaned_data",
    output_dir: str = "saved_models/llm_adapters/gamemetrics_lora_adapter",
    max_train_samples: Optional[int] = None,
    max_eval_samples: int = 30,
    eval_batch_size: int = 8,
    epochs: int = 2,
    batch_size: int = 4,
    grad_accum: int = 2,
    learning_rate: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    top_p: float = 0.9,
    temperature: float = 0.7,
    seed: int = 42
) -> Optional[Dict[str, Any]]:
    """
    Executes standard FP16/BF16 LoRA fine-tuning without quantization.
    Compatible with single-GPU local training and multi-GPU DDP (torchrun).
    """
    hf_token = os.getenv("HF_TOKEN") or None
    is_distributed, rank, local_rank, world_size = get_dist_info()
    is_main = (not is_distributed) or (rank == 0)

    if is_distributed and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
        if not dist.is_initialized():
            pg_kwargs: Dict[str, Any] = {"backend": "nccl", "timeout": timedelta(minutes=30)}
            if "device_id" in inspect.signature(dist.init_process_group).parameters:
                pg_kwargs["device_id"] = torch.device(device)
            dist.init_process_group(**pg_kwargs)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        set_seed(seed)
        resolved_output = resolve_output_dir(output_dir)
        if is_main:
            os.makedirs(resolved_output, exist_ok=True)
        if is_distributed:
            dist.barrier()

        use_bf16, use_fp16, model_dtype, precision_desc = detect_precision_config()
        sample_desc = f"{max_train_samples:,} samples" if max_train_samples else "Full Dataset (all samples)"

        if is_main:
            gpu_names = (
                [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                if torch.cuda.is_available() else ["CPU"]
            )
            print("==================================================================")
            print("      STEAM HIT PREDICTOR - PHASE 3: STANDARD LORA FINE-TUNING   ")
            print("==================================================================")
            print(f"Base Model:             {model_id}")
            print(f"Quantization:           None (Standard FP16/BF16 LoRA)")
            print(f"Mixed Precision:        {precision_desc}")
            print(f"Compute Devices:        {world_size}x {gpu_names[0]} ({gpu_names})")
            print(f"Distributed Mode:       {'DDP (torchrun)' if is_distributed else 'Single Device'}")
            print(f"LoRA Config:            r={lora_r}, alpha={lora_alpha}, target='all-linear'")
            print(f"Training Epochs:        {epochs}")
            print(f"Training Dataset:       {sample_desc} from {data_dir}")
            print(f"Sampling Parameters:    top_p={top_p}, temperature={temperature}")
            print(f"Target Output Adapter:  {resolved_output}")
            print("==================================================================\n")

        # 1. Load Data Splits
        df_train = load_cleaned_data_split(
            data_dir=data_dir, split="train", max_samples=max_train_samples, seed=seed, verbose=is_main
        )
        df_eval = load_cleaned_data_split(
            data_dir=data_dir, split="test", max_samples=max_eval_samples, seed=seed, verbose=is_main
        )

        # 2. Pre-fetch Tokenizer & Base Model on Rank 0 first to avoid HF Hub race under DDP
        if is_distributed and not is_main:
            dist.barrier()

        tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        if is_main:
            print(f"Loading base model '{model_id}' in {model_dtype} on {device} (no quantization)...")
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=model_dtype,
            token=hf_token,
        ).to(device)

        if is_distributed and is_main:
            dist.barrier()

        if hasattr(base_model, "generation_config") and base_model.generation_config is not None:
            base_model.generation_config.top_p = top_p
            base_model.generation_config.temperature = temperature
            base_model.generation_config.do_sample = True

        # 4. Before Fine-Tuning Evaluation (Rank 0 only)
        before_metrics = None
        if is_main:
            before_metrics = evaluate_model_on_dataset(
                model=base_model,
                tokenizer=tokenizer,
                df_eval=df_eval,
                device=device,
                top_p=top_p,
                temperature=temperature,
                eval_batch_size=eval_batch_size,
                label="Before Fine-Tuning (Base Model)",
            )

        if is_distributed:
            dist.barrier()

        # 5. Configure Standard LoRA across Attention + Gated DeltaNet + MLP layers
        set_seed(seed)
        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules="all-linear",
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )

        disable_incompatible_peft_torchao(verbose=is_main)
        peft_model = get_peft_model(base_model, peft_config)
        # Keep trainable LoRA weights in float32 when training with FP16 AMP GradScaler
        if use_fp16:
            for param in peft_model.parameters():
                if param.requires_grad and param.dtype != torch.float32:
                    param.data = param.data.float()

        if is_main:
            peft_model.print_trainable_parameters()

        # 6. Build Prompt-Completion Dataset
        train_hf_ds = prepare_hf_training_dataset(df_train, tokenizer, verbose=is_main)

        # 7. SFTConfig & SFTTrainer
        tmp_ckpt_dir = os.path.join(resolved_output, "_checkpoints")
        if is_main:
            os.makedirs(tmp_ckpt_dir, exist_ok=True)
        if is_distributed:
            dist.barrier()

        steps_per_epoch = max(1, int(np.ceil(len(train_hf_ds) / (batch_size * grad_accum * world_size))))
        total_steps = steps_per_epoch * epochs
        warmup_steps = max(2, int(0.05 * total_steps))

        sft_config = SFTConfig(
            output_dir=tmp_ckpt_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            learning_rate=learning_rate,
            warmup_steps=warmup_steps,
            lr_scheduler_type="cosine",
            max_grad_norm=1.0,
            logging_steps=max(1, min(20, total_steps // 10 or 1)),
            save_strategy="no",
            fp16=use_fp16,
            bf16=use_bf16,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            ddp_find_unused_parameters=False if is_distributed else None,
            max_length=512,
            report_to="none",
            seed=seed,
        )

        trainer = SFTTrainer(
            model=peft_model,
            train_dataset=train_hf_ds,
            args=sft_config,
            processing_class=tokenizer,
        )

        if is_main:
            eff_batch = batch_size * grad_accum * world_size
            print(
                f"\nStarting standard LoRA fine-tuning ({epochs} epochs, {len(df_train):,} games, "
                f"effective batch={eff_batch}, {total_steps} steps)..."
            )

        train_start_t = time.time()
        train_result = trainer.train()
        training_duration = time.time() - train_start_t
        train_loss = train_result.training_loss

        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            print(f"[Rank {rank}/{world_size}] {torch.cuda.get_device_name(device)} ({device}) Peak VRAM: {peak_gb:.2f} GB")

        trainer.accelerator.wait_for_everyone()

        if is_main:
            print(f"Fine-tuning complete in {training_duration:.2f}s! Final Training Loss: {train_loss:.4f}")
            shutil.rmtree(tmp_ckpt_dir, ignore_errors=True)

        # 8. Save Adapter, Tokenizer & Run After Evaluation (Rank 0)
        summary = None
        if is_main:
            unwrapped_model = trainer.accelerator.unwrap_model(trainer.model)
            print(f"\nSaving fine-tuned LoRA adapter to: '{resolved_output}'...")
            unwrapped_model.save_pretrained(resolved_output)
            tokenizer.save_pretrained(resolved_output)

            if not is_running_on_kaggle():
                root_adapter_dir = os.path.dirname(resolved_output)
                unwrapped_model.save_pretrained(root_adapter_dir)
                tokenizer.save_pretrained(root_adapter_dir)
                print(f"Saved adapter artifacts to: '{root_adapter_dir}' and '{resolved_output}'")

            after_metrics = evaluate_model_on_dataset(
                model=unwrapped_model,
                tokenizer=tokenizer,
                df_eval=df_eval,
                device=device,
                top_p=top_p,
                temperature=temperature,
                eval_batch_size=eval_batch_size,
                label="After Fine-Tuning (Standard LoRA Adapter)",
            )

            mae_diff = before_metrics["mae"] - after_metrics["mae"]
            acc_diff = after_metrics["accuracy_within_tolerance_pct"] - before_metrics["accuracy_within_tolerance_pct"]

            print("\n==================================================================")
            print("            STANDARD LORA BEFORE VS AFTER IMPROVEMENT REPORT      ")
            print("==================================================================")
            print(f"{'Metric':<32} | {'Before (Base)':<15} | {'After (LoRA)':<15} | {'Improvement'}")
            print("-" * 78)
            print(
                f"{'JSON Schema Validity':<32} | {before_metrics['validity_rate_pct']:>13.1f}% | "
                f"{after_metrics['validity_rate_pct']:>13.1f}% | "
                f"{after_metrics['validity_rate_pct'] - before_metrics['validity_rate_pct']:>+10.1f}%"
            )
            print(
                f"{'Mean Absolute Error (MAE)':<32} | {before_metrics['mae']:>15.2f} | "
                f"{after_metrics['mae']:>15.2f} | {-mae_diff:>+11.2f} (lower is better)"
            )
            print(
                f"{'Accuracy (+/- 2.0 tolerance)':<32} | {before_metrics['accuracy_within_tolerance_pct']:>13.1f}% | "
                f"{after_metrics['accuracy_within_tolerance_pct']:>13.1f}% | {acc_diff:>+10.1f}%"
            )
            print("==================================================================\n")

            summary = {
                "model_id": model_id,
                "method": "LoRA (Standard Precision, No Quantization)",
                "quantization": "None",
                "precision": precision_desc,
                "bf16": use_bf16,
                "fp16": use_fp16,
                "world_size": world_size,
                "distributed_ddp": is_distributed,
                "lora_rank": lora_r,
                "lora_alpha": lora_alpha,
                "lora_dropout": lora_dropout,
                "target_modules": "all-linear",
                "top_p": top_p,
                "temperature": temperature,
                "eval_batch_size": eval_batch_size,
                "training_epochs": epochs,
                "training_samples": len(df_train),
                "evaluation_samples": len(df_eval),
                "final_train_loss": round(float(train_loss), 4),
                "training_duration_sec": round(training_duration, 2),
                "adapter_save_path": resolved_output,
                "before_finetuning": before_metrics,
                "after_finetuning": after_metrics,
                "improvement": {
                    "mae_reduction": round(float(mae_diff), 2),
                    "accuracy_gain_pct": round(float(acc_diff), 2),
                    "validity_gain_pct": round(
                        float(after_metrics["validity_rate_pct"] - before_metrics["validity_rate_pct"]), 2
                    ),
                },
            }

            results_dir = os.path.join(
                "/kaggle/working" if is_running_on_kaggle() else CURRENT_DIR,
                "baseline_results",
            )
            os.makedirs(results_dir, exist_ok=True)
            results_path = os.path.join(results_dir, "lora_training_results.json")
            with open(results_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(f"Saved complete evaluation report to: '{results_path}'")

        trainer.accelerator.wait_for_everyone()
        return summary

    finally:
        if is_distributed and dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(
        description="Steam Hit Predictor - Phase 3: Standard FP16/BF16 LoRA Fine-Tuning"
    )
    parser.add_argument("--data-dir", type=str, default="cleaned_data", help="Dataset directory or /kaggle/input path")
    parser.add_argument("--output-dir", type=str, default="saved_models/llm_adapters/gamemetrics_lora_adapter", help="Adapter output directory")
    parser.add_argument("--epochs", type=int, default=2, help="Number of fine-tuning epochs (default: 2)")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device train batch size (default: 4)")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps (default: 2)")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="AdamW learning rate (default: 2e-4)")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Max training samples (default: None for full set)")
    parser.add_argument("--max-eval-samples", type=int, default=30, help="Holdout test samples for before/after evaluation")
    parser.add_argument("--eval-batch-size", type=int, default=8, help="Evaluation batch size (default: 8)")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank (default: 16)")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha (default: 32)")
    parser.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling top-p (default: 0.9)")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (0.0 for greedy; default: 0.7)")

    args = parser.parse_args()

    run_lora_training(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.learning_rate,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        eval_batch_size=args.eval_batch_size,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        top_p=args.top_p,
        temperature=args.temperature,
    )


if __name__ == "__main__":
    main()
