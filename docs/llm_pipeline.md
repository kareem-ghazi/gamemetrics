# LLM Pipeline (`llm-pipeline/`)

The LLM pipeline fine-tunes **`Qwen/Qwen3.5-0.8B`** using standard FP16/BF16 LoRA (no BitsAndBytes quantization) to extract three continuous vibe scores (`hype_score`, `story_score`, `nostalgia_score`) from a game's title, genres, and store description.

## Modules

- `llm-pipeline/inference_baseline.py`: End-to-end GPU/CPU inference baseline measuring JSON validity rate, tokens/sec, latency, process RAM, and GPU VRAM.
- `llm-pipeline/prompting_baseline.py`: Compares Zero-Shot, Few-Shot, and Chain-of-Thought prompting strategies against ground-truth vibe targets.
- `llm-pipeline/lora_training.py`: Local single-GPU / `torchrun` DDP LoRA training script using non-thinking Qwen3.5 chat formatting (`enable_thinking=False`) and prompt-completion loss masking via TRL `SFTTrainer`.
- `llm-pipeline/gamemetrics_lora_kaggle.ipynb`: 10-cell modular Kaggle notebook configured for **GPU T4 x2** DDP training (`torchrun`), splitting helper utilities (`gamemetrics_utils.py`, `gamemetrics_eval.py`, `gamemetrics_train.py`) and exporting `/kaggle/working/gamemetrics_lora_adapter.zip`.
- `llm-pipeline/kaggle_upload_dataset.py`: Uploads `cleaned_data/` splits to Kaggle Datasets (`kareemghazi/steam-hit-predictor-cleaned-data`) via `kagglehub`.

## Shared Editable Configuration

Both `lora_training.py` and `gamemetrics_lora_kaggle.ipynb` expose top-level variables (`MODEL_ID = "Qwen/Qwen3.5-0.8B"`, `SEED = 42`, `MAX_TRAIN_SAMPLES = None`, `MAX_EVAL_SAMPLES = 1000`, `EPOCHS = 1`, `BATCH_SIZE = 4`, `GRAD_ACCUM = 2`, `LORA_R = 32`, `LORA_ALPHA = 32`, `EVAL_BATCH_SIZE = 16`, `TOP_P = 0.9`, `TEMPERATURE = 0.7`, `TOLERANCE = 0.5`) while leaving remaining `LoraConfig`/`SFTConfig` options at library defaults (`target_modules="all-linear"` for Qwen3.5).

## Benchmark Summary (1-Epoch FP16 2x Tesla T4 DDP Run, `22,248` Train / `1,000` Test)

- **Adapter Output:** `saved_models/llm_adapters/gamemetrics_lora_adapter/` (`llm-pipeline/baseline_results/lora_training_results.json`)
- **Final Train Loss:** `0.2033` (`2,896.01s` across `2` GPUs)
- **JSON Validity:** `100.0%`
- **MAE:** `1.95` (base) -> **`0.11`** (LoRA, **`-1.84`**)
- **Accuracy (+/- 0.5 tolerance):** `14.93%` -> **`95.43%`** (**`+80.5%`**)
- **Avg Latency:** `0.251s / game` (`eval_batch_size=16`)
