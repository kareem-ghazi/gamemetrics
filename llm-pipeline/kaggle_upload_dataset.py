#!/usr/bin/env python3
"""GameMetrics - Kaggle Dataset Uploader for cleaned_data/."""

import os
from pathlib import Path
from dotenv import load_dotenv
import kagglehub
from kagglehub.config import set_kaggle_api_token

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def upload_dataset_to_kaggle(
    data_dir: Path = PROJECT_ROOT / "cleaned_data",
    slug: str = "steam-hit-predictor-cleaned-data",
    version_notes: str = "Cleaned Steam dataset splits for LoRA training",
) -> dict:
    """Uploads cleaned_data/ to Kaggle Datasets via kagglehub."""
    api_token = os.getenv("KAGGLE_API_TOKEN", "").strip()
    if not api_token:
        raise RuntimeError("Missing KAGGLE_API_TOKEN in .env")

    os.environ["KAGGLE_API_TOKEN"] = api_token
    set_kaggle_api_token(api_token)
    username = kagglehub.whoami(verbose=False)["username"]
    handle = f"{username}/{slug}"
    local_path = Path(data_dir).resolve()

    print(f"Uploading '{local_path}' to Kaggle Dataset '{handle}'...")
    kagglehub.dataset_upload(
        handle=handle,
        local_dataset_dir=str(local_path),
        version_notes=version_notes,
    )

    result = {
        "dataset_handle": handle,
        "kaggle_web_url": f"https://www.kaggle.com/datasets/{handle}",
        "kaggle_input_path": f"/kaggle/input/{slug}",
    }
    print(f"Upload complete: {result['kaggle_web_url']} (Kaggle mount: {result['kaggle_input_path']})")
    return result


if __name__ == "__main__":
    upload_dataset_to_kaggle()
