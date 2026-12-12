"""setup_utils.py
Standardized environment configuration, hardware detection, Kaggle & Hugging Face
authentication, Google Drive persistence, and automated competition dataset
acquisition for AI HW 4 (Ukrainian Grade-5 Math SLM).
"""

import json
import os
import random
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch

COMPETITION_NAME = "ukrainian-school-math-slm-hw4-ucu-ai-2026"

CANDIDATE_DATASET_DIRS = [
    Path("dataset"),
    Path("/content/dataset"),
    Path("/content/ai-hw-4/dataset"),
    Path("/content/drive/MyDrive/ai_hw4_checkpoints/dataset"),
    Path.home() / ".cache" / "kagglehub" / "competitions" / COMPETITION_NAME,
    Path("/kaggle/input") / COMPETITION_NAME,
    Path("data"),
]


def setup_kaggle_credentials(
    kaggle_json_path: Union[str, Path] = "kaggle.json",
    backup_json_str: Optional[str] = None,
) -> bool:
    """Configures Kaggle API authentication.

    Tries in order:
    1. backup_json_str if provided (useful for Google Colab / Kaggle).
    2. Local kaggle_json_path file (e.g. ./kaggle.json).
    3. Existing ~/.kaggle/kaggle.json.

    Sets KAGGLE_USERNAME and KAGGLE_KEY environment variables and creates ~/.kaggle/kaggle.json.
    """
    creds: Optional[Dict[str, str]] = None
    source_desc = ""

    # 1. Backup string
    if backup_json_str and backup_json_str.strip():
        try:
            parsed = json.loads(backup_json_str.strip())
            u = parsed.get("username", "")
            k = parsed.get("key", "")
            if (
                u
                and k
                and "USERNAME_HERE" not in u
                and "API_KEY_HERE" not in k
                and "YOUR_" not in u
            ):
                creds = parsed
                source_desc = "backup string in notebook"
        except json.JSONDecodeError as e:
            print(f"[Kaggle]: Warning: Failed to parse backup_json_str as JSON: {e}")

    # 2. Local file
    if creds is None:
        p = Path(kaggle_json_path)
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    creds = json.load(f)
                source_desc = f"local file ({p})"
            except Exception as e:
                print(f"[Kaggle]: Warning: Failed to read {p}: {e}")

    # 3. Existing ~/.kaggle/kaggle.json
    dest_path = Path.home() / ".kaggle" / "kaggle.json"
    if creds is None and dest_path.exists():
        try:
            with open(dest_path, "r", encoding="utf-8") as f:
                creds = json.load(f)
            source_desc = f"existing {dest_path}"
        except Exception as e:
            print(f"[Kaggle]: Warning: Failed to read {dest_path}: {e}")

    if creds and "username" in creds and "key" in creds:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dest_path, "w", encoding="utf-8") as f:
            json.dump(creds, f)
        try:
            dest_path.chmod(0o600)
        except OSError:
            pass

        os.environ["KAGGLE_USERNAME"] = creds["username"]
        os.environ["KAGGLE_KEY"] = creds["key"]
        print(
            f"[Kaggle]: Credentials configured from {source_desc} "
            f"(User: {creds['username']})"
        )
        return True

    print(
        "[Kaggle]: No valid Kaggle credentials found. "
        "Provide 'kaggle.json' or set backup_json_str."
    )
    return False


def setup_hf_token(token: Optional[str] = None) -> bool:
    """Configures Hugging Face authentication (required for gated Gemma-3 models).

    Checks in order:
    1. Explicit `token` argument.
    2. `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN` environment variables.
    3. Google Colab userdata secret named `HF_TOKEN`.
    4. Kaggle user secrets named `HF_TOKEN`.
    """
    resolved = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    if not resolved and Path("/content").exists():
        try:
            from google.colab import userdata  # type: ignore[import-not-found]

            resolved = userdata.get("HF_TOKEN")
        except Exception:
            pass

    if not resolved and Path("/kaggle/working").exists():
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

            resolved = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            pass

    if resolved and resolved.strip() and "YOUR_HF_TOKEN" not in resolved:
        os.environ["HF_TOKEN"] = resolved.strip()
        try:
            from huggingface_hub import login

            login(token=resolved.strip(), add_to_git_credential=False)
        except Exception:
            pass
        print("[HuggingFace]: Token configured successfully.")
        return True

    print(
        "[HuggingFace]: No HF_TOKEN detected. "
        "Gated models like google/gemma-3-4b-it require accepting the license "
        "and setting HF_TOKEN."
    )
    return False


def setup_environment(
    seed: int = 42,
    mount_gdrive: bool = True,
    gdrive_folder: str = "ai_hw4_checkpoints",
) -> Dict[str, Any]:
    """Initializes deterministic seeds, detects hardware capabilities (including
    bf16 support for Gemma-3 safety on T4 GPUs), and optionally mounts Google Drive.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    is_cuda = torch.cuda.is_available()
    is_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    bf16_supported = False
    gpu_name = "CPU"
    vram_gb = 0.0

    if is_cuda:
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        bf16_supported = bool(torch.cuda.is_bf16_supported())
        precision_note = (
            "bfloat16 native"
            if bf16_supported
            else "NO bfloat16 (T4/Volta/Turing) -> avoid raw float16 for Gemma-3!"
        )
        print(
            f"[Environment]: CUDA GPU ({gpu_name}, {vram_gb:.1f} GB VRAM) | {precision_note}"
        )
    elif is_mps:
        device = torch.device("mps")
        gpu_name = "Apple Silicon MPS"
        print("[Environment]: Apple Silicon (MPS)")
    else:
        device = torch.device("cpu")
        print("[Environment]: CPU Only")

    in_colab = Path("/content").exists()
    in_kaggle = Path("/kaggle/working").exists()
    gdrive_dir: Optional[Path] = None

    if mount_gdrive and in_colab:
        try:
            from google.colab import drive  # type: ignore[import-not-found]

            if not Path("/content/drive/MyDrive").exists():
                drive.mount("/content/drive")
            gdrive_dir = Path("/content/drive/MyDrive") / gdrive_folder
            gdrive_dir.mkdir(parents=True, exist_ok=True)
            print(f"[Google Drive]: Mounted -> {gdrive_dir}")
        except Exception as e:
            print(f"[Google Drive]: Mount skipped ({type(e).__name__})")

    checkpoint_dir = gdrive_dir if gdrive_dir is not None else Path("runs")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    return {
        "device": device,
        "is_cuda": is_cuda,
        "is_mps": is_mps,
        "bf16_supported": bf16_supported,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "in_colab": in_colab,
        "in_kaggle": in_kaggle,
        "checkpoint_dir": checkpoint_dir,
        "seed": seed,
    }


def ensure_dataset(
    custom_dir: Optional[Union[str, Path]] = None,
    auto_download: bool = True,
    backup_kaggle_json: Optional[str] = None,
    load_dfs: bool = True,
) -> Tuple[Path, Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Locates or automatically downloads the HW4 competition dataset via kagglehub.

    Returns:
        (dataset_dir, train_df, test_df, sample_sub_df)
    """
    resolved_dir: Optional[Path] = None

    if custom_dir is not None:
        p = Path(custom_dir)
        if p.exists() and (p / "train.csv").exists():
            resolved_dir = p

    if resolved_dir is None:
        for c in CANDIDATE_DATASET_DIRS:
            if c.exists() and (c / "train.csv").exists():
                resolved_dir = c
                break

    if resolved_dir is None and auto_download:
        print(f"--> Dataset not found locally. Downloading '{COMPETITION_NAME}'...")
        setup_kaggle_credentials(backup_json_str=backup_kaggle_json)

        try:
            import kagglehub

            dataset_path_str = kagglehub.competition_download(COMPETITION_NAME)
            resolved_dir = Path(dataset_path_str)
            print(f"--> kagglehub download successful: {resolved_dir}")
        except Exception as e_hub:
            print(f"--> kagglehub failed: {e_hub}. Falling back to Kaggle CLI...")
            zip_name = f"{COMPETITION_NAME}.zip"
            target_dir = (
                Path("/content/dataset") if Path("/content").exists() else Path("dataset")
            )
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "kaggle",
                        "competitions",
                        "download",
                        "-c",
                        COMPETITION_NAME,
                    ],
                    check=True,
                )
                target_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zip_name, "r") as zf:
                    zf.extractall(target_dir)
                resolved_dir = target_dir
            except Exception as e_cli:
                raise RuntimeError(
                    f"Failed to download dataset. Hub error: {e_hub}, CLI error: {e_cli}"
                )

    if resolved_dir is None or not (resolved_dir / "train.csv").exists():
        raise FileNotFoundError(
            f"Could not locate train.csv in resolved directory: {resolved_dir}"
        )

    print(f"[Dataset]: Resolved dataset root -> {resolved_dir}")

    train_df = test_df = sample_sub_df = None
    if load_dfs:
        train_df = pd.read_csv(resolved_dir / "train.csv", dtype={"id": str, "answer": str})
        print(
            f"[Dataset]: train.csv loaded ({len(train_df):,} rows, "
            f"skills: {train_df['skill'].nunique()}, cols: {list(train_df.columns)})"
        )
        test_path = resolved_dir / "test.csv"
        if test_path.exists():
            test_df = pd.read_csv(test_path, dtype={"id": str})
            print(
                f"[Dataset]: test.csv loaded ({len(test_df):,} rows, "
                f"cols: {list(test_df.columns)})"
            )
        sub_path = resolved_dir / "sample_submission.csv"
        if sub_path.exists():
            sample_sub_df = pd.read_csv(sub_path, dtype={"id": str, "answer": str})
            print(f"[Dataset]: sample_submission.csv loaded ({len(sample_sub_df):,} rows)")

    return resolved_dir, train_df, test_df, sample_sub_df


def resolve_storage(
    runtime: str = "auto",
    subdir: str = "01_inference_prompting",
    local_root: Union[str, Path] = "runs",
    gdrive_folder: str = "ai_hw4_checkpoints",
) -> Path:
    """Returns a persistent output directory for predictions, caches, and figures.

    Args:
        runtime: "auto", "colab", "kaggle", or "local".
        subdir: Subdirectory name for the current notebook/experiment.
    """
    if runtime == "auto":
        if Path("/content").exists():
            runtime = "colab"
        elif Path("/kaggle/working").exists():
            runtime = "kaggle"
        else:
            runtime = "local"

    if runtime == "colab":
        if not Path("/content/drive/MyDrive").exists():
            try:
                from google.colab import drive  # type: ignore[import-not-found]

                drive.mount("/content/drive")
            except Exception:
                pass
        if Path("/content/drive/MyDrive").exists():
            root = Path("/content/drive/MyDrive") / gdrive_folder
        else:
            root = Path("/content") / local_root
    elif runtime == "kaggle":
        root = Path("/kaggle/working") / local_root
    elif runtime == "local":
        root = Path(local_root)
    else:
        raise ValueError(f"Unknown runtime: {runtime!r}")

    out = (root / subdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"[Storage]: ({runtime}) -> {out}")
    return out
