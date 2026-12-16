"""
pipeline.py
===========
Unified CLI Entry Point for SIGNIFY (Dataset Download, Inspection,
Preprocessing, Multi-Task Training, and Evaluation).

Commands:
    python -m app.pipeline download
    python -m app.pipeline inspect
    python -m app.pipeline preprocess [--task all|alphabet|fingerspelling|isolated|continuous] [--force]
    python -m app.pipeline train --task alphabet|fingerspelling|isolated|continuous|all
    python -m app.pipeline evaluate
    python -m app.pipeline all
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def check_dependencies() -> Dict[str, bool]:
    required = ["torch", "numpy", "pandas", "cv2", "mediapipe", "fastapi", "sklearn", "openpyxl", "vosk"]
    status = {}
    missing = []
    for pkg in required:
        try:
            importlib.import_module(pkg)
            status[pkg] = True
        except ImportError:
            status[pkg] = False
            missing.append(pkg)
    if missing:
        raise RuntimeError(f"Missing required Python packages: {missing}. Run pip install -r backend/requirements.txt")
    return status


def cmd_download(args) -> None:
    from dataset_manager import DatasetManager
    mgr = DatasetManager()
    mgr.download_all(targets=args.datasets, max_fs_videos=getattr(args, "max_fs_videos", 0))


def cmd_inspect(args) -> None:
    from inspect_datasets import run_inspection
    from validate_datasets import validate_all
    run_inspection(check_videos=not getattr(args, "skip_video_check", False))
    validate_all()


def cmd_preprocess(args) -> None:
    task = getattr(args, "task", "all")
    force = getattr(args, "force", False)

    if task in ("all", "alphabet"):
        out_npz = PROJECT_ROOT / "datasets" / "processed" / "alphabet" / "alphabet_v1.npz"
        if out_npz.exists() and not force:
            print(f"✔ [Skip] Alphabet preprocessed file already valid: {out_npz}")
        else:
            from .prepare_alphabet_data import prepare_alphabet_dataset
            prepare_alphabet_dataset()

    if task in ("all", "fingerspelling"):
        out_npz = PROJECT_ROOT / "datasets" / "processed" / "fingerspelling" / "fingerspelling_v1.npz"
        if out_npz.exists() and not force:
            print(f"✔ [Skip] Fingerspelling preprocessed file already valid: {out_npz}")
        else:
            from .prepare_fingerspelling_data import prepare_fingerspelling_dataset
            prepare_fingerspelling_dataset()

    if task in ("all", "isolated"):
        out_npz = BACKEND_DIR / "data" / "isolated_signs_v1.npz"
        if out_npz.exists() and not force:
            print(f"✔ [Skip] Isolated signs preprocessed file already valid: {out_npz}")
        else:
            from .prepare_isolated_data import prepare_isolated_dataset
            corpus = BACKEND_DIR / "data" / "ISL_CSLRT_Corpus"
            prepare_isolated_dataset(
                corpus_dir=corpus,
                word_xlsx_path=corpus / "corpus_csv_files" / "ISL_CSLRT_Corpus_word_details.xlsx",
                model_path=BACKEND_DIR / "models" / "hand_landmarker.task",
                output_npz=out_npz,
                output_vocab=BACKEND_DIR / "data" / "isolated_vocab_v1.json",
                output_manifest=BACKEND_DIR / "data" / "isolated_manifest_v1.csv",
                output_report=BACKEND_DIR / "data" / "isolated_preprocessing_report_v1.json",
            )

    if task in ("all", "continuous"):
        out_npz = BACKEND_DIR / "data" / "frame_sequences_v1.npz"
        if out_npz.exists() and not force:
            print(f"✔ [Skip] Continuous frame dataset already valid: {out_npz}")
        else:
            from .prepare_frame_data import run_pipeline as run_frame_prep
            run_frame_prep(
                corpus_dir=BACKEND_DIR / "data" / "ISL_CSLRT_Corpus",
                model_path=BACKEND_DIR / "models" / "hand_landmarker.task",
                output_npz=out_npz,
                output_vocab=BACKEND_DIR / "data" / "frame_vocab_v1.json",
                output_manifest=BACKEND_DIR / "data" / "frame_manifest_v1.csv",
                output_report=BACKEND_DIR / "data" / "frame_preprocessing_report_v1.json",
            )


def cmd_train(args) -> None:
    task = args.task
    epochs = getattr(args, "epochs", 0)
    force = getattr(args, "force", False)

    if task in ("alphabet", "all"):
        ckpt = BACKEND_DIR / "models" / "alphabet_classifier_v1.pt"
        if ckpt.exists() and not force:
            print(f"✔ [Skip] Alphabet model already trained: {ckpt}")
        else:
            from .train_alphabet import train_alphabet_model
            train_alphabet_model(epochs=epochs or 45)

    if task in ("fingerspelling", "all"):
        ckpt = BACKEND_DIR / "models" / "fingerspelling_bilstm_ctc_v1.pt"
        if ckpt.exists() and not force:
            print(f"✔ [Skip] Fingerspelling model already trained: {ckpt}")
        else:
            from .train_fingerspelling import train_fingerspelling_model
            train_fingerspelling_model(epochs=epochs or 80)

    if task in ("isolated", "all"):
        ckpt = BACKEND_DIR / "models" / "isolated_sign_model_v3.pt"
        if ckpt.exists() and not force:
            print(f"✔ [Skip] Isolated v3 model already trained: {ckpt}")
        else:
            from .train_isolated_v3 import train_isolated_v3
            train_isolated_v3(epochs=epochs or 110)

    if task in ("continuous", "all"):
        ckpt = BACKEND_DIR / "models" / "frame_bilstm_ctc_v2.pt"
        if ckpt.exists() and not force:
            print(f"✔ [Skip] Continuous frame v2 model already trained: {ckpt}")
        else:
            from .train_continuous_v2 import train_continuous_v2
            train_continuous_v2(epochs=epochs or 90)


def cmd_evaluate(_args) -> None:
    from .evaluate_models import evaluate_all_models
    res = evaluate_all_models()
    print(json.dumps(res, indent=2))


def cmd_all(args) -> None:
    t0 = time.time()
    print("[1/5] Checking dependencies...")
    deps = check_dependencies()
    print(f"✔ Dependencies verified: {list(deps.keys())}")

    print("\n[2/5] Verifying/downloading permitted datasets...")
    cmd_download(argparse.Namespace(datasets=None, max_fs_videos=0))

    print("\n[3/5] Inspecting datasets...")
    cmd_inspect(argparse.Namespace(skip_video_check=False))

    print("\n[4/5] Preprocessing datasets...")
    cmd_preprocess(argparse.Namespace(task="all", force=getattr(args, "force", False)))

    print("\n[5/5] Training & evaluating all supported models...")
    cmd_train(argparse.Namespace(task="all", epochs=0, force=getattr(args, "force", False)))
    cmd_evaluate(argparse.Namespace())
    print(f"\n✔ Complete SIGNIFY pipeline finished in {time.time() - t0:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="SIGNIFY Master Pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download permitted datasets & generate manifest")
    p_dl.add_argument("--datasets", nargs="*", default=None)
    p_dl.add_argument("--max-fs-videos", type=int, default=0)

    p_in = sub.add_parser("inspect", help="Inspect & validate all datasets")
    p_in.add_argument("--skip-video-check", action="store_true")

    p_pp = sub.add_parser("preprocess", help="Preprocess task datasets")
    p_pp.add_argument("--task", choices=["all", "alphabet", "fingerspelling", "isolated", "continuous"], default="all")
    p_pp.add_argument("--force", action="store_true")

    p_tr = sub.add_parser("train", help="Train specified task model(s)")
    p_tr.add_argument("--task", choices=["alphabet", "fingerspelling", "isolated", "continuous", "all"], required=True)
    p_tr.add_argument("--epochs", type=int, default=0)
    p_tr.add_argument("--force", action="store_true")

    sub.add_parser("evaluate", help="Evaluate all trained models on held-out test splits")

    p_all = sub.add_parser("all", help="Run full end-to-end download -> inspect -> preprocess -> train -> evaluate pipeline")
    p_all.add_argument("--force", action="store_true")

    args = parser.parse_args()
    if args.command == "download":
        cmd_download(args)
    elif args.command == "inspect":
        cmd_inspect(args)
    elif args.command == "preprocess":
        cmd_preprocess(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    elif args.command == "all":
        cmd_all(args)


if __name__ == "__main__":
    main()
