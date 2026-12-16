"""
model_registry.py
=================
Central Model Registry tracking all trained SIGNIFY models across the 4 tasks:
1. alphabet (Model A)
2. fingerspelling (Model B)
3. isolated (Model C)
4. continuous (Model D)

Saves both `backend/models/model_registry.json` and SQLite `model_registry` table.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .database import BACKEND_DIR, SignifyDatabase

REGISTRY_JSON_PATH = BACKEND_DIR / "models" / "model_registry.json"


def register_model(
    model_key: str,
    model_name: str,
    model_version: str,
    task_type: str,
    training_dataset: str,
    input_feature_size: int,
    vocab_size: int,
    architecture: str,
    checkpoint_path: Path,
    vocab_path: Path,
    feature_config: Dict[str, Any],
    val_metrics: Dict[str, Any],
    test_metrics: Dict[str, Any],
    trained_at: Optional[str] = None,
) -> Dict[str, Any]:
    timestamp = trained_at or time.strftime("%Y-%m-%dT%H:%M:%S%z")
    entry = {
        "model_key": model_key,
        "model_name": model_name,
        "model_version": model_version,
        "task_type": task_type,
        "training_dataset": training_dataset,
        "input_feature_size": int(input_feature_size),
        "vocab_size": int(vocab_size),
        "architecture": architecture,
        "checkpoint_path": str(checkpoint_path),
        "vocab_path": str(vocab_path),
        "feature_config": feature_config,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "trained_at": timestamp,
    }

    REGISTRY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    registry: Dict[str, Any] = {}
    if REGISTRY_JSON_PATH.exists():
        try:
            registry = json.loads(REGISTRY_JSON_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            registry = {}
    registry[model_key] = entry
    REGISTRY_JSON_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    try:
        db = SignifyDatabase()
        db.upsert_model_registry(entry)
    except Exception:
        pass

    return entry


def load_model_registry() -> Dict[str, Any]:
    if not REGISTRY_JSON_PATH.exists():
        return {}
    try:
        return json.loads(REGISTRY_JSON_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
