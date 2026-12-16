"""
main.py
=======
SIGNIFY (Built on SignBridge AI) — FastAPI Backend

Supports:
- Multi-task ISL recognition:
  - Model A: Static ISL Alphabet Classifier (alphabet_classifier_v1.pt)
  - Model B: Continuous Fingerspelling BiLSTM-CTC (fingerspelling_bilstm_ctc_v1.pt)
  - Model C: Isolated ISL Sign Classifier (v3 Geometric+Cosine -> v2 Scaled -> v1 fallback)
  - Model D: Continuous Frame BiLSTM-CTC (v2 Group-Split+Velocity -> v1 -> legacy fallback)
- Temporal multi-window logit smoothing & confidence-aware UNKNOWN rejection
- User-specific Personalization (SQLite profiles, recognition history, personalized vocab,
  confirmed feedback, validation-gated personal adapters, versioning & rollback)
- Offline Text-to-Speech (/api/tts -> verified non-empty WAV)
- Offline Speech-to-Sign (/api/asr/transcribe via Vosk + /api/speech-to-sign + /api/videos H.264)
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from .cv_pipeline import assess_sequence_quality, count_active_hand_frames, extract_hand_features
from .database import BACKEND_DIR, SignifyDatabase
from .decoding import ctc_greedy_decode
from .isolated_model import IsolatedGeometricClassifier, IsolatedSignClassifier
from .model import BiLSTMCTC, BiLSTMCTCV2
from .model_registry import load_model_registry
from .personalization import PersonalizationManager
from .sign_library import SignVideoLibrary, inspect_video_clip
from .speech_asr import OfflineASREngine
from .speech_tts import OfflineTTSEngine
from .train_isolated_signs import scale_normalize_wrist_relative_126

PROJECT_ROOT = BACKEND_DIR.parent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("signify")

# ---------------------------------------------------------------------------
# Paths & Device
# ---------------------------------------------------------------------------
DEVICE = torch.device("cpu")

LEGACY_CTC_MODEL_PATH = BACKEND_DIR / "models" / "isl_bilstm_ctc.pt"
LEGACY_CTC_VOCAB_PATH = BACKEND_DIR / "data" / "vocab.json"
TRAINING_HISTORY_PATH = BACKEND_DIR / "models" / "training_history.json"

FRAME_V1_PATH = BACKEND_DIR / "models" / "frame_bilstm_ctc_v1.pt"
FRAME_V2_PATH = BACKEND_DIR / "models" / "frame_bilstm_ctc_v2.pt"
FRAME_VOCAB_PATH = BACKEND_DIR / "data" / "frame_vocab_v1.json"

ISOLATED_V1_PATH = BACKEND_DIR / "models" / "isolated_sign_model_v1.pt"
ISOLATED_V2_PATH = BACKEND_DIR / "models" / "isolated_sign_model_v2.pt"
ISOLATED_V3_PATH = BACKEND_DIR / "models" / "isolated_sign_model_v3.pt"
ISOLATED_V4_PATH = BACKEND_DIR / "models" / "isolated_sign_model_v4.pt"
ISOLATED_VOCAB_PATH = BACKEND_DIR / "data" / "isolated_vocab_v1.json"

ALPHABET_MODEL_PATH = BACKEND_DIR / "models" / "alphabet_classifier_v1.pt"
ALPHABET_VOCAB_PATH = PROJECT_ROOT / "datasets" / "processed" / "alphabet" / "alphabet_vocab_v1.json"

FINGERSPELLING_MODEL_PATH = BACKEND_DIR / "models" / "fingerspelling_bilstm_ctc_v1.pt"
FINGERSPELLING_VOCAB_PATH = PROJECT_ROOT / "datasets" / "processed" / "fingerspelling" / "fingerspelling_vocab_v1.json"
CORPUS_GLOSS_CSV = BACKEND_DIR / "data" / "ISL_CSLRT_Corpus" / "corpus_csv_files" / "ISL Corpus sign glosses.csv"


def _build_gloss_to_english() -> Dict[str, str]:
    mapping = {
        "YOU FREE TODAY": "Are you free today?",
        "YOU HIDE SOMETHING": "Are you hiding something?",
        "BRING WATER ME": "Bring water for me.",
        "I HELP YOU": "Can I help you?",
        "YOU REPEAT PLEASE": "Can you repeat that please?",
        "COMB YOU HAIR": "Comb your hair.",
        "CONGRATULATIONS": "Congratulations!",
        "CONGRATULATIIONS": "Congratulations!",
        "YOU PLEASE TALK SLOWER": "Could you please talk slower?",
        "DO ME FAVOUR": "Do me a favour.",
        "DONOT ABUSE HIM": "Do not abuse him.",
        "DONOT BE STUBBORN": "Do not be stubborn.",
        "DONOT HURT ME": "Do not hurt me.",
        "DO NOT MAKE ME ANGRY": "Do not make me angry.",
        "DO NOT TAKE IT HEART": "Do not take it to the heart.",
        "DO NOT WORRY": "Do not worry.",
        "DO YOU NEED SOMETHING": "Do you need something?",
        "GO SLEEP": "Go and sleep.",
        "YOUR FOOD": "Had your food?",
        "HE CAME TRAIN": "He came by train.",
        "HE GO INTO ROOM": "He is going into the room.",
        "HE ON WAY": "He is on the way.",
        "HE SHE MY FRIEND": "He/she is my friend.",
        "HE COMING TODAY": "He will be coming today.",
        "HELP ME": "Help me.",
        "HI HOW ARE YOU": "Hi, how are you?",
        "HOW THINGS": "How are things?",
        "HOW CAN I HELP YOU": "How can I help you?",
        "HOW CAN I TRUST YOU": "How can I trust you?",
        "HOW DARE YOU": "How dare you!",
        "HOW OLD ARE YOU": "How old are you?",
        "NICE MEET YOU": "Nice to meet you.",
        "THANK YOU": "Thank you so much.",
        "WHAT HAPPENED": "What happened?",
        "WHO ARE YOU": "Who are you?",
        "YOU WELCOME": "You are welcome.",
        "YOU GOOD": "You are good.",
        "YOU BAD": "You are bad.",
        "I HUNGRY": "I am hungry.",
        "I TIRED": "I am tired.",
        "I HAPPY": "I am very happy.",
        "WHERE YOU FROM": "Where are you from?",
        "TELL ME TRUTH": "Tell me the truth.",
    }
    if CORPUS_GLOSS_CSV.exists():
        try:
            df = pd.read_csv(CORPUS_GLOSS_CSV)
            for _, row in df.iterrows():
                sent = str(row.get("Sentence", "")).strip()
                gloss = str(row.get("SIGN GLOSSES", "")).strip().upper()
                gloss = gloss.replace("CONGRATULATIIONS", "CONGRATULATIONS")
                gloss_clean = " ".join(tok.strip(".,;:?!'\"") for tok in gloss.split() if tok.strip())
                if gloss_clean and sent and gloss_clean not in mapping:
                    mapping[gloss_clean] = sent[0].upper() + sent[1:]
        except Exception:
            pass
    return mapping


GLOSS_TO_ENGLISH = _build_gloss_to_english()

app = FastAPI(title="SIGNIFY — Personalized Offline ISL Translator API", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Stateful Services & Cached Models
# ---------------------------------------------------------------------------
db = SignifyDatabase()
personalizer = PersonalizationManager(db)
tts_engine = OfflineTTSEngine()
asr_engine = OfflineASREngine()
sign_library = SignVideoLibrary(db)

_cache: Dict[str, Any] = {}


def _load_isolated(prefer_best: bool = True):
    candidates = (
        [
            ("isolated_v4", ISOLATED_V4_PATH),
            ("isolated_v3", ISOLATED_V3_PATH),
            ("isolated_v2", ISOLATED_V2_PATH),
            ("isolated_v1", ISOLATED_V1_PATH),
        ]
        if prefer_best
        else [("isolated_v1", ISOLATED_V1_PATH)]
    )
    for key, ckpt_path in candidates:
        if key in _cache:
            return _cache[key]
        if not ckpt_path.exists():
            continue
        try:
            ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
            vocab = ckpt.get("vocab") or json.loads(ISOLATED_VOCAB_PATH.read_text(encoding="utf-8"))
            arch = ckpt.get("architecture", "IsolatedSignClassifier")
            cls = IsolatedGeometricClassifier if arch == "IsolatedGeometricClassifier" else IsolatedSignClassifier
            m = cls(
                input_size=int(ckpt.get("input_size", 126)),
                hidden_size=int(ckpt.get("hidden_size", 320 if cls is IsolatedGeometricClassifier else 256)),
                num_classes=len(vocab),
            ).to(DEVICE)
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            scale_norm = bool(ckpt.get("feature_config", {}).get("scale_normalize", key in ("isolated_v2", "isolated_v3", "isolated_v4")))
            if "no_sign_id" in ckpt or "thresholds" in ckpt:
                _cache[f"{key}_meta"] = {
                    "no_sign_id": ckpt.get("no_sign_id"),
                    "thresholds": ckpt.get("thresholds", {}),
                }
            _cache[key] = (m, vocab, scale_norm, key)
            logger.info("Loaded %s (%s, %d classes, scale_norm=%s)", key, arch, len(vocab), scale_norm)
            return _cache[key]
        except Exception as e:
            logger.error("Failed loading %s: %s", key, e)
    return None, None, False, ""


def _load_alphabet():
    if "alphabet" in _cache:
        return _cache["alphabet"]
    if not ALPHABET_MODEL_PATH.exists():
        return None, None
    try:
        ckpt = torch.load(ALPHABET_MODEL_PATH, map_location=DEVICE, weights_only=False)
        vocab = ckpt.get("vocab") or json.loads(ALPHABET_VOCAB_PATH.read_text(encoding="utf-8"))
        m = IsolatedSignClassifier(
            input_size=int(ckpt.get("input_size", 126)),
            hidden_size=int(ckpt.get("hidden_size", 256)),
            num_classes=len(vocab),
        ).to(DEVICE)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        _cache["alphabet"] = (m, vocab)
        logger.info("Loaded alphabet classifier (%d classes)", len(vocab))
        return _cache["alphabet"]
    except Exception as e:
        logger.error("Failed loading alphabet classifier: %s", e)
        return None, None


def _load_fingerspelling():
    if "fingerspelling" in _cache:
        return _cache["fingerspelling"]
    if not FINGERSPELLING_MODEL_PATH.exists():
        return None, None
    try:
        ckpt = torch.load(FINGERSPELLING_MODEL_PATH, map_location=DEVICE, weights_only=False)
        vocab = ckpt.get("vocab") or json.loads(FINGERSPELLING_VOCAB_PATH.read_text(encoding="utf-8"))
        m = BiLSTMCTC(
            input_size=int(ckpt.get("input_size", 126)),
            hidden_size=int(ckpt.get("hidden_size", 192)),
            num_layers=int(ckpt.get("num_layers", 2)),
            num_classes=int(ckpt.get("num_classes", len(vocab) + 1)),
        ).to(DEVICE)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        _cache["fingerspelling"] = (m, vocab)
        logger.info("Loaded fingerspelling BiLSTM-CTC (%d letters)", len(vocab))
        return _cache["fingerspelling"]
    except Exception as e:
        logger.error("Failed loading fingerspelling model: %s", e)
        return None, None


def _load_continuous():
    for key, ckpt_path in [("continuous_v2", FRAME_V2_PATH), ("continuous_v1", FRAME_V1_PATH)]:
        if key in _cache:
            return _cache[key]
        if not ckpt_path.exists():
            continue
        try:
            ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
            vocab = ckpt.get("vocab") or json.loads(FRAME_VOCAB_PATH.read_text(encoding="utf-8"))
            arch = ckpt.get("architecture", "BiLSTMCTC")
            cls = BiLSTMCTCV2 if arch == "BiLSTMCTCV2" else BiLSTMCTC
            m = cls(
                input_size=int(ckpt.get("input_size", 126)),
                hidden_size=int(ckpt.get("hidden_size", 192 if cls is BiLSTMCTCV2 else 128)),
                num_layers=int(ckpt.get("num_layers", 2)),
                num_classes=int(ckpt.get("num_classes", len(vocab) + 1)),
            ).to(DEVICE)
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            _cache[key] = (m, vocab, key)
            logger.info("Loaded %s (%s, %d tokens)", key, arch, len(vocab))
            return _cache[key]
        except Exception as e:
            logger.error("Failed loading %s: %s", key, e)

    if LEGACY_CTC_MODEL_PATH.exists() and LEGACY_CTC_VOCAB_PATH.exists():
        if "continuous_legacy" in _cache:
            return _cache["continuous_legacy"]
        try:
            vocab = json.loads(LEGACY_CTC_VOCAB_PATH.read_text(encoding="utf-8"))
            state = torch.load(LEGACY_CTC_MODEL_PATH, map_location=DEVICE, weights_only=True)
            m = BiLSTMCTC(num_classes=len(vocab) + 1).to(DEVICE)
            m.load_state_dict(state)
            m.eval()
            _cache["continuous_legacy"] = (m, vocab, "continuous_legacy")
            return _cache["continuous_legacy"]
        except Exception as e:
            logger.error("Failed loading legacy CTC model: %s", e)
    return None, None, ""


@app.on_event("startup")
def startup_load():
    _load_isolated(prefer_best=True)
    _load_alphabet()
    _load_fingerspelling()
    _load_continuous()
    if not db.list_sign_videos(status="verified"):
        res = sign_library.index_local_corpus(validate_videos=True, clear_existing=True)
        logger.info("Indexed verified H.264 sign video library: %s", res)


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    frames: List[List[float]] = Field(min_length=1, max_length=600)
    min_confidence: Optional[float] = Field(default=None)
    task_mode: str = Field(default="auto", description="auto | alphabet | fingerspelling | isolated | continuous")
    profile_id: Optional[str] = None
    raw_hands: Optional[List[Any]] = None
    raw_handedness: Optional[List[Any]] = None


class PredictResponse(BaseModel):
    gloss_tokens: List[str]
    raw_tokens: Optional[List[str]] = Field(default_factory=list)
    text: str
    english_translation: Optional[str] = None
    note: str
    confidence: float
    token_confidences: List[float]
    latency_ms: Optional[float] = None
    motion_detected: bool = True
    model_used: Optional[str] = None
    uncertain: bool = False
    requires_confirmation: bool = False
    alternatives: List[Dict[str, Any]] = Field(default_factory=list)
    profile_id: Optional[str] = None
    adapter_version: int = 0
    recognition_state: str = "WAITING_FOR_SIGN"
    is_no_sign: bool = False
    candidate_label: Optional[str] = None
    candidate_confidence: Optional[float] = None


class ModelInfoResponse(BaseModel):
    vocabulary_size: int
    input_features: int
    model_type: str
    model_file_exists: bool
    training_history: Optional[dict] = None


class CreateProfileReq(BaseModel):
    display_name: str = Field(min_length=1, max_length=60)
    consent_accepted: bool = True
    preferred_task: str = "isolated"
    confidence_threshold: float = Field(default=0.38, ge=0.05, le=0.95)


class UpdateProfileReq(BaseModel):
    display_name: Optional[str] = None
    preferred_task: Optional[str] = None
    confidence_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    tts_rate: Optional[float] = Field(default=None, ge=0.5, le=2.0)


class FeedbackReq(BaseModel):
    profile_id: str
    task_type: str = "isolated"
    predicted_label: str = ""
    confirmed_label: str
    confidence: float = 0.0
    features: List[List[float]]
    session_id: str = "live"
    confirmed_by_user: bool = True


class RollbackReq(BaseModel):
    version_num: int = Field(ge=0)
    task_type: str = "isolated"


class TTSReq(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    rate_wpm: int = Field(default=175, ge=90, le=320)


class SpeechToSignReq(BaseModel):
    text: str = Field(min_length=1, max_length=500)


# ---------------------------------------------------------------------------
# Temporal Multi-Window Prediction Helper
# ---------------------------------------------------------------------------
def _temporal_multiwindow_predict(
    base_model: torch.nn.Module,
    arr_frames: np.ndarray,
    vocab: List[str],
    profile_id: Optional[str],
    task_type: str,
    threshold: float,
    no_sign_id: Optional[int] = None,
    tau_candidate: Optional[float] = None,
    margin_min: float = 0.04,
) -> Dict[str, Any]:
    """
    Smooth predictions across multiple overlapping temporal windows when T >= 6,
    explicitly respecting NO_SIGN class probability, dual thresholds
    (`tau_candidate` < `threshold`), and top-2 probability margin.
    """
    active_mask = np.abs(arr_frames).sum(axis=1) > 0.001
    valid_seq = arr_frames[active_mask] if np.any(active_mask) else arr_frames
    if len(valid_seq) < 6:
        windows = [valid_seq]
        weights = [1.0]
    else:
        windows = [
            valid_seq,
            valid_seq[len(valid_seq) // 3 :],
            valid_seq[-max(3, len(valid_seq) // 2) :],
        ]
        weights = [0.45, 0.30, 0.25]

    adapter = None
    adapter_meta = None
    if profile_id:
        adapter, adapter_meta = personalizer.load_active_adapter(
            profile_id=profile_id,
            task_type=task_type,
            input_dim=int(valid_seq.shape[-1]),
            num_classes=len(vocab),
            device=DEVICE,
        )

    blended_probs = torch.zeros(len(vocab), dtype=torch.float32, device=DEVICE)
    base_model.eval()
    with torch.no_grad():
        for w_seq, w in zip(windows, weights):
            xt = torch.from_numpy(w_seq).unsqueeze(0).to(DEVICE)
            logits = base_model(xt)
            if adapter is not None:
                pooled = xt.mean(dim=1)
                logits = logits + adapter(pooled)
            probs = F.softmax(logits, dim=-1)[0]
            blended_probs += w * probs

    cand_thresh = tau_candidate if tau_candidate is not None else max(0.24, threshold * 0.68)

    # Separate NO_SIGN vs genuine sign classes when no_sign_id is configured
    p_nosign = float(blended_probs[no_sign_id].item()) if (no_sign_id is not None and 0 <= no_sign_id < len(vocab)) else 0.0
    argmax_all_idx = int(torch.argmax(blended_probs).item())

    sign_probs = blended_probs.clone()
    if no_sign_id is not None and 0 <= no_sign_id < len(vocab):
        sign_probs[no_sign_id] = -1.0

    top_k = min(3, len(vocab) - (1 if no_sign_id is not None else 0))
    top_probs, top_idxs = torch.topk(sign_probs, k=max(1, top_k))
    best_sign_prob = float(top_probs[0].item())
    best_sign_idx = int(top_idxs[0].item())
    second_sign_prob = float(top_probs[1].item()) if len(top_probs) > 1 else 0.0
    best_sign_label = vocab[best_sign_idx] if 0 <= best_sign_idx < len(vocab) else "UNKNOWN"
    margin = best_sign_prob - second_sign_prob

    alternatives = [
        {"label": vocab[int(i.item())], "confidence": round(float(p.item()), 4)}
        for p, i in zip(top_probs, top_idxs)
        if 0 <= int(i.item()) < len(vocab) and float(p.item()) > 0.0
    ]

    is_no_sign = False
    candidate_label = None
    candidate_conf = None

    if no_sign_id is not None and (argmax_all_idx == no_sign_id or p_nosign >= best_sign_prob):
        is_no_sign = True
        uncertain = True
        rec_state = "SIGN_IN_PROGRESS" if p_nosign < 0.72 else "HAND_DETECTED"
        final_label = "NO_SIGN"
    elif best_sign_prob >= threshold and margin >= margin_min and best_sign_prob > p_nosign:
        uncertain = False
        rec_state = "SIGN_RECOGNIZED"
        final_label = best_sign_label
        candidate_label = best_sign_label
        candidate_conf = round(best_sign_prob, 4)
    elif best_sign_prob >= cand_thresh and best_sign_prob > p_nosign:
        uncertain = True
        rec_state = "PREDICTION_CANDIDATE"
        final_label = "UNKNOWN"
        candidate_label = best_sign_label
        candidate_conf = round(best_sign_prob, 4)
    else:
        uncertain = True
        rec_state = "LOW_CONFIDENCE"
        final_label = "UNKNOWN"
        candidate_label = best_sign_label if best_sign_prob >= 0.15 else None
        candidate_conf = round(best_sign_prob, 4)

    return {
        "label": final_label,
        "raw_best_label": "NO_SIGN" if is_no_sign else best_sign_label,
        "confidence": round(p_nosign if is_no_sign else best_sign_prob, 4),
        "sign_confidence": round(best_sign_prob, 4),
        "p_nosign": round(p_nosign, 4),
        "is_no_sign": is_no_sign,
        "recognition_state": rec_state,
        "candidate_label": candidate_label,
        "candidate_confidence": candidate_conf,
        "uncertain": uncertain,
        "requires_confirmation": uncertain and (not is_no_sign) and (best_sign_prob >= cand_thresh),
        "alternatives": alternatives,
        "used_adapter": adapter is not None,
        "adapter_version": adapter_meta["version_num"] if (adapter is not None and adapter_meta) else 0,
    }


# ---------------------------------------------------------------------------
# Health, Vocabulary & Model Info
# ---------------------------------------------------------------------------
@app.get("/health")
@app.get("/api/health")
def health():
    iso_m, iso_v, _, iso_key = _load_isolated(prefer_best=True)
    alpha_m, alpha_v = _load_alphabet()
    fs_m, fs_v = _load_fingerspelling()
    cont_m, cont_v, cont_key = _load_continuous()
    ready = any(m is not None for m in (iso_m, alpha_m, fs_m, cont_m))
    return {
        "status": "ok",
        "app": "SIGNIFY",
        "model_ready": ready,
        "vocabulary_size": len(iso_v) if iso_v else (len(cont_v) if cont_v else 0),
        "isolated_classes": len(iso_v) if iso_v else 0,
        "isolated_active_model": iso_key,
        "alphabet_classes": len(alpha_v) if alpha_v else 0,
        "fingerspelling_letters": len(fs_v) if fs_v else 0,
        "continuous_tokens": len(cont_v) if cont_v else 0,
        "continuous_active_model": cont_key,
        "device": str(DEVICE),
        "offline_tts": tts_engine.status(),
        "offline_asr": asr_engine.status(),
        "model_file_exists": ready,
        "vocab_file_exists": ready,
        "message": "SIGNIFY backend is running and healthy.",
    }


@app.get("/vocabulary")
@app.get("/api/vocabulary")
def api_vocabulary(task: str = "isolated"):
    if task == "alphabet":
        _, vocab = _load_alphabet()
    elif task == "fingerspelling":
        _, vocab = _load_fingerspelling()
    elif task == "continuous":
        _, vocab, _ = _load_continuous()
    else:
        _, vocab, _, _ = _load_isolated(prefer_best=True)
        if not vocab:
            _, vocab, _ = _load_continuous()
    if vocab is None:
        raise HTTPException(503, f"Vocabulary not available for task '{task}'.")
    clean_vocab = [v for v in vocab if v != "NO_SIGN"]
    return {"task": task, "vocabulary": clean_vocab, "size": len(clean_vocab)}


@app.get("/model-info", response_model=ModelInfoResponse)
@app.get("/api/model-info", response_model=ModelInfoResponse)
def api_model_info():
    training_history = None
    if TRAINING_HISTORY_PATH.exists():
        try:
            training_history = json.loads(TRAINING_HISTORY_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    _, iso_v, _, _ = _load_isolated(prefer_best=True)
    _, cont_v, _ = _load_continuous()
    vocab = iso_v or cont_v or []
    return ModelInfoResponse(
        vocabulary_size=len(vocab),
        input_features=126,
        model_type="SIGNIFY Multi-Task (Alphabet + Fingerspelling + Isolated v3 + Continuous BiLSTM-CTCV2)",
        model_file_exists=bool(vocab),
        training_history=training_history,
    )


@app.get("/api/models/registry")
def api_model_registry():
    registry = load_model_registry()
    db_models = db.list_models()
    return {"registry": registry, "db_models": db_models}


@app.get("/api/datasets/status")
def api_datasets_status():
    manifest_p = PROJECT_ROOT / "datasets" / "manifests" / "dataset_manifest.json"
    inspection_p = PROJECT_ROOT / "datasets" / "reports" / "dataset_inspection_report.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else []
    inspection = json.loads(inspection_p.read_text(encoding="utf-8")) if inspection_p.exists() else {}
    return {"manifest": manifest, "inspection_summary": inspection.get("datasets", {})}


@app.get("/api/system/offline-status")
def api_offline_status():
    return {
        "offline_ready": True,
        "base_models": {
            "alphabet": ALPHABET_MODEL_PATH.exists(),
            "fingerspelling": FINGERSPELLING_MODEL_PATH.exists(),
            "isolated_v4": ISOLATED_V4_PATH.exists(),
            "isolated_v3": ISOLATED_V3_PATH.exists(),
            "isolated_v2": ISOLATED_V2_PATH.exists(),
            "isolated_v1": ISOLATED_V1_PATH.exists(),
            "continuous_frame_v2": FRAME_V2_PATH.exists(),
            "continuous_frame_v1": FRAME_V1_PATH.exists(),
            "continuous_legacy": LEGACY_CTC_MODEL_PATH.exists(),
        },
        "database_path": str(db.db_path),
        "profiles_count": len(db.list_profiles()),
        "sign_videos_verified": len(db.list_sign_videos(status="verified")),
        "gloss_mappings_count": len(GLOSS_TO_ENGLISH),
        "offline_tts": tts_engine.status(),
        "offline_asr": asr_engine.status(),
    }


# ---------------------------------------------------------------------------
# Multi-Task Inference + Personalization + Recognition History
# ---------------------------------------------------------------------------
@app.post("/predict-sequence", response_model=PredictResponse)
@app.post("/api/predict", response_model=PredictResponse)
@app.post("/api/recognize", response_model=PredictResponse)
def predict_sequence(req: PredictRequest):
    t0 = time.perf_counter()

    if req.raw_hands is not None:
        vec = extract_hand_features(req.raw_hands, req.raw_handedness, scale_normalize=False)
        arr = np.expand_dims(vec, axis=0)
    else:
        arr = np.asarray(req.frames, dtype=np.float32)

    if arr.ndim != 2 or arr.shape[1] != 126:
        raise HTTPException(422, "Each frame must contain exactly 126 numeric features.")
    if not np.isfinite(arr).all():
        raise HTTPException(422, "Input contains NaN or infinite values.")

    mode = (req.task_mode or "auto").lower()
    quality = assess_sequence_quality(arr, task_mode=mode)
    if not quality["valid"]:
        latency = round((time.perf_counter() - t0) * 1000, 2)
        q_reason = quality["reason"]
        rec_state = "WAITING_FOR_SIGN" if q_reason == "NO_HAND" else (
            "HAND_DETECTED" if q_reason in ("TOO_SHORT", "STATIC_RESTING") else "LOW_CONFIDENCE"
        )
        return PredictResponse(
            gloss_tokens=[],
            raw_tokens=[],
            text="",
            note=quality["message"],
            confidence=0.0,
            token_confidences=[],
            latency_ms=latency,
            motion_detected=q_reason not in ("NO_HAND", "STATIC_RESTING"),
            uncertain=True,
            is_no_sign=True,
            recognition_state=rec_state,
            profile_id=req.profile_id,
        )

    profile = db.get_profile(req.profile_id) if req.profile_id else None
    threshold = req.min_confidence if req.min_confidence is not None else (
        float(profile["confidence_threshold"]) if profile else 0.35
    )

    # 1. Static Alphabet Mode (Model A)
    if mode == "alphabet":
        alpha_m, alpha_v = _load_alphabet()
        if alpha_m is None or alpha_v is None:
            raise HTTPException(503, "Alphabet classifier not trained yet.")
        scaled = scale_normalize_wrist_relative_126(arr)
        res = _temporal_multiwindow_predict(alpha_m, scaled, alpha_v, req.profile_id, "alphabet", threshold)
        latency = round((time.perf_counter() - t0) * 1000, 2)
        toks = [] if res["uncertain"] else [res["label"]]
        if not res["uncertain"] and req.profile_id:
            db.add_recognition_history(req.profile_id, "alphabet", res["label"], "", res["confidence"], "alphabet_v1")
        return PredictResponse(
            gloss_tokens=toks,
            raw_tokens=[res["raw_best_label"]],
            text=res["raw_best_label"] if not res["uncertain"] else "",
            english_translation=None,
            note=f"Alphabet letter: {res['raw_best_label']} ({res['confidence']*100:.1f}%)"
            if not res["uncertain"]
            else f"Uncertain letter ({res['raw_best_label']}, {res['confidence']*100:.1f}% < {threshold*100:.0f}%). Confirm or adjust.",
            confidence=res["confidence"],
            token_confidences=[res["confidence"]],
            latency_ms=latency,
            motion_detected=True,
            model_used="alphabet_v1",
            uncertain=res["uncertain"],
            requires_confirmation=res["requires_confirmation"],
            alternatives=res["alternatives"],
            profile_id=req.profile_id,
            adapter_version=res["adapter_version"],
            recognition_state=res["recognition_state"],
            is_no_sign=False,
            candidate_label=res["candidate_label"],
            candidate_confidence=res["candidate_confidence"],
        )

    # 2. Continuous Fingerspelling Mode (Model B)
    if mode == "fingerspelling":
        fs_m, fs_v = _load_fingerspelling()
        if fs_m is None or fs_v is None:
            raise HTTPException(503, "Fingerspelling model not trained yet.")
        scaled = scale_normalize_wrist_relative_126(arr)
        x_t = torch.from_numpy(scaled).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = fs_m(x_t)
            probs = F.softmax(logits, dim=-1)
            frame_ids = logits.argmax(-1)[0].cpu().tolist()
        raw_letters = ctc_greedy_decode(frame_ids, fs_v)
        confs = [float(probs[0, t, idx].item()) for t, idx in enumerate(frame_ids) if idx != 0]
        avg_conf = round(float(np.mean(confs)), 4) if confs else 0.0
        word = "".join(raw_letters)
        uncertain = (not word) or (avg_conf < threshold)
        latency = round((time.perf_counter() - t0) * 1000, 2)
        if not uncertain and req.profile_id:
            db.add_recognition_history(req.profile_id, "fingerspelling", word, word.capitalize(), avg_conf, "fingerspelling_v1")
        return PredictResponse(
            gloss_tokens=[] if uncertain else [word],
            raw_tokens=raw_letters,
            text=word if not uncertain else "",
            english_translation=word.capitalize() if (word and not uncertain) else None,
            note=f"Fingerspelled word: {word}" if not uncertain else "Uncertain fingerspelling sequence. Hold clearer gestures.",
            confidence=avg_conf,
            token_confidences=[avg_conf] if word else [],
            latency_ms=latency,
            motion_detected=True,
            model_used="fingerspelling_v1",
            uncertain=uncertain,
            requires_confirmation=bool(word and uncertain),
            profile_id=req.profile_id,
            recognition_state="SIGN_RECOGNIZED" if not uncertain else ("LOW_CONFIDENCE" if word else "HAND_DETECTED"),
            is_no_sign=(not bool(word)),
        )

    # 3. Isolated ISL Sign Mode (Model C v4 No-Sign Gated + Temporal Smoothing + Personal Adapter)
    if mode in ("isolated", "auto"):
        iso_m, iso_v, use_scale, iso_key = _load_isolated(prefer_best=True)
        if iso_m is not None and iso_v is not None:
            meta = _cache.get(f"{iso_key}_meta", {})
            no_sign_id = meta.get("no_sign_id")
            ckpt_thresh = meta.get("thresholds", {})
            eff_thresh = max(threshold, float(ckpt_thresh.get("tau_final", 0.35))) if req.min_confidence is None else threshold
            tau_cand = float(ckpt_thresh.get("tau_candidate", max(0.24, eff_thresh * 0.68)))
            marg_min = float(ckpt_thresh.get("margin_min", 0.04))

            arr_in = scale_normalize_wrist_relative_126(arr) if use_scale else arr
            res = _temporal_multiwindow_predict(
                iso_m,
                arr_in,
                iso_v,
                req.profile_id,
                "isolated",
                eff_thresh,
                no_sign_id=no_sign_id,
                tau_candidate=tau_cand,
                margin_min=marg_min,
            )
            if mode == "isolated" or (not res["uncertain"]):
                latency = round((time.perf_counter() - t0) * 1000, 2)
                pred = res["label"]
                raw_best = res["raw_best_label"]
                is_accepted = (not res["uncertain"]) and (not res["is_no_sign"])
                eng = GLOSS_TO_ENGLISH.get(pred, pred.replace("_", " ").capitalize() + ".") if is_accepted else None
                if is_accepted and req.profile_id:
                    db.add_recognition_history(req.profile_id, "isolated", pred, eng or "", res["confidence"], iso_key)
                note_msg = (
                    f"Recognized isolated sign: {pred} ({res['confidence']*100:.1f}%)"
                    if is_accepted
                    else (
                        "Waiting for hand sign..."
                        if res["is_no_sign"]
                        else (
                            f"Candidate sign: {res['candidate_label']} ({(res['candidate_confidence'] or 0)*100:.1f}%) — hold steady to confirm."
                            if res["recognition_state"] == "PREDICTION_CANDIDATE"
                            else "LOW CONFIDENCE – PLEASE TRY AGAIN"
                        )
                    )
                )
                return PredictResponse(
                    gloss_tokens=[pred] if is_accepted else [],
                    raw_tokens=[] if res["is_no_sign"] else [raw_best],
                    text=pred if is_accepted else "",
                    english_translation=eng,
                    note=note_msg,
                    confidence=0.0 if res["is_no_sign"] else res["sign_confidence"],
                    token_confidences=[res["sign_confidence"]] if is_accepted else [],
                    latency_ms=latency,
                    motion_detected=True,
                    model_used=iso_key,
                    uncertain=not is_accepted,
                    requires_confirmation=res["requires_confirmation"],
                    alternatives=res["alternatives"],
                    profile_id=req.profile_id,
                    adapter_version=res["adapter_version"],
                    recognition_state=res["recognition_state"],
                    is_no_sign=res["is_no_sign"],
                    candidate_label=res["candidate_label"],
                    candidate_confidence=res["candidate_confidence"],
                )

    # 4. Continuous ISL Sentence Recognition Mode (Model D v2 -> v1 -> legacy)
    cont_m, cont_v, cont_key = _load_continuous()
    if cont_m is None or cont_v is None:
        raise HTTPException(503, "No trained continuous ISL model found.")

    x = torch.from_numpy(arr).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = cont_m(x)
        probs = F.softmax(logits, dim=-1)
        frame_ids = logits.argmax(-1)[0].cpu().tolist()

    raw_tokens = ctc_greedy_decode(frame_ids, cont_v)
    token_confidences: List[float] = []
    prev = None
    for t, idx in enumerate(frame_ids):
        idx = int(idx)
        if idx != prev and idx != 0 and 1 <= idx <= len(cont_v):
            token_confidences.append(round(float(probs[0, t, idx].item()), 4))
        prev = idx

    ctc_thresh = min(threshold, 0.25) if mode == "auto" else min(threshold, 0.30)
    accepted_tokens = [tok for tok, c in zip(raw_tokens, token_confidences) if c >= ctc_thresh]
    accepted_confs = [c for c in token_confidences if c >= ctc_thresh]
    overall_conf = round(float(np.mean(accepted_confs)), 4) if accepted_confs else (
        round(float(np.mean(token_confidences)), 4) if token_confidences else 0.0
    )
    uncertain = len(accepted_tokens) == 0
    raw_text = " ".join(accepted_tokens)
    eng = GLOSS_TO_ENGLISH.get(raw_text) if raw_text else None
    if not uncertain and req.profile_id:
        db.add_recognition_history(req.profile_id, "continuous", raw_text, eng or "", overall_conf, cont_key)
    latency = round((time.perf_counter() - t0) * 1000, 2)

    return PredictResponse(
        gloss_tokens=accepted_tokens,
        raw_tokens=raw_tokens,
        text=raw_text,
        english_translation=eng,
        note=(
            f"Continuous glosses decoded ({len(accepted_tokens)} tokens)."
            if not uncertain
            else "Uncertain continuous sequence. Perform full gesture cleanly or use Isolated / Alphabet mode."
        ),
        confidence=overall_conf,
        token_confidences=accepted_confs,
        latency_ms=latency,
        motion_detected=True,
        model_used=cont_key,
        uncertain=uncertain,
        requires_confirmation=bool(raw_tokens and uncertain),
        profile_id=req.profile_id,
        recognition_state="SIGN_RECOGNIZED" if not uncertain else ("LOW_CONFIDENCE" if raw_tokens else "HAND_DETECTED"),
        is_no_sign=(not bool(raw_tokens)),
    )


# ---------------------------------------------------------------------------
# User Profiles, History, Personalized Vocab & Adapter Versioning
# ---------------------------------------------------------------------------
@app.get("/api/profiles")
def list_profiles():
    return {"profiles": db.list_profiles()}


@app.post("/api/profiles")
def create_profile(req: CreateProfileReq):
    try:
        profile = db.create_profile(
            display_name=req.display_name,
            consent_accepted=req.consent_accepted,
            preferred_task=req.preferred_task,
            confidence_threshold=req.confidence_threshold,
        )
        return {"profile": profile}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.put("/api/profiles/{profile_id}")
def update_profile(profile_id: str, req: UpdateProfileReq):
    updated = db.update_profile_preferences(
        profile_id,
        preferred_task=req.preferred_task,
        confidence_threshold=req.confidence_threshold,
        tts_rate=req.tts_rate,
        display_name=req.display_name,
    )
    if not updated:
        raise HTTPException(404, f"Profile '{profile_id}' not found.")
    return {"profile": updated}


@app.delete("/api/profiles/{profile_id}")
def delete_profile(profile_id: str):
    if not db.delete_profile(profile_id):
        raise HTTPException(404, f"Profile '{profile_id}' not found.")
    return {"deleted": True, "profile_id": profile_id}


@app.post("/api/profiles/{profile_id}/reset")
def reset_profile(profile_id: str):
    if not db.reset_profile_personalization(profile_id):
        raise HTTPException(404, f"Profile '{profile_id}' not found.")
    return {"reset": True, "profile_id": profile_id}


@app.get("/api/profiles/{profile_id}/export")
def export_profile(profile_id: str):
    data = db.export_profile(profile_id)
    if not data:
        raise HTTPException(404, f"Profile '{profile_id}' not found.")
    return data


@app.get("/api/profiles/{profile_id}/history")
def get_profile_history(profile_id: str, limit: int = 30):
    if not db.get_profile(profile_id):
        raise HTTPException(404, f"Profile '{profile_id}' not found.")
    return {"profile_id": profile_id, "history": db.get_recognition_history(profile_id, limit=limit)}


@app.get("/api/profiles/{profile_id}/vocabulary")
def get_profile_vocabulary(profile_id: str):
    if not db.get_profile(profile_id):
        raise HTTPException(404, f"Profile '{profile_id}' not found.")
    return {"profile_id": profile_id, "personalized_vocabulary": db.get_personalized_vocabulary(profile_id)}


@app.post("/api/personalize/feedback")
def submit_verified_feedback(req: FeedbackReq):
    if not req.confirmed_by_user:
        raise HTTPException(400, "Only explicitly confirmed or corrected examples may be saved for personalization.")
    try:
        ex_id = db.add_verified_example(
            profile_id=req.profile_id,
            task_type=req.task_type,
            confirmed_label=req.confirmed_label,
            features=req.features,
            predicted_label=req.predicted_label,
            confidence=req.confidence,
            session_id=req.session_id,
            confirmed_by_user=True,
        )
        total = len(db.get_verified_examples(req.profile_id, task_type=req.task_type, include_features=False))
        return {"example_id": ex_id, "verified_count": total, "status": "saved"}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/personalize/{profile_id}/examples")
def get_profile_examples(profile_id: str, task_type: Optional[str] = None):
    if not db.get_profile(profile_id):
        raise HTTPException(404, f"Profile '{profile_id}' not found.")
    examples = db.get_verified_examples(profile_id, task_type=task_type, include_features=False)
    return {"profile_id": profile_id, "examples": examples, "count": len(examples)}


@app.post("/api/personalize/{profile_id}/train")
def train_personal_adapter(profile_id: str, task_type: str = "isolated"):
    if not db.get_profile(profile_id):
        raise HTTPException(404, f"Profile '{profile_id}' not found.")

    if task_type == "alphabet":
        base_m, base_v = _load_alphabet()
        use_scale = True
    else:
        base_m, base_v, use_scale, _ = _load_isolated(prefer_best=True)
        task_type = "isolated"

    if base_m is None or base_v is None:
        raise HTTPException(503, f"Base model for '{task_type}' is not available.")

    gen_val = None
    if task_type == "isolated" and (BACKEND_DIR / "data" / "isolated_signs_v1.npz").exists():
        d = np.load(BACKEND_DIR / "data" / "isolated_signs_v1.npz")
        val_mask = d["splits"].astype(str) == "val"
        feats = d["features"][val_mask].astype(np.float32)
        if use_scale:
            feats = scale_normalize_wrist_relative_126(feats)
        gen_val = (feats[:64], d["labels"][val_mask][:64].astype(np.int64))

    return personalizer.train_and_validate_adapter(
        profile_id=profile_id,
        base_model=base_m,
        vocab=base_v,
        task_type=task_type,
        general_val_data=gen_val,
        device=DEVICE,
    )


@app.get("/api/personalize/{profile_id}/versions")
def list_personal_versions(profile_id: str, task_type: Optional[str] = None):
    if not db.get_profile(profile_id):
        raise HTTPException(404, f"Profile '{profile_id}' not found.")
    return {"profile_id": profile_id, "versions": db.list_adapter_versions(profile_id, task_type=task_type)}


@app.post("/api/personalize/{profile_id}/rollback")
def rollback_personal_adapter(profile_id: str, req: RollbackReq):
    if not db.get_profile(profile_id):
        raise HTTPException(404, f"Profile '{profile_id}' not found.")
    ok = db.set_active_adapter_version(profile_id, req.version_num, task_type=req.task_type)
    if not ok:
        raise HTTPException(404, f"Version {req.version_num} not found for profile '{profile_id}'.")
    return {"rolled_back": True, "profile_id": profile_id, "active_adapter_version": req.version_num}


# ---------------------------------------------------------------------------
# Offline Text-to-Speech (TTS)
# ---------------------------------------------------------------------------
@app.get("/api/tts/status")
def tts_status():
    return tts_engine.status()


@app.post("/api/tts")
def synthesize_speech(req: TTSReq):
    try:
        wav_path = tts_engine.synthesize_to_wav(req.text, rate_wpm=req.rate_wpm)
        wav_bytes = wav_path.read_bytes()
        return Response(content=wav_bytes, media_type="audio/wav")
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(503, f"Offline TTS error: {e}")


# ---------------------------------------------------------------------------
# Offline Speech-to-Sign (Vosk ASR + Verified H.264 Sign Video Library)
# ---------------------------------------------------------------------------
@app.get("/api/asr/status")
def asr_status():
    return asr_engine.status()


@app.post("/api/speech-to-sign")
def speech_to_sign(req: SpeechToSignReq):
    return sign_library.lookup(req.text)


@app.post("/api/asr/transcribe")
async def transcribe_and_match_audio(file: UploadFile = File(...)):
    wav_bytes = await file.read()
    if not wav_bytes or len(wav_bytes) < 64:
        raise HTTPException(400, "Empty or invalid audio recording uploaded.")
    try:
        asr_res = asr_engine.transcribe_wav_bytes(wav_bytes)
    except ValueError as e:
        raise HTTPException(422, f"Unsupported WAV audio format: {e}")
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        logger.error("ASR transcription failed: %s", e, exc_info=True)
        raise HTTPException(500, f"Offline ASR error: {e}")

    # Never match or fabricate a sign video when ASR produced empty text!
    if asr_res.get("status") != "ok" or not asr_res.get("text"):
        return {
            "asr": asr_res,
            "sign_match": None,
            "success": False,
        }

    match_res = sign_library.lookup(asr_res["text"])
    return {
        "asr": asr_res,
        "sign_match": match_res,
        "success": True,
    }


@app.get("/api/videos")
def list_sign_videos(query: Optional[str] = None):
    clips = db.list_sign_videos(status="verified")
    if not clips:
        sign_library.index_local_corpus(validate_videos=True, clear_existing=True)
        clips = db.list_sign_videos(status="verified")
    if query:
        q = query.strip().lower()
        clips = [c for c in clips if q in c["normalized_phrase"] or q in c["gloss_label"].lower()]
    return {"clips": clips, "count": len(clips)}


@app.get("/api/videos/{clip_id}")
def stream_sign_video(clip_id: int):
    clips = db.list_sign_videos(status=None)
    match = next((c for c in clips if c["clip_id"] == clip_id), None)
    if not match:
        raise HTTPException(404, f"Sign video clip {clip_id} not found.")
    path = BACKEND_DIR / match["relative_path"]
    if not path.is_file():
        raise HTTPException(404, f"Video file missing on disk: {match['video_filename']}")
    is_safe, codec, _, _, _ = inspect_video_clip(path)
    if not is_safe:
        raise HTTPException(422, f"Video codec '{codec}' is not browser-playable; use verified H.264 clip.")
    return FileResponse(
        path,
        media_type="video/mp4",
        headers={"Accept-Ranges": "bytes", "Cache-Control": "public, max-age=3600"},
    )


@app.get("/api/gestures")
def list_gestures(query: Optional[str] = None):
    glib = sign_library._get_gesture_lib()
    data = glib.load()
    gestures = list(data.get("gestures", {}).values())
    if query:
        q = query.strip().lower()
        gestures = [
            g for g in gestures
            if q in g["isl_gloss"].lower() or q in g["english_meaning"].lower() or any(q in a for a in g.get("aliases", []))
        ]
    summary = [
        {
            "gesture_id": g["gesture_id"],
            "isl_gloss": g["isl_gloss"],
            "english_meaning": g["english_meaning"],
            "source": g["source"],
            "verification_status": g["verification_status"],
            "duration_ms": g["duration_ms"],
            "two_handed": g["two_handed"],
            "facial_expression": g["facial_expression"],
            "keyframe_count": len(g["keyframes"]),
        }
        for g in gestures
    ]
    return {"total_gestures": data.get("total_gestures", len(summary)), "gestures": summary}


@app.get("/api/gestures/{token}")
def get_gesture(token: str):
    glib = sign_library._get_gesture_lib()
    g = glib.lookup_gesture(token)
    if not g:
        raise HTTPException(404, f"No verified ISL stick-figure gesture found for '{token}'.")
    return g


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
