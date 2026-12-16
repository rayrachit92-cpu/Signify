"""
cv_pipeline.py
==============
Unified Computer Vision & Landmark Feature Extraction Pipeline for SIGNIFY.

Guarantees identical preprocessing across offline dataset preparation, training,
evaluation, personalization, and real-time FastAPI inference.

Supports:
- `hand_126_v1`: 126 features (Left 0..62, Right 63..125, wrist-relative XYZ,
  zero-padded missing hands). Strictly preserves compatibility with existing
  v1 datasets and checkpoints (`frame_sequences_v1.npz`, `isolated_sign_model_v1.pt`).
- `hand_126_scaled_v2`: 126 features with palm-span scale normalization.
- `holistic_210_v1`: 210 features = Hands (126) + Upper Pose (36) + Key Face (48)
  for models trained with full non-manual cues.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# 12 Upper-body Pose indices (MediaPipe Pose 33-point topology)
POSE_UPPER_INDICES = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23]  # 12 * 3 = 36
# 16 Key Face expression/mouth/brow indices (MediaPipe 468/478-point Face Mesh)
FACE_KEY_INDICES = [1, 13, 14, 61, 291, 70, 105, 107, 300, 334, 336, 33, 133, 362, 263, 152]  # 16 * 3 = 48


@dataclass(frozen=True)
class FeatureConfig:
    name: str
    feature_dim: int
    hand_dim: int
    pose_dim: int
    face_dim: int
    wrist_relative: bool = True
    scale_normalize: bool = False
    canonical_handedness: bool = True
    version: str = "1.0"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


FEATURE_CONFIGS: Dict[str, FeatureConfig] = {
    "hand_126_v1": FeatureConfig(
        name="hand_126_v1",
        feature_dim=126,
        hand_dim=126,
        pose_dim=0,
        face_dim=0,
        wrist_relative=True,
        scale_normalize=False,
        canonical_handedness=True,
        version="1.0",
    ),
    "hand_126_scaled_v2": FeatureConfig(
        name="hand_126_scaled_v2",
        feature_dim=126,
        hand_dim=126,
        pose_dim=0,
        face_dim=0,
        wrist_relative=True,
        scale_normalize=True,
        canonical_handedness=True,
        version="2.0",
    ),
    "holistic_210_v1": FeatureConfig(
        name="holistic_210_v1",
        feature_dim=210,
        hand_dim=126,
        pose_dim=36,
        face_dim=48,
        wrist_relative=True,
        scale_normalize=True,
        canonical_handedness=True,
        version="1.0",
    ),
}


def get_feature_config(name: str = "hand_126_v1") -> FeatureConfig:
    if name not in FEATURE_CONFIGS:
        raise ValueError(f"Unknown feature config '{name}'. Available: {list(FEATURE_CONFIGS.keys())}")
    return FEATURE_CONFIGS[name]


def _get_pt_xyz(pt: Any) -> Tuple[float, float, float]:
    if isinstance(pt, dict):
        return float(pt.get("x", 0.0)), float(pt.get("y", 0.0)), float(pt.get("z", 0.0))
    if isinstance(pt, (list, tuple)):
        return float(pt[0]), float(pt[1]), float(pt[2] if len(pt) > 2 else 0.0)
    return float(pt.x), float(pt.y), float(pt.z)


def _handedness_label(handedness_entry: Any) -> Optional[str]:
    if not handedness_entry:
        return None
    first = handedness_entry[0] if isinstance(handedness_entry, (list, tuple)) else handedness_entry
    if isinstance(first, dict):
        return first.get("categoryName") or first.get("category_name") or first.get("displayName")
    return getattr(first, "category_name", None) or getattr(first, "display_name", None)


def _normalize_single_hand(hand: Sequence[Any], scale_normalize: bool = False) -> np.ndarray:
    """Convert 21 hand landmarks into 63 wrist-relative float32 values."""
    vec = np.zeros(63, dtype=np.float32)
    if not hand or len(hand) < 21:
        return vec

    wx, wy, wz = _get_pt_xyz(hand[0])
    scale = 1.0
    if scale_normalize:
        # Palm span from wrist (0) to middle finger MCP (9)
        mx, my, mz = _get_pt_xyz(hand[9])
        palm_len = float(np.sqrt((mx - wx) ** 2 + (my - wy) ** 2 + (mz - wz) ** 2))
        scale = max(palm_len, 1e-4)

    for i in range(21):
        px, py, pz = _get_pt_xyz(hand[i])
        vec[i * 3] = (px - wx) / scale
        vec[i * 3 + 1] = (py - wy) / scale
        vec[i * 3 + 2] = (pz - wz) / scale
    return vec


def extract_hand_features(
    hand_landmarks: Optional[Sequence[Sequence[Any]]],
    handedness: Optional[Sequence[Any]] = None,
    scale_normalize: bool = False,
) -> np.ndarray:
    """
    Canonical 126-d hand feature vector:
      - Slot 0 [0..62]: Left hand
      - Slot 1 [63..125]: Right hand
      - Zero-padded when either or both hands are missing.
    """
    out = np.zeros(126, dtype=np.float32)
    if not hand_landmarks:
        return out

    left_hand = None
    right_hand = None
    unassigned = []

    for idx, hand in enumerate(hand_landmarks):
        label = _handedness_label(handedness[idx]) if handedness and idx < len(handedness) else None
        if label == "Left" and left_hand is None:
            left_hand = hand
        elif label == "Right" and right_hand is None:
            right_hand = hand
        else:
            unassigned.append(hand)

    if left_hand is None and unassigned:
        left_hand = unassigned.pop(0)
    if right_hand is None and unassigned:
        right_hand = unassigned.pop(0)

    if left_hand is not None:
        out[0:63] = _normalize_single_hand(left_hand, scale_normalize=scale_normalize)
    if right_hand is not None:
        out[63:126] = _normalize_single_hand(right_hand, scale_normalize=scale_normalize)
    return out


def extract_pose_features(pose_landmarks: Optional[Sequence[Any]]) -> np.ndarray:
    """Extract 36 shoulder-normalized upper-body pose features (12 landmarks * 3)."""
    out = np.zeros(36, dtype=np.float32)
    if not pose_landmarks or len(pose_landmarks) < 24:
        return out

    ls = _get_pt_xyz(pose_landmarks[11])
    rs = _get_pt_xyz(pose_landmarks[12])
    cx = 0.5 * (ls[0] + rs[0])
    cy = 0.5 * (ls[1] + rs[1])
    cz = 0.5 * (ls[2] + rs[2])
    shoulder_width = max(float(np.sqrt((ls[0] - rs[0]) ** 2 + (ls[1] - rs[1]) ** 2)), 1e-4)

    for i, idx in enumerate(POSE_UPPER_INDICES):
        px, py, pz = _get_pt_xyz(pose_landmarks[idx])
        out[i * 3] = (px - cx) / shoulder_width
        out[i * 3 + 1] = (py - cy) / shoulder_width
        out[i * 3 + 2] = (pz - cz) / shoulder_width
    return out


def extract_face_features(face_landmarks: Optional[Sequence[Any]]) -> np.ndarray:
    """Extract 48 nose-centered, face-scale-normalized key facial landmarks."""
    out = np.zeros(48, dtype=np.float32)
    if not face_landmarks or len(face_landmarks) <= max(FACE_KEY_INDICES):
        return out

    nose = _get_pt_xyz(face_landmarks[1])
    chin = _get_pt_xyz(face_landmarks[152])
    face_scale = max(float(np.sqrt((nose[0] - chin[0]) ** 2 + (nose[1] - chin[1]) ** 2)), 1e-4)

    for i, idx in enumerate(FACE_KEY_INDICES):
        px, py, pz = _get_pt_xyz(face_landmarks[idx])
        out[i * 3] = (px - nose[0]) / face_scale
        out[i * 3 + 1] = (py - nose[1]) / face_scale
        out[i * 3 + 2] = (pz - nose[2]) / face_scale
    return out


def extract_from_mediapipe_results(
    hand_result: Any,
    pose_result: Any = None,
    face_result: Any = None,
    config_name: str = "hand_126_v1",
) -> Tuple[np.ndarray, int]:
    """
    Unified MediaPipe extractor returning (feature_vector, hands_detected_count).
    """
    cfg = get_feature_config(config_name)
    hand_lms = getattr(hand_result, "hand_landmarks", None) if hand_result else None
    handed = getattr(hand_result, "handedness", None) if hand_result else None
    hands_count = len(hand_lms) if hand_lms else 0

    hand_vec = extract_hand_features(hand_lms, handed, scale_normalize=cfg.scale_normalize)
    if cfg.feature_dim == 126:
        return hand_vec, hands_count

    pose_lms = None
    if pose_result and getattr(pose_result, "pose_landmarks", None):
        pose_lms = pose_result.pose_landmarks[0]
    face_lms = None
    if face_result and getattr(face_result, "face_landmarks", None):
        face_lms = face_result.face_landmarks[0]

    pose_vec = extract_pose_features(pose_lms)
    face_vec = extract_face_features(face_lms)
    return np.concatenate([hand_vec, pose_vec, face_vec]).astype(np.float32), hands_count


def count_active_hand_frames(seq: np.ndarray, threshold: float = 0.02) -> int:
    """Count how many frames in (T, D) contain non-zero hand landmarks."""
    if seq.ndim != 2 or seq.shape[0] == 0:
        return 0
    return int(np.sum(np.abs(seq[:, : min(126, seq.shape[1])]).sum(axis=1) > threshold))


def compute_motion_energy(seq: np.ndarray) -> float:
    """Mean per-step L1 displacement across valid hand landmarks."""
    if seq.ndim != 2 or seq.shape[0] < 2:
        return 0.0
    hand_slice = seq[:, : min(126, seq.shape[1])]
    diffs = np.abs(hand_slice[1:] - hand_slice[:-1]).sum(axis=1)
    return float(np.mean(diffs))


def assess_sequence_quality(seq: np.ndarray, task_mode: str = "isolated") -> Dict[str, Any]:
    """
    Validate hand presence, landmark completeness, temporal duration, anatomical
    span, and motion stability before running sign classification.

    Returns a dict with:
      - valid (bool)
      - reason (str): OK | NO_HAND | INCOMPLETE_HAND | TOO_SHORT | STATIC_RESTING | ERRATIC_NOISE
      - active_frames (int)
      - active_ratio (float)
      - completeness_ratio (float)
      - scaled_motion (float)
      - span (float)
      - message (str)
    """
    if seq.ndim != 2 or seq.shape[0] == 0:
        return {
            "valid": False,
            "reason": "NO_HAND",
            "active_frames": 0,
            "active_ratio": 0.0,
            "completeness_ratio": 0.0,
            "scaled_motion": 0.0,
            "span": 0.0,
            "message": "Waiting for hand sign...",
        }

    t_len = int(seq.shape[0])
    hand_slice = seq[:, : min(126, seq.shape[1])].astype(np.float32)
    frame_l1 = np.abs(hand_slice).sum(axis=1)
    active_mask = frame_l1 > 0.02
    active_frames = int(np.sum(active_mask))
    active_ratio = active_frames / max(1, t_len)

    if active_frames == 0 or (t_len > 1 and active_frames < max(3, int(t_len * 0.35))):
        return {
            "valid": False,
            "reason": "NO_HAND",
            "active_frames": active_frames,
            "active_ratio": round(active_ratio, 3),
            "completeness_ratio": 0.0,
            "scaled_motion": 0.0,
            "span": 0.0,
            "message": "Waiting for hand sign...",
        }

    # Require minimum temporal window for multi-frame tasks
    mode = (task_mode or "isolated").lower()
    if mode in ("continuous", "fingerspelling", "isolated") and t_len < 6:
        return {
            "valid": False,
            "reason": "TOO_SHORT",
            "active_frames": active_frames,
            "active_ratio": round(active_ratio, 3),
            "completeness_ratio": 1.0,
            "scaled_motion": 0.0,
            "span": 0.0,
            "message": "Gesture too short — hold or complete the sign clearly.",
        }

    # Check landmark completeness & geometric span on active frames
    act_frames = hand_slice[active_mask]
    comp_ratios: List[float] = []
    spans: List[float] = []
    for f in act_frames:
        best_comp = 0.0
        best_span = 0.0
        for off in (0, 63):
            h = f[off : off + 63].reshape(21, 3)
            if np.abs(h).sum() > 0.02:
                # 20 non-wrist landmarks (indices 1..20)
                non_wrist = np.linalg.norm(h[1:], axis=1) > 1e-4
                comp = float(non_wrist.sum()) / 20.0
                tip_norms = np.linalg.norm(h[[4, 8, 12, 16, 20]], axis=1)
                span_val = float(np.mean(tip_norms))
                best_comp = max(best_comp, comp)
                best_span = max(best_span, span_val)
        comp_ratios.append(best_comp)
        spans.append(best_span)

    mean_comp = float(np.mean(comp_ratios)) if comp_ratios else 0.0
    mean_span = float(np.mean(spans)) if spans else 0.0

    if mean_comp < 0.65:
        return {
            "valid": False,
            "reason": "INCOMPLETE_HAND",
            "active_frames": active_frames,
            "active_ratio": round(active_ratio, 3),
            "completeness_ratio": round(mean_comp, 3),
            "scaled_motion": 0.0,
            "span": round(mean_span, 4),
            "message": "Partial or occluded hand landmarks detected — keep full hand visible.",
        }

    if mean_span < 0.022:
        return {
            "valid": False,
            "reason": "INCOMPLETE_HAND",
            "active_frames": active_frames,
            "active_ratio": round(active_ratio, 3),
            "completeness_ratio": round(mean_comp, 3),
            "scaled_motion": 0.0,
            "span": round(mean_span, 4),
            "message": "Hand detection unstable or too small — move closer to camera.",
        }

    # Compute scale-invariant per-step motion energy on active segment
    scaled = act_frames.copy()
    for off, mcp_off in ((0, 27), (63, 90)):
        sub = scaled[:, off : off + 63]
        act_h = np.abs(sub).sum(axis=1) > 1e-4
        if np.any(act_h):
            mcp = scaled[act_h, mcp_off : mcp_off + 3]
            denom = np.maximum(np.linalg.norm(mcp, axis=1, keepdims=True), 1e-4)
            scaled[act_h, off : off + 63] = sub[act_h] / denom

    scaled_motion = 0.0
    max_step_jump = 0.0
    if len(scaled) >= 2:
        step_l1 = np.abs(scaled[1:] - scaled[:-1]).mean(axis=1)
        scaled_motion = float(np.mean(step_l1))
        max_step_jump = float(np.max(step_l1))

    # Static resting check (for continuous/fingerspelling motion matters heavily;
    # for isolated/alphabet static signs can be held steady, though dead-identical frozen
    # vectors with zero camera jitter can indicate frozen input).
    if len(scaled) >= 6 and mode in ("continuous", "fingerspelling") and scaled_motion < 0.008:
        return {
            "valid": False,
            "reason": "STATIC_RESTING",
            "active_frames": active_frames,
            "active_ratio": round(active_ratio, 3),
            "completeness_ratio": round(mean_comp, 3),
            "scaled_motion": round(scaled_motion, 4),
            "span": round(mean_span, 4),
            "message": "Hand appears motionless — perform the sign clearly.",
        }

    if len(scaled) >= 4 and max_step_jump > 3.2:
        return {
            "valid": False,
            "reason": "ERRATIC_NOISE",
            "active_frames": active_frames,
            "active_ratio": round(active_ratio, 3),
            "completeness_ratio": round(mean_comp, 3),
            "scaled_motion": round(scaled_motion, 4),
            "span": round(mean_span, 4),
            "message": "Random or unstable hand movement detected — hold steady and try again.",
        }

    return {
        "valid": True,
        "reason": "OK",
        "active_frames": active_frames,
        "active_ratio": round(active_ratio, 3),
        "completeness_ratio": round(mean_comp, 3),
        "scaled_motion": round(scaled_motion, 4),
        "span": round(mean_span, 4),
        "message": "Valid hand sequence.",
    }


def pad_or_truncate_sequence(seq: np.ndarray, max_len: int) -> Tuple[np.ndarray, int]:
    """Pad (T, D) with zeros or uniformly subsample to max_len; returns (padded, valid_len)."""
    if seq.ndim != 2:
        raise ValueError(f"Expected 2D sequence (T, D), got {seq.shape}")
    t, d = seq.shape
    if t == 0:
        return np.zeros((max_len, d), dtype=np.float32), 0
    if t <= max_len:
        out = np.zeros((max_len, d), dtype=np.float32)
        out[:t] = seq.astype(np.float32)
        return out, t
    indices = np.linspace(0, t - 1, num=max_len, dtype=int)
    return seq[indices].astype(np.float32), max_len


class MediaPipeExtractor:
    """Reusable MediaPipe Tasks Hand (+ optional Pose/Face) detector wrapper."""

    def __init__(
        self,
        hand_model_path: Path,
        config_name: str = "hand_126_v1",
        pose_model_path: Optional[Path] = None,
        face_model_path: Optional[Path] = None,
        min_hand_detection_confidence: float = 0.5,
    ):
        import mediapipe as mp

        self.mp = mp
        self.config_name = config_name
        self.cfg = get_feature_config(config_name)
        if not hand_model_path.exists():
            raise FileNotFoundError(f"HandLandmarker model not found: {hand_model_path}")

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(hand_model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=min_hand_detection_confidence,
        )
        self.hand_detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.pose_detector = None
        self.face_detector = None

        if self.cfg.pose_dim > 0 and pose_model_path and pose_model_path.exists():
            p_opts = mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_model_path)),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
            )
            self.pose_detector = mp.tasks.vision.PoseLandmarker.create_from_options(p_opts)

        if self.cfg.face_dim > 0 and face_model_path and face_model_path.exists():
            f_opts = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(face_model_path)),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
            )
            self.face_detector = mp.tasks.vision.FaceLandmarker.create_from_options(f_opts)

    def extract_bgr(self, bgr_frame: np.ndarray) -> Tuple[np.ndarray, int]:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        h_res = self.hand_detector.detect(mp_img)
        p_res = self.pose_detector.detect(mp_img) if self.pose_detector else None
        f_res = self.face_detector.detect(mp_img) if self.face_detector else None
        return extract_from_mediapipe_results(h_res, p_res, f_res, config_name=self.config_name)

    def extract_image_file(self, image_path: Path, pad_small_fallback: bool = False) -> Tuple[Optional[np.ndarray], int]:
        img = cv2.imread(str(image_path))
        if img is None or img.size == 0:
            return None, 0
        vec, h_cnt = self.extract_bgr(img)
        if h_cnt == 0 and pad_small_fallback and min(img.shape[:2]) < 220:
            pad = max(40, int(max(img.shape[:2]) * 0.6))
            bordered = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            resized = cv2.resize(bordered, (256, 256))
            vec, h_cnt = self.extract_bgr(resized)
        return vec, h_cnt

    def extract_video_file(self, video_path: Path, max_frames: int = 120, frame_stride: int = 1) -> Tuple[np.ndarray, int]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return np.empty((0, self.cfg.feature_dim), dtype=np.float32), 0
        feats: List[np.ndarray] = []
        hand_frames = 0
        idx = 0
        try:
            while len(feats) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % max(1, frame_stride) == 0:
                    vec, h_cnt = self.extract_bgr(frame)
                    feats.append(vec)
                    if h_cnt > 0:
                        hand_frames += 1
                idx += 1
        finally:
            cap.release()
        if not feats:
            return np.empty((0, self.cfg.feature_dim), dtype=np.float32), 0
        return np.vstack(feats).astype(np.float32), hand_frames

    def close(self) -> None:
        for det in (self.hand_detector, self.pose_detector, self.face_detector):
            if det is not None:
                try:
                    det.close()
                except Exception:
                    pass

    def __enter__(self) -> "MediaPipeExtractor":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
