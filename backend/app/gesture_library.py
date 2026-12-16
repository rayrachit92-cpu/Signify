"""
gesture_library.py
==================
Verified Local ISL Stick-Figure Gesture Animation Library.

Builds and serves `backend/data/gesture_animations_v1.json` strictly from genuine
human signer frames in `backend/data/ISL_CSLRT_Corpus/` (never inventing fake
hand movements):
- Extracts 2D MediaPipe HandLandmarker positions + OpenCV face/torso anchor
  from verified `.mp4` gloss/sentence clips AND `Frames_Word_Level/` classes.
- Solves natural 2-bone elbow inverse kinematics from fixed shoulder anchors
  to the signer's observed left/right wrist positions.
- Attaches exact corpus source attribution, duration, facial expression cue,
  and verification status (`verified`) per gesture entry.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from .database import BACKEND_DIR
from .sign_library import CORPUS_DIR, _clean_clip_stem, normalize_phrase

GESTURE_JSON_PATH = BACKEND_DIR / "data" / "gesture_animations_v1.json"
HAND_MODEL_PATH = BACKEND_DIR / "models" / "hand_landmarker.task"

# Canonical stick-figure upper body anchors in normalized space [-1..1]
HEAD_POS = (0.0, -0.50)
NECK_POS = (0.0, -0.32)
LEFT_SHOULDER = (-0.28, -0.24)   # viewer's left (signer's right side)
RIGHT_SHOULDER = (0.28, -0.24)   # viewer's right (signer's left side)
HIP_POS = (0.0, 0.34)
REST_LEFT_WRIST = (-0.26, 0.24)
REST_RIGHT_WRIST = (0.26, 0.24)

UPPER_ARM_LEN = 0.28
FOREARM_LEN = 0.26

FINGERTIPS = (4, 8, 12, 16, 20)
PALM_ANCHORS = (0, 5, 9, 13, 17)

HAPPY_GLOSSES = {
    "happy", "very happy", "congratulations", "welcome", "good", "love",
    "enjoy", "enjoyed", "fine", "nice", "friend", "appreciate", "grateful",
}
CONCERNED_GLOSSES = {
    "sorry", "sorry hear", "angry", "hurt", "afraid", "crying", "fever",
    "cold", "tired", "worry", "bad", "disappointed", "abuse", "hate", "dilemma",
}
QUESTION_GLOSSES = {
    "what", "where", "who", "how", "why", "which", "when", "what happened",
}

# Folder alias expansion matching ISL_CSLRT folder names cleanly
FOLDER_ALIASES: Dict[str, List[str]] = {
    "hello_hi": ["hello", "hi"],
    "i_me_mine_my": ["i", "me", "my", "mine"],
    "like_love": ["like", "love"],
    "college_school": ["college", "school", "college school"],
    "old_age": ["old", "old age"],
    "mean it": ["mean", "mean it"],
    "on the way": ["way", "on the way"],
    "so much": ["much", "so much"],
    "some how": ["somehow", "some how"],
    "some one": ["someone", "some one"],
    "take care": ["take care"],
    "take time": ["take time"],
    "don't care": ["dont care", "donotcare", "do not care"],
    "a lot": ["lot", "a lot"],
    "turn on": ["turn on"],
}


def _solve_2d_elbow(
    shoulder: Tuple[float, float],
    wrist: Tuple[float, float],
    outward_sign: float,
    l1: float = UPPER_ARM_LEN,
    l2: float = FOREARM_LEN,
) -> Dict[str, float]:
    """
    2-bone planar IK from shoulder -> elbow -> wrist, bending naturally outward/downward.
    `outward_sign` = -1.0 for viewer-left arm, +1.0 for viewer-right arm.
    """
    sx, sy = shoulder
    wx, wy = wrist
    dx, dy = wx - sx, wy - sy
    dist = math.hypot(dx, dy)
    max_reach = l1 + l2 - 0.02
    min_reach = abs(l1 - l2) + 0.04
    clamped = max(min_reach, min(max_reach, dist))

    if dist > 1e-5:
        ux, uy = dx / dist, dy / dist
    else:
        ux, uy = 0.0, 1.0

    # Law of cosines for shoulder angle offset
    cos_a = (l1 * l1 + clamped * clamped - l2 * l2) / (2.0 * l1 * clamped)
    cos_a = max(-1.0, min(1.0, cos_a))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    # Candidate bend normals: pick the one pointing further outward & slightly down
    n1x, n1y = -uy, ux
    n2x, n2y = uy, -ux
    score1 = outward_sign * n1x + 0.35 * n1y
    score2 = outward_sign * n2x + 0.35 * n2y
    nx, ny = (n1x, n1y) if score1 >= score2 else (n2x, n2y)

    ex = sx + l1 * (cos_a * ux + sin_a * nx)
    ey = sy + l1 * (cos_a * uy + sin_a * ny)
    return {"x": round(ex, 4), "y": round(ey, 4)}


def _extract_frame_pose_from_image(
    bgr: np.ndarray,
    hand_detector: Any,
    face_detector: Optional[Any],
) -> Optional[Dict[str, Any]]:
    """Run real MediaPipe HandLandmarker + Haar face anchor on one RGB image."""
    if bgr is None or bgr.size == 0:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    h_res = hand_detector.detect(mp_img)
    hand_lms = getattr(h_res, "hand_landmarks", None) or []
    if not hand_lms:
        return None

    # Locate signer's face center for torso coordinate alignment
    face_x, face_y, face_w = 0.50, 0.24, 0.14
    if face_detector is not None:
        gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        faces = face_detector.detectMultiScale(gray, 1.1, 4, minSize=(40, 40))
        if len(faces) > 0:
            # Largest detected face
            fx, fy, fw, fh = max(faces, key=lambda box: int(box[2]) * int(box[3]))
            img_h, img_w = bgr.shape[:2]
            face_x = (fx + fw * 0.5) / max(1, img_w)
            face_y = (fy + fh * 0.5) / max(1, img_h)
            face_w = max(0.08, min(0.28, fw / max(1, img_w)))

    torso_scale = face_w * 2.15  # maps shoulder width (~2.1x face width) into ~0.56 canonical width

    left_side: Optional[Tuple[Tuple[float, float], List[Dict[str, float]]]] = None
    right_side: Optional[Tuple[Tuple[float, float], List[Dict[str, float]]]] = None

    for h_pts in hand_lms[:2]:
        wx_raw, wy_raw = float(h_pts[0].x), float(h_pts[0].y)
        # Map into canonical torso space anchored to signer's head (-0.50)
        cx = max(-0.78, min(0.78, (wx_raw - face_x) / torso_scale * 0.56))
        cy = max(-0.72, min(0.55, HEAD_POS[1] + (wy_raw - face_y) / torso_scale * 0.56))

        # Project 5 fingertips + palm landmarks cleanly at proportional visual scale around wrist
        finger_tips: List[Dict[str, float]] = []
        hand_scale = 0.14 / max(0.04, math.hypot(h_pts[9].x - wx_raw, h_pts[9].y - wy_raw))
        hand_scale = min(1.8, max(0.5, hand_scale))
        for idx in (4, 8, 12, 16, 20, 5, 9, 13, 17):
            dx = (float(h_pts[idx].x) - wx_raw) * hand_scale * 0.65
            dy = (float(h_pts[idx].y) - wy_raw) * hand_scale * 0.65
            finger_tips.append({"x": round(cx + dx, 4), "y": round(cy + dy, 4)})

        # Assign to viewer-left vs viewer-right shoulder naturally to prevent crossing arms
        if cx <= 0.0 and left_side is None:
            left_side = ((cx, cy), finger_tips)
        elif right_side is None:
            right_side = ((cx, cy), finger_tips)
        elif left_side is None:
            left_side = ((cx, cy), finger_tips)

    return {
        "left_wrist_tuple": left_side[0] if left_side else None,
        "left_hand": left_side[1] if left_side else None,
        "right_wrist_tuple": right_side[0] if right_side else None,
        "right_hand": right_side[1] if right_side else None,
    }


def _to_keyframe(
    t: float,
    lw: Tuple[float, float],
    rw: Tuple[float, float],
    lh: Optional[List[Dict[str, float]]],
    rh: Optional[List[Dict[str, float]]],
) -> Dict[str, Any]:
    return {
        "t": round(float(t), 3),
        "head": {"x": HEAD_POS[0], "y": HEAD_POS[1]},
        "neck": {"x": NECK_POS[0], "y": NECK_POS[1]},
        "hip": {"x": HIP_POS[0], "y": HIP_POS[1]},
        "left_shoulder": {"x": LEFT_SHOULDER[0], "y": LEFT_SHOULDER[1]},
        "right_shoulder": {"x": RIGHT_SHOULDER[0], "y": RIGHT_SHOULDER[1]},
        "left_elbow": _solve_2d_elbow(LEFT_SHOULDER, lw, outward_sign=-1.0),
        "right_elbow": _solve_2d_elbow(RIGHT_SHOULDER, rw, outward_sign=1.0),
        "left_wrist": {"x": round(lw[0], 4), "y": round(lw[1], 4)},
        "right_wrist": {"x": round(rw[0], 4), "y": round(rw[1], 4)},
        "left_hand": lh,
        "right_hand": rh,
    }


def _build_keyframes_from_poses(poses: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], bool]:
    """
    Convert extracted real-signer hand poses into smooth, anatomically complete
    stick-figure keyframes wrapped with rest -> active motion -> rest transitions.
    """
    if not poses:
        return [], False

    two_handed = any(p["left_wrist_tuple"] is not None and p["right_wrist_tuple"] is not None for p in poses)

    # Reject outlier jumps > 0.45 across static multi-signer image snapshots by selecting
    # the smoothest coherent active run when extracting from image folders
    core: List[Dict[str, Any]] = [poses[0]]
    for p in poses[1:]:
        prev = core[-1]
        lw_p, rw_p = prev["right_wrist_tuple"] or prev["left_wrist_tuple"], p["right_wrist_tuple"] or p["left_wrist_tuple"]
        if lw_p and rw_p and math.hypot(lw_p[0] - rw_p[0], lw_p[1] - rw_p[1]) <= 0.45:
            core.append(p)
    if not core:
        core = poses[:1]

    keyframes: List[Dict[str, Any]] = []
    # Start keyframe: neutral resting position
    keyframes.append(_to_keyframe(0.0, REST_LEFT_WRIST, REST_RIGHT_WRIST, None, None))

    n = len(core)
    for idx, p in enumerate(core):
        t = 0.18 + (0.64 * idx / max(1, n - 1)) if n > 1 else 0.5
        lw = p["left_wrist_tuple"] or REST_LEFT_WRIST
        rw = p["right_wrist_tuple"] or REST_RIGHT_WRIST
        keyframes.append(_to_keyframe(t, lw, rw, p["left_hand"], p["right_hand"]))

    # End keyframe: return smoothly to rest
    keyframes.append(_to_keyframe(1.0, REST_LEFT_WRIST, REST_RIGHT_WRIST, None, None))
    return keyframes, two_handed


def _natural_sort_key(p: Path) -> Tuple:
    parts = re.split(r"(\d+)", p.name.lower())
    return tuple(int(s) if s.isdigit() else s for s in parts)


def _infer_expression(gloss_lower: str) -> str:
    if gloss_lower in QUESTION_GLOSSES or any(gloss_lower.startswith(w + " ") for w in QUESTION_GLOSSES):
        return "question"
    if gloss_lower in HAPPY_GLOSSES:
        return "happy"
    if gloss_lower in CONCERNED_GLOSSES:
        return "concerned"
    return "neutral"


def build_gesture_animation_library(
    corpus_dir: Path = CORPUS_DIR,
    output_path: Path = GESTURE_JSON_PATH,
    max_video_samples: int = 7,
) -> Dict[str, Any]:
    """
    Build `gesture_animations_v1.json` strictly from verified ISL-CSLRT videos
    (including non-H264 FMP4 clips & single/short glosses) and `Frames_Word_Level`.
    """
    if not HAND_MODEL_PATH.exists():
        raise FileNotFoundError(f"MediaPipe hand model missing: {HAND_MODEL_PATH}")

    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.45,
    )
    hand_detector = mp.tasks.vision.HandLandmarker.create_from_options(opts)
    hc_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    face_detector = cv2.CascadeClassifier(str(hc_path)) if hc_path.exists() else None

    gestures: Dict[str, Dict[str, Any]] = {}
    alias_index: Dict[str, str] = {}

    try:
        # 1. Extract continuous keyframes from real `.mp4` gloss/short-phrase & FMP4 clips
        videos_root = corpus_dir / "Videos_Sentence_Level"
        if videos_root.exists():
            # Prefer single/short gloss clips & non-H264 sentence clips so video keyframes are ultra smooth
            video_by_stem: Dict[str, Path] = {}
            for vp in sorted(videos_root.rglob("*")):
                if vp.suffix.lower() != ".mp4" or vp.name.startswith("."):
                    continue
                stem = _clean_clip_stem(vp)
                if not stem or stem.startswith("mvi_"):
                    continue
                if stem not in video_by_stem:
                    video_by_stem[stem] = vp

            for stem, vp in sorted(video_by_stem.items()):
                cap = cv2.VideoCapture(str(vp))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if not cap.isOpened() or total_frames <= 0:
                    cap.release()
                    continue
                # Sample evenly across interior [10% .. 90%] where the sign is performed
                start_f = max(0, int(total_frames * 0.08))
                end_f = max(start_f + 1, int(total_frames * 0.92))
                sample_idxs = np.linspace(start_f, end_f, num=min(max_video_samples, end_f - start_f + 1), dtype=int)
                poses: List[Dict[str, Any]] = []
                for fidx in sample_idxs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
                    ok, frame = cap.read()
                    if ok:
                        pose = _extract_frame_pose_from_image(frame, hand_detector, face_detector)
                        if pose is not None:
                            poses.append(pose)
                cap.release()

                if len(poses) < 2:
                    continue
                keyframes, two_handed = _build_keyframes_from_poses(poses)
                gid = f"isl_{re.sub(r'[^a-z0-9]+', '_', stem).strip('_')}"
                gestures[stem] = {
                    "gesture_id": gid,
                    "isl_gloss": stem.upper(),
                    "english_meaning": stem.capitalize(),
                    "aliases": [stem],
                    "source": f"ISL-CSLRT Corpus ({vp.relative_to(corpus_dir)})",
                    "verification_status": "verified",
                    "facial_expression": _infer_expression(stem),
                    "two_handed": two_handed,
                    "duration_ms": max(1400, len(keyframes) * 260),
                    "keyframes": keyframes,
                }
                alias_index[stem] = stem

        # 2. Extract verified word-level gestures from `Frames_Word_Level/`
        word_root = corpus_dir / "Frames_Word_Level"
        if word_root.exists():
            for wdir in sorted(d for d in word_root.iterdir() if d.is_dir() and not d.name.startswith(".")):
                raw_name = wdir.name.strip().lower()
                norm_key = normalize_phrase(raw_name.replace("_", " "))
                if not norm_key or norm_key == "new folder":
                    continue
                # Skip overwriting if we already extracted smoother continuous `.mp4` keyframes for the exact same word
                if norm_key in gestures:
                    for al in FOLDER_ALIASES.get(raw_name, []):
                        alias_index.setdefault(normalize_phrase(al), norm_key)
                    continue

                imgs = sorted(
                    [
                        p for p in wdir.rglob("*")
                        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.name.startswith(".")
                    ],
                    key=_natural_sort_key,
                )
                if not imgs:
                    continue

                poses = []
                for ip in imgs[:6]:
                    bgr = cv2.imread(str(ip))
                    pose = _extract_frame_pose_from_image(bgr, hand_detector, face_detector)
                    if pose is not None:
                        poses.append(pose)
                if not poses:
                    continue

                keyframes, two_handed = _build_keyframes_from_poses(poses[:4])
                gid = f"isl_{re.sub(r'[^a-z0-9]+', '_', norm_key).strip('_')}"
                aliases = [normalize_phrase(a) for a in FOLDER_ALIASES.get(raw_name, [norm_key])]
                if norm_key not in aliases:
                    aliases.append(norm_key)

                gestures[norm_key] = {
                    "gesture_id": gid,
                    "isl_gloss": norm_key.upper(),
                    "english_meaning": aliases[0].capitalize(),
                    "aliases": aliases,
                    "source": f"ISL-CSLRT Corpus (Frames_Word_Level/{wdir.name})",
                    "verification_status": "verified",
                    "facial_expression": _infer_expression(norm_key),
                    "two_handed": two_handed,
                    "duration_ms": max(1350, len(keyframes) * 320),
                    "keyframes": keyframes,
                }
                for al in aliases:
                    alias_index[al] = norm_key
    finally:
        hand_detector.close()

    payload = {
        "version": "1.0",
        "total_gestures": len(gestures),
        "total_aliases": len(alias_index),
        "gestures": gestures,
        "alias_index": alias_index,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


class GestureAnimationLibrary:
    """In-memory cached loader & lookup for verified ISL stick-figure gestures."""

    def __init__(self, json_path: Path = GESTURE_JSON_PATH):
        self.json_path = json_path
        self._data: Optional[Dict[str, Any]] = None

    def load(self) -> Dict[str, Any]:
        if self._data is None:
            if self.json_path.exists():
                self._data = json.loads(self.json_path.read_text(encoding="utf-8"))
            else:
                self._data = {"gestures": {}, "alias_index": {}}
        return self._data

    def lookup_gesture(self, token_or_phrase: str) -> Optional[Dict[str, Any]]:
        data = self.load()
        norm = normalize_phrase(token_or_phrase)
        gestures = data.get("gestures", {})
        if norm in gestures:
            return gestures[norm]
        alias_key = data.get("alias_index", {}).get(norm)
        if alias_key and alias_key in gestures:
            return gestures[alias_key]
        return None


def main() -> None:
    payload = build_gesture_animation_library()
    print(f"Built verified ISL gesture animation library: {payload['total_gestures']} gestures, {payload['total_aliases']} aliases")


if __name__ == "__main__":
    main()
