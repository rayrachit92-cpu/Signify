"""
speech_asr.py
=============
Offline Automatic Speech Recognition (ASR) Engine for SIGNIFY.

Uses Vosk (`vosk-model-small-en-in-0.4`, Apache-2.0, Indian English) stored locally
under `backend/models/asr/` so speech-to-text runs completely without internet access.

Improvements:
- Collects BOTH intermediate `AcceptWaveform()` segments (`rec.Result()`) AND `rec.FinalResult()`
  so pauses inside long multi-sentence recordings are never dropped.
- Removes DC offset, normalizes quiet microphone recordings safely, and detects silent/too-short audio.
- Collapses immediate duplicate filler words cleanly, computes average word confidence,
  and formats readable sentences with proper capitalization & punctuation.
"""

from __future__ import annotations

import io
import json
import re
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
ASR_DIR = BACKEND_DIR / "models" / "asr"
DEFAULT_VOSK_MODEL_DIR = ASR_DIR / "vosk-model-small-en-in-0.4"

QUESTION_STARTERS = {
    "are", "can", "could", "did", "do", "does", "have", "how",
    "is", "may", "should", "what", "when", "where", "which", "who", "whom", "why", "will", "would",
}


def format_asr_segments(segments: List[str]) -> str:
    """Clean, deduplicate immediate repeated tokens, and format readable sentences."""
    formatted: List[str] = []
    for seg in segments:
        tokens = seg.strip().split()
        if not tokens:
            continue
        deduped: List[str] = []
        for tok in tokens:
            if not deduped or tok.lower() != deduped[-1].lower():
                deduped.append(tok)
        sent = " ".join(deduped).strip()
        if not sent:
            continue
        sent = re.sub(r"\bi\b", "I", sent)
        sent = re.sub(r"\bim\b", "I'm", sent, flags=re.IGNORECASE)
        sent = sent[0].upper() + sent[1:]
        first_word = deduped[0].lower()
        second_word = deduped[1].lower() if len(deduped) > 1 else ""
        is_q = first_word in QUESTION_STARTERS or (first_word in {"hi", "hello", "hey", "please"} and second_word in QUESTION_STARTERS)
        punct = "?" if is_q else "."
        if sent[-1] not in ".?!":
            sent += punct
        formatted.append(sent)
    return " ".join(formatted).strip()


class OfflineASREngine:
    def __init__(self, model_dir: Optional[Path] = None):
        self.model_dir = Path(model_dir) if model_dir else self._find_model_dir()
        self._model = None

    @staticmethod
    def _find_model_dir() -> Path:
        if DEFAULT_VOSK_MODEL_DIR.exists():
            return DEFAULT_VOSK_MODEL_DIR
        if ASR_DIR.exists():
            for d in sorted(ASR_DIR.iterdir()):
                if d.is_dir() and d.name.startswith("vosk-model"):
                    return d
        return DEFAULT_VOSK_MODEL_DIR

    def status(self) -> Dict[str, Any]:
        exists = self.model_dir.exists() and (self.model_dir / "conf").exists()
        try:
            import vosk  # noqa: F401
            vosk_installed = True
        except ImportError:
            vosk_installed = False
        return {
            "offline_asr_ready": bool(exists and vosk_installed),
            "engine": "vosk",
            "vosk_installed": vosk_installed,
            "model_dir": str(self.model_dir),
            "model_name": self.model_dir.name,
            "model_exists": exists,
            "language": "en-IN (Indian English)",
            "licence": "Apache-2.0",
        }

    def _load_model(self):
        if self._model is not None:
            return self._model
        import vosk

        vosk.SetLogLevel(-1)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Offline Vosk ASR model not found at {self.model_dir}")
        self._model = vosk.Model(str(self.model_dir))
        return self._model

    @staticmethod
    def _wav_bytes_to_16k_pcm(wav_bytes: bytes) -> Tuple[bytes, Dict[str, float]]:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())

        if sampwidth == 2:
            audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
        elif sampwidth == 1:
            audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) * 256.0
        elif sampwidth == 4:
            audio = (np.frombuffer(frames, dtype=np.int32).astype(np.float32)) / 65536.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

        if n_channels > 1:
            audio = audio.reshape(-1, n_channels).mean(axis=1)

        orig_len = len(audio)
        duration_sec = orig_len / float(max(framerate, 1))

        if orig_len == 0:
            return b"", {"duration_sec": 0.0, "rms": 0.0, "peak": 0.0, "sample_rate": 16000}

        # Remove DC offset
        audio = audio - np.mean(audio)

        # Gentle noise gate + gain normalization for quiet laptop microphones
        rms_raw = float(np.sqrt(np.mean(audio ** 2)))
        peak_raw = float(np.max(np.abs(audio)))
        if 30.0 < peak_raw < 12000.0:
            gain = min(12.0, 18000.0 / peak_raw)
            audio = audio * gain

        if framerate != 16000:
            target_len = max(1, int(round(len(audio) * 16000.0 / framerate)))
            x_old = np.linspace(0, 1, num=len(audio), endpoint=False)
            x_new = np.linspace(0, 1, num=target_len, endpoint=False)
            audio = np.interp(x_new, x_old, audio)

        pcm16 = np.clip(np.round(audio), -32768, 32767).astype(np.int16)
        stats = {
            "duration_sec": round(duration_sec, 2),
            "rms": round(rms_raw / 32768.0, 5),
            "peak": round(peak_raw / 32768.0, 5),
            "sample_rate": 16000,
        }
        return pcm16.tobytes(), stats

    def transcribe_wav_bytes(self, wav_bytes: bytes) -> Dict[str, Any]:
        """Transcribe WAV audio bytes completely offline, preserving multi-pause segments."""
        import vosk

        model = self._load_model()
        pcm_bytes, audio_stats = self._wav_bytes_to_16k_pcm(wav_bytes)

        if audio_stats["duration_sec"] < 0.15 or len(pcm_bytes) == 0:
            return {
                "text": "",
                "raw_text": "",
                "words": [],
                "confidence": 0.0,
                "status": "empty_audio",
                "message": "Recording was too short. Hold and speak clearly for at least 1 second.",
                "audio_stats": audio_stats,
                "engine": "vosk-offline",
                "model": self.model_dir.name,
            }

        if audio_stats["peak"] < 0.002:
            return {
                "text": "",
                "raw_text": "",
                "words": [],
                "confidence": 0.0,
                "status": "silent_audio",
                "message": "Microphone audio was silent. Check microphone permissions and input level.",
                "audio_stats": audio_stats,
                "engine": "vosk-offline",
                "model": self.model_dir.name,
            }

        rec = vosk.KaldiRecognizer(model, 16000)
        rec.SetWords(True)

        segment_texts: List[str] = []
        all_words: List[Dict[str, Any]] = []

        # Append 0.25s silence tail so Vosk flushes the final word reliably
        silence_tail = np.zeros(4000, dtype=np.int16).tobytes()
        padded_pcm = pcm_bytes + silence_tail

        chunk_size = 4000
        for i in range(0, len(padded_pcm), chunk_size):
            chunk = padded_pcm[i : i + chunk_size]
            if rec.AcceptWaveform(chunk):
                res = json.loads(rec.Result())
                seg = str(res.get("text", "")).strip()
                if seg:
                    segment_texts.append(seg)
                    all_words.extend(res.get("result", []))

        final_res = json.loads(rec.FinalResult())
        final_seg = str(final_res.get("text", "")).strip()
        if final_seg:
            segment_texts.append(final_seg)
            all_words.extend(final_res.get("result", []))

        raw_text = " ".join(segment_texts).strip()
        formatted_text = format_asr_segments(segment_texts)
        confs = [float(w.get("conf", 0.0)) for w in all_words if "conf" in w]
        avg_conf = round(float(np.mean(confs)), 4) if confs else (1.0 if formatted_text else 0.0)

        if not formatted_text:
            return {
                "text": "",
                "raw_text": "",
                "words": [],
                "confidence": 0.0,
                "status": "no_speech_detected",
                "message": "No recognizable English speech detected in the recording. Please speak clearly closer to the mic.",
                "audio_stats": audio_stats,
                "engine": "vosk-offline",
                "model": self.model_dir.name,
            }

        return {
            "text": formatted_text,
            "raw_text": raw_text,
            "words": all_words,
            "confidence": avg_conf,
            "uncertain": avg_conf < 0.65,
            "status": "ok",
            "message": "Transcription complete.",
            "audio_stats": audio_stats,
            "engine": "vosk-offline",
            "model": self.model_dir.name,
        }
