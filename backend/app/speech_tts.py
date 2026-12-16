"""
speech_tts.py
=============
Offline Text-to-Speech (TTS) Engine for SIGNIFY.

Generates local WAV audio files completely offline without relying on cloud APIs
or browser-only speechSynthesis.
- On macOS: uses built-in `/usr/bin/say` with `--file-format=WAVE --data-format=LEI16@22050`.
- On Linux/Windows: uses `pyttsx3` or `espeak-ng`/`espeak` if installed.
"""

from __future__ import annotations

import hashlib
import platform
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Dict, Optional

BACKEND_DIR = Path(__file__).resolve().parents[1]
TTS_CACHE_DIR = BACKEND_DIR / "data" / "tts_cache"


def _is_valid_nonempty_wav(path: Path) -> bool:
    if not path.exists() or path.stat().st_size <= 44:
        return False
    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getnframes() > 0 and wf.getframerate() > 0
    except Exception:
        return False


class OfflineTTSEngine:
    def __init__(self, cache_dir: Path = TTS_CACHE_DIR):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.backend_name = self._detect_backend()

    def _detect_backend(self) -> str:
        if platform.system() == "Darwin" and shutil.which("say"):
            return "macos_say"
        if shutil.which("espeak-ng"):
            return "espeak-ng"
        if shutil.which("espeak"):
            return "espeak"
        try:
            import pyttsx3  # noqa: F401
            return "pyttsx3"
        except ImportError:
            return "unavailable"

    def status(self) -> Dict[str, object]:
        return {
            "offline_tts_ready": self.backend_name != "unavailable",
            "engine": self.backend_name,
            "platform": platform.system(),
            "cache_dir": str(self.cache_dir),
        }

    def synthesize_to_wav(
        self,
        text: str,
        rate_wpm: int = 175,
        voice: Optional[str] = None,
    ) -> Path:
        """Synthesize `text` offline into a WAV file and return its Path."""
        clean = " ".join(str(text or "").strip().split())
        if not clean:
            raise ValueError("Cannot synthesize empty text.")
        if self.backend_name == "unavailable":
            raise RuntimeError("No offline TTS backend installed (say, espeak-ng, espeak, or pyttsx3).")

        key = hashlib.sha256(f"{self.backend_name}|{rate_wpm}|{voice or ''}|{clean}".encode("utf-8")).hexdigest()[:16]
        wav_path = self.cache_dir / f"tts_{key}.wav"
        if _is_valid_nonempty_wav(wav_path):
            return wav_path
        if wav_path.exists():
            wav_path.unlink(missing_ok=True)

        if self.backend_name == "macos_say":
            cmd = [
                "say",
                "-r",
                str(max(90, min(320, int(rate_wpm)))),
                "--file-format=WAVE",
                "--data-format=LEI16@22050",
                "-o",
                str(wav_path),
            ]
            if voice:
                cmd.extend(["-v", voice])
            cmd.append(clean)
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            if res.returncode != 0 or not _is_valid_nonempty_wav(wav_path):
                wav_path.unlink(missing_ok=True)
                raise RuntimeError(f"macOS say failed or produced empty audio: {res.stderr.strip()}")
            return wav_path

        if self.backend_name in ("espeak-ng", "espeak"):
            res = subprocess.run(
                [self.backend_name, "-s", str(rate_wpm), "-w", str(wav_path), clean],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if res.returncode != 0 or not _is_valid_nonempty_wav(wav_path):
                wav_path.unlink(missing_ok=True)
                raise RuntimeError(f"{self.backend_name} failed: {res.stderr.strip()}")
            return wav_path

        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", rate_wpm)
        engine.save_to_file(clean, str(wav_path))
        engine.runAndWait()
        if not _is_valid_nonempty_wav(wav_path):
            wav_path.unlink(missing_ok=True)
            raise RuntimeError("pyttsx3 did not produce valid WAV output.")
        return wav_path
