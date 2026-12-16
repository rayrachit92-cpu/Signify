"""
dataset_manager.py
==================
Central Dataset Download, Integrity, Manifest, Inspection, and Validation Manager
for SIGNIFY (built on SignBridge AI).

Manages:
1. ISL Alphabet (ayesha-hannure/Indian-Sign-Language-dataset, Apache-2.0)
2. ISL Fingerspelling (kirandevraj/ISL-Fingerspelling on HuggingFace, CC-BY-NC-4.0)
3. ISL-CSLRT Corpus (Mendeley / Local backend/data/ISL_CSLRT_Corpus, CC-BY-4.0)
4. FDMSE-ISL (cs.rkmvu.ac.in/~isl/isl-dataset/ - permission gated)
5. ISLRTC Dictionary (islrtc.nic.in/faq/ - copyright/reference only)

Never fabricates datasets, never bypasses access controls, and preserves all
existing baseline datasets in backend/data/.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
EXTRACTED_DIR = DATASETS_DIR / "extracted"
PROCESSED_DIR = DATASETS_DIR / "processed"
REPORTS_DIR = DATASETS_DIR / "reports"
MANIFESTS_DIR = DATASETS_DIR / "manifests"
LOCAL_CSLRT_DIR = PROJECT_ROOT / "backend" / "data" / "ISL_CSLRT_Corpus"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def ensure_dataset_folders() -> None:
    """Create the standardized datasets/ folder hierarchy."""
    dirs = [
        RAW_DIR / "isl_alphabet",
        RAW_DIR / "isl_fingerspelling",
        RAW_DIR / "isl_csltr",
        RAW_DIR / "fdmse_isl",
        RAW_DIR / "islrtc_dictionary",
        EXTRACTED_DIR,
        PROCESSED_DIR / "alphabet",
        PROCESSED_DIR / "fingerspelling",
        PROCESSED_DIR / "isolated_signs",
        PROCESSED_DIR / "continuous_signs",
        REPORTS_DIR,
        MANIFESTS_DIR,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


@dataclass
class DatasetManifestEntry:
    dataset_key: str
    dataset_name: str
    download_source: str
    licence: str
    dataset_type: str
    download_status: str
    extracted_status: str
    preprocessing_status: str
    number_of_files: int = 0
    number_of_labels: int = 0
    number_of_images: int = 0
    number_of_videos: int = 0
    local_path: str = ""
    notes: str = ""
    last_updated: str = ""
    sha256: str = ""


DATASET_REGISTRY: Dict[str, Dict[str, Any]] = {
    "isl_alphabet": {
        "name": "ISL Alphabet Dataset (Ayesha Hannure)",
        "source": "https://github.com/ayesha-hannure/Indian-Sign-Language-dataset",
        "archive_url": "https://media.githubusercontent.com/media/ayesha-hannure/Indian-Sign-Language-dataset/main/dataset_ISL.zip",
        "archive_name": "dataset_ISL.zip",
        "license": "Apache-2.0",
        "task_type": "static_alphabet",
        "accessible": True,
    },
    "isl_fingerspelling": {
        "name": "ISL Fingerspelling Dataset (IIIT-H / Kirandevraj)",
        "source": "https://huggingface.co/datasets/kirandevraj/ISL-Fingerspelling",
        "hf_repo_id": "kirandevraj/ISL-Fingerspelling",
        "license": "CC-BY-NC-4.0",
        "task_type": "continuous_fingerspelling",
        "accessible": True,
    },
    "isl_csltr": {
        "name": "ISL-CSLRT Corpus (SASTRA / Mendeley)",
        "source": "https://data.mendeley.com/datasets/kcmpdxky7p/1",
        "license": "CC-BY-4.0 (Research Use)",
        "task_type": "continuous_and_isolated_isl",
        "accessible": True,
    },
    "fdmse_isl": {
        "name": "FDMSE-ISL Dataset (RKMVERI)",
        "source": "https://cs.rkmvu.ac.in/~isl/isl-dataset/",
        "license": "Academic Research Only — Institutional Permission Required",
        "task_type": "isolated_signs",
        "accessible": False,
        "restriction_reason": (
            "Official portal requires formal access request with academic affiliation and project approval. "
            "SIGNIFY does not bypass access controls."
        ),
    },
    "islrtc_dictionary": {
        "name": "ISLRTC Indian Sign Language Dictionary",
        "source": "https://islrtc.nic.in/faq/",
        "license": "Government Copyright Policy — Permission Required / Not Bulk-Downloadable ML Archive",
        "task_type": "speech_to_sign_reference",
        "accessible": False,
        "restriction_reason": (
            "ISLRTC portal media is governed by government copyright requiring explicit reproduction permission "
            "and is not distributed as a verified bulk-downloadable ML corpus. Local speech-to-sign videos are "
            "instead indexed from the permitted ISL-CSLRT corpus."
        ),
    },
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def count_media_files(root: Path) -> Tuple[int, int, int]:
    """Return (total_files, image_count, video_count) skipping OS clutter."""
    if not root.exists():
        return 0, 0, 0
    total = 0
    images = 0
    videos = 0
    for p in root.rglob("*"):
        if p.is_file() and not p.name.startswith(".") and "__MACOSX" not in p.parts:
            total += 1
            ext = p.suffix.lower()
            if ext in IMAGE_EXTS:
                images += 1
            elif ext in VIDEO_EXTS:
                videos += 1
    return total, images, videos


def download_file_with_resume(url: str, dest: Path, timeout: int = 30) -> Tuple[bool, str]:
    """Download file with HTTP Range resume support and progress output."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_file = dest.with_suffix(dest.suffix + ".part")

    existing_bytes = part_file.stat().st_size if part_file.exists() else 0
    headers = {"User-Agent": "SIGNIFY-DatasetManager/1.0"}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            total_header = resp.headers.get("Content-Length")
            total_size = int(total_header) + (existing_bytes if status == 206 else 0) if total_header else None

            mode = "ab" if status == 206 else "wb"
            downloaded = existing_bytes if status == 206 else 0

            last_report = time.time()
            with part_file.open(mode) as f:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    now = time.time()
                    if now - last_report >= 1.5:
                        if total_size:
                            pct = downloaded / total_size * 100.0
                            print(f"    ... {downloaded / (1024*1024):.1f} / {total_size / (1024*1024):.1f} MB ({pct:.1f}%)", flush=True)
                        else:
                            print(f"    ... {downloaded / (1024*1024):.1f} MB downloaded", flush=True)
                        last_report = now

        shutil.move(str(part_file), str(dest))
        return True, f"Downloaded {dest.stat().st_size / (1024*1024):.2f} MB"
    except urllib.error.HTTPError as e:
        if e.code == 416 and part_file.exists():
            shutil.move(str(part_file), str(dest))
            return True, "Completed from existing partial file"
        return False, f"HTTP Error {e.code}: {e.reason}"
    except Exception as e:
        return False, f"Download failed: {e}"


def verify_and_extract_zip(zip_path: Path, extract_dir: Path) -> Tuple[bool, str]:
    """Verify ZIP integrity (testzip) and extract safely."""
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                return False, f"Corrupted archive member: {bad}"
            extract_dir.mkdir(parents=True, exist_ok=True)
            zf.extractall(extract_dir)
        return True, f"Verified and extracted {zip_path.name}"
    except zipfile.BadZipFile as e:
        return False, f"Invalid ZIP archive: {e}"
    except Exception as e:
        return False, f"Extraction error: {e}"


class DatasetManager:
    def __init__(self, root: Path = PROJECT_ROOT):
        self.root = root
        ensure_dataset_folders()
        self.manifest_json_path = MANIFESTS_DIR / "dataset_manifest.json"
        self.manifest_csv_path = MANIFESTS_DIR / "dataset_manifest.csv"
        self.download_log_path = REPORTS_DIR / "download_history.json"

    def _timestamp(self) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%S%z")

    def _check_isl_alphabet(self) -> DatasetManifestEntry:
        meta = DATASET_REGISTRY["isl_alphabet"]
        raw_zip = RAW_DIR / "isl_alphabet" / meta["archive_name"]
        ext_dir = EXTRACTED_DIR / "isl_alphabet"

        total, imgs, vids = count_media_files(ext_dir)
        labels = self._count_alphabet_labels(ext_dir)
        proc_exists = (PROCESSED_DIR / "alphabet" / "alphabet_v1.npz").exists()

        if imgs > 1000 and labels >= 20:
            return DatasetManifestEntry(
                dataset_key="isl_alphabet",
                dataset_name=meta["name"],
                download_source=meta["source"],
                licence=meta["license"],
                dataset_type=meta["task_type"],
                download_status="verified" if raw_zip.exists() else "extracted_present",
                extracted_status="extracted",
                preprocessing_status="completed" if proc_exists else "pending",
                number_of_files=total,
                number_of_labels=labels,
                number_of_images=imgs,
                number_of_videos=vids,
                local_path=str(ext_dir),
                notes="Apache-2.0 static ISL alphabet dataset ready.",
                last_updated=self._timestamp(),
                sha256=sha256_file(raw_zip) if raw_zip.exists() else "",
            )

        return DatasetManifestEntry(
            dataset_key="isl_alphabet",
            dataset_name=meta["name"],
            download_source=meta["source"],
            licence=meta["license"],
            dataset_type=meta["task_type"],
            download_status="downloaded" if raw_zip.exists() else "not_downloaded",
            extracted_status="not_extracted",
            preprocessing_status="pending",
            local_path=str(raw_zip),
            last_updated=self._timestamp(),
        )

    def _count_alphabet_labels(self, ext_dir: Path) -> int:
        if not ext_dir.exists():
            return 0
        candidate_dirs = set()
        for p in ext_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and "__MACOSX" not in p.parts:
                candidate_dirs.add(p.parent.name)
        return len(candidate_dirs)

    def _check_isl_fingerspelling(self) -> DatasetManifestEntry:
        meta = DATASET_REGISTRY["isl_fingerspelling"]
        raw_dir = RAW_DIR / "isl_fingerspelling"
        ext_dir = EXTRACTED_DIR / "isl_fingerspelling"
        target_dir = ext_dir if (ext_dir.exists() and any(ext_dir.iterdir())) else raw_dir

        total, imgs, vids = count_media_files(target_dir)
        ann_csv = target_dir / "fingerspelling_annotations_updated.csv"
        if not ann_csv.exists():
            ann_csv = target_dir / "fingerspelling_annotations.csv"

        labels = 0
        if ann_csv.exists():
            try:
                import pandas as pd
                df = pd.read_csv(ann_csv)
                if "word" in df.columns:
                    labels = int(df["word"].dropna().nunique())
                elif "text" in df.columns:
                    # Count unique alphabetic characters (letters A-Z) for fingerspelling CTC
                    chars = {ch for t in df["text"].dropna().astype(str) for ch in t.upper() if ch.isalpha()}
                    labels = len(chars)
                else:
                    labels = len(df)
            except Exception:
                labels = 0

        proc_exists = (PROCESSED_DIR / "fingerspelling" / "fingerspelling_v1.npz").exists()
        if ann_csv.exists() and vids > 0:
            dl_status = "verified" if vids >= 1000 else "partial"
            return DatasetManifestEntry(
                dataset_key="isl_fingerspelling",
                dataset_name=meta["name"],
                download_source=meta["source"],
                licence=meta["license"],
                dataset_type=meta["task_type"],
                download_status=dl_status,
                extracted_status="extracted",
                preprocessing_status="completed" if proc_exists else "pending",
                number_of_files=total,
                number_of_labels=labels,
                number_of_images=imgs,
                number_of_videos=vids,
                local_path=str(target_dir),
                notes=f"HuggingFace snapshot: {vids} video clips, {labels} unique words/entries.",
                last_updated=self._timestamp(),
            )

        return DatasetManifestEntry(
            dataset_key="isl_fingerspelling",
            dataset_name=meta["name"],
            download_source=meta["source"],
            licence=meta["license"],
            dataset_type=meta["task_type"],
            download_status="not_downloaded",
            extracted_status="not_extracted",
            preprocessing_status="pending",
            local_path=str(target_dir),
            last_updated=self._timestamp(),
        )

    def _check_isl_csltr(self) -> DatasetManifestEntry:
        meta = DATASET_REGISTRY["isl_csltr"]
        ext_link = EXTRACTED_DIR / "isl_csltr"

        if LOCAL_CSLRT_DIR.exists():
            # Ensure convenient symlink in datasets/extracted/isl_csltr without duplicating 8+ GB
            if not ext_link.exists():
                try:
                    ext_link.symlink_to(LOCAL_CSLRT_DIR)
                except OSError:
                    pass

            total, imgs, vids = count_media_files(LOCAL_CSLRT_DIR)
            gloss_csv = LOCAL_CSLRT_DIR / "corpus_csv_files" / "ISL Corpus sign glosses.csv"
            word_dir = LOCAL_CSLRT_DIR / "Frames_Word_Level"
            sent_dir = LOCAL_CSLRT_DIR / "Frames_Sentence_Level"

            labels = 0
            if gloss_csv.exists():
                try:
                    import pandas as pd
                    df = pd.read_csv(gloss_csv)
                    labels = len(df)
                except Exception:
                    pass

            proc_frame = (self.root / "backend" / "data" / "frame_sequences_v1.npz").exists()
            proc_iso = (self.root / "backend" / "data" / "isolated_signs_v1.npz").exists()
            proc_status = "completed" if (proc_frame and proc_iso) else ("partial" if (proc_frame or proc_iso) else "pending")

            # Write verification marker in datasets/raw/isl_csltr
            marker = RAW_DIR / "isl_csltr" / "LOCAL_CORPUS_VERIFIED.json"
            marker.write_text(json.dumps({
                "source": meta["source"],
                "local_corpus_path": str(LOCAL_CSLRT_DIR),
                "sentence_frames_dir": sent_dir.is_dir(),
                "word_frames_dir": word_dir.is_dir(),
                "total_files": total,
                "images": imgs,
                "videos": vids,
                "verified_at": self._timestamp(),
            }, indent=2))

            return DatasetManifestEntry(
                dataset_key="isl_csltr",
                dataset_name=meta["name"],
                download_source=meta["source"],
                licence=meta["license"],
                dataset_type=meta["task_type"],
                download_status="already_present_local",
                extracted_status="extracted",
                preprocessing_status=proc_status,
                number_of_files=total,
                number_of_labels=labels,
                number_of_images=imgs,
                number_of_videos=vids,
                local_path=str(LOCAL_CSLRT_DIR),
                notes="Verified existing local corpus (sentence frames, word images, and sentence videos).",
                last_updated=self._timestamp(),
            )

        return DatasetManifestEntry(
            dataset_key="isl_csltr",
            dataset_name=meta["name"],
            download_source=meta["source"],
            licence=meta["license"],
            dataset_type=meta["task_type"],
            download_status="not_downloaded",
            extracted_status="not_extracted",
            preprocessing_status="pending",
            local_path=str(LOCAL_CSLRT_DIR),
            last_updated=self._timestamp(),
        )

    def _check_restricted_dataset(self, key: str, filename: str) -> DatasetManifestEntry:
        meta = DATASET_REGISTRY[key]
        notice_path = RAW_DIR / key / filename
        notice_path.write_text(
            f"# {meta['name']}\n\n"
            f"- Source: {meta['source']}\n"
            f"- Licence: {meta['license']}\n"
            f"- Status: Not auto-downloaded\n"
            f"- Reason: {meta['restriction_reason']}\n"
            f"- Checked At: {self._timestamp()}\n",
            encoding="utf-8",
        )
        return DatasetManifestEntry(
            dataset_key=key,
            dataset_name=meta["name"],
            download_source=meta["source"],
            licence=meta["license"],
            dataset_type=meta["task_type"],
            download_status="restricted_permission_required" if key == "fdmse_isl" else "restricted_reference_only",
            extracted_status="not_applicable",
            preprocessing_status="skipped_access_restricted",
            local_path=str(notice_path),
            notes=meta["restriction_reason"],
            last_updated=self._timestamp(),
        )

    def download_all(self, targets: Optional[List[str]] = None, max_fs_videos: int = 0) -> Dict[str, Any]:
        """Download and verify all permitted datasets without duplicating existing verified assets."""
        selected = targets or list(DATASET_REGISTRY.keys())
        results: Dict[str, Any] = {"started_at": self._timestamp(), "datasets": {}}

        for key in selected:
            if key not in DATASET_REGISTRY:
                results["datasets"][key] = {"status": "unknown_dataset"}
                continue

            print(f"\n[Dataset Manager] Processing '{key}' ({DATASET_REGISTRY[key]['name']})...")

            if key == "isl_csltr":
                entry = self._check_isl_csltr()
                if entry.download_status == "already_present_local":
                    print(f"  ✔ Already present and verified locally ({entry.number_of_images} images, {entry.number_of_videos} videos). Skipping re-download.")
                else:
                    print("  ⚠ Local ISL-CSLRT corpus not found; please download from Mendeley: https://data.mendeley.com/datasets/kcmpdxky7p/1")
                results["datasets"][key] = asdict(entry)

            elif key == "isl_alphabet":
                entry = self._check_isl_alphabet()
                if entry.extracted_status == "extracted":
                    print(f"  ✔ Already downloaded and extracted ({entry.number_of_images} images across {entry.number_of_labels} classes). Skipping.")
                else:
                    meta = DATASET_REGISTRY[key]
                    raw_zip = RAW_DIR / "isl_alphabet" / meta["archive_name"]
                    ext_dir = EXTRACTED_DIR / "isl_alphabet"
                    if not raw_zip.exists():
                        print(f"  ↓ Downloading {meta['archive_url']} ...")
                        ok, msg = download_file_with_resume(meta["archive_url"], raw_zip)
                        print(f"  {'✔' if ok else '✖'} {msg}")
                        if not ok:
                            entry.download_status = f"failed: {msg}"
                            results["datasets"][key] = asdict(entry)
                            continue
                    print(f"  📦 Verifying & extracting {raw_zip.name} ...")
                    ok_ext, ext_msg = verify_and_extract_zip(raw_zip, ext_dir)
                    print(f"  {'✔' if ok_ext else '✖'} {ext_msg}")
                    entry = self._check_isl_alphabet()
                    if not ok_ext:
                        entry.extracted_status = f"failed: {ext_msg}"
                results["datasets"][key] = asdict(entry)

            elif key == "isl_fingerspelling":
                entry = self._check_isl_fingerspelling()
                if entry.download_status == "verified":
                    print(f"  ✔ Already downloaded and verified ({entry.number_of_videos} videos). Skipping.")
                else:
                    ok_hf, msg_hf = self._download_hf_fingerspelling(max_videos=max_fs_videos)
                    print(f"  {'✔' if ok_hf else '⚠'} {msg_hf}")
                    entry = self._check_isl_fingerspelling()
                    if not ok_hf:
                        if entry.number_of_videos > 0:
                            entry.download_status = "partial"
                            entry.notes = f"Partial download ({entry.number_of_videos} videos): {msg_hf.splitlines()[0]}"
                        else:
                            entry.download_status = f"failed: {msg_hf}"
                results["datasets"][key] = asdict(entry)

            elif key == "fdmse_isl":
                entry = self._check_restricted_dataset("fdmse_isl", "PERMISSION_REQUIRED.md")
                print(f"  ⚠ Skipped download: {entry.notes}")
                results["datasets"][key] = asdict(entry)

            elif key == "islrtc_dictionary":
                entry = self._check_restricted_dataset("islrtc_dictionary", "COPYRIGHT_NOTICE.md")
                print(f"  ⚠ Skipped download: {entry.notes}")
                results["datasets"][key] = asdict(entry)

        results["finished_at"] = self._timestamp()
        self.download_log_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        self.build_manifest()
        return results

    def _download_hf_fingerspelling(self, max_videos: int = 0) -> Tuple[bool, str]:
        """Download kirandevraj/ISL-Fingerspelling via huggingface_hub."""
        try:
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            from huggingface_hub import HfApi, hf_hub_download, snapshot_download

            repo_id = DATASET_REGISTRY["isl_fingerspelling"]["hf_repo_id"]
            local_dir = EXTRACTED_DIR / "isl_fingerspelling"
            local_dir.mkdir(parents=True, exist_ok=True)

            if max_videos and max_videos > 0:
                api = HfApi()
                info = api.dataset_info(repo_id)
                non_mp4 = [s.rfilename for s in info.siblings if not s.rfilename.endswith(".mp4")]
                mp4s = [s.rfilename for s in info.siblings if s.rfilename.endswith(".mp4")][:max_videos]
                for rf in non_mp4 + mp4s:
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=rf,
                        repo_type="dataset",
                        local_dir=str(local_dir),
                    )
                return True, f"Downloaded metadata + {len(mp4s)} videos (subset) to {local_dir}"

            print(f"  ↓ Downloading HuggingFace dataset {repo_id} (supports resume, max_workers=2)...")
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(local_dir),
                max_workers=2,
            )
            return True, f"Downloaded full snapshot to {local_dir}"
        except Exception as e:
            return False, str(e)

    def build_manifest(self) -> List[Dict[str, Any]]:
        """Refresh and save datasets/manifests/dataset_manifest.{json,csv}."""
        entries = [
            asdict(self._check_isl_alphabet()),
            asdict(self._check_isl_fingerspelling()),
            asdict(self._check_isl_csltr()),
            asdict(self._check_restricted_dataset("fdmse_isl", "PERMISSION_REQUIRED.md")),
            asdict(self._check_restricted_dataset("islrtc_dictionary", "COPYRIGHT_NOTICE.md")),
        ]
        self.manifest_json_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        if entries:
            with self.manifest_csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(entries[0].keys()))
                writer.writeheader()
                writer.writerows(entries)
        return entries
