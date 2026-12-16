"""
inspect_datasets.py
===================
Inspects all downloaded and local ISL datasets cleanly separated by recognition task:
1. Static Alphabet Recognition (isl_alphabet)
2. Continuous Fingerspelling Recognition (isl_fingerspelling)
3. Isolated Natural ISL Sign Recognition (isl_csltr Frames_Word_Level)
4. Continuous ISL Sentence/Gloss Recognition (isl_csltr Frames_Sentence_Level)

Generates:
- datasets/reports/dataset_inspection_report.json
- datasets/reports/DATASET_REPORT.md
- DATASET_REPORT.md (root copy for project deliverables)
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import openpyxl
import pandas as pd

from dataset_manager import (
    EXTRACTED_DIR,
    IMAGE_EXTS,
    LOCAL_CSLRT_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    VIDEO_EXTS,
    DatasetManager,
)

# Reuse sentence & gloss cleaning without mixing tasks
sys.path.insert(0, str(PROJECT_ROOT / "backend"))


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_isl_alphabet(root: Path, sample_corrupt_check: int = 0) -> Dict[str, Any]:
    if not root.exists():
        return {"status": "missing", "path": str(root)}

    class_counts: Counter = Counter()
    corrupted_images: List[str] = []
    duplicate_hashes = 0
    seen_hashes = set()
    total_images = 0

    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith(".") or "__MACOSX" in p.parts:
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        total_images += 1
        label = p.parent.name.strip().upper()
        class_counts[label] += 1

        if sample_corrupt_check == 0 or total_images <= sample_corrupt_check:
            img = cv2.imread(str(p))
            if img is None or img.size == 0:
                corrupted_images.append(str(p))
            else:
                h = _file_md5(p)
                if h in seen_hashes:
                    duplicate_hashes += 1
                seen_hashes.add(h)

    counts = list(class_counts.values())
    return {
        "task_type": "static_alphabet",
        "status": "ready" if total_images > 0 else "empty",
        "path": str(root),
        "total_images": total_images,
        "total_videos": 0,
        "num_classes": len(class_counts),
        "labels": sorted(class_counts.keys()),
        "corrupted_images_count": len(corrupted_images),
        "corrupted_images_sample": corrupted_images[:10],
        "exact_duplicate_files": duplicate_hashes,
        "class_distribution": dict(sorted(class_counts.items())),
        "min_samples_per_class": int(min(counts)) if counts else 0,
        "max_samples_per_class": int(max(counts)) if counts else 0,
        "mean_samples_per_class": round(float(np.mean(counts)), 2) if counts else 0.0,
        "split_suitability": "Suitable for stratified 70/15/15 train/val/test split across classes" if len(class_counts) >= 20 else "Insufficient classes",
    }


def inspect_isl_fingerspelling(root: Path, check_videos: bool = True) -> Dict[str, Any]:
    if not root.exists():
        return {"status": "missing", "path": str(root)}

    ann_path = root / "fingerspelling_annotations_updated.csv"
    if not ann_path.exists():
        ann_path = root / "fingerspelling_annotations.csv"

    video_files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith(".")
    )

    corrupted_videos: List[str] = []
    missing_videos: List[str] = []
    word_counts: Counter = Counter()
    char_counts: Counter = Counter()
    ann_rows = 0
    empty_ann = 0
    splits_summary: Dict[str, int] = {}

    if ann_path.exists():
        df = pd.read_csv(ann_path)
        ann_rows = len(df)
        cols = {c.lower(): c for c in df.columns}
        text_col = cols.get("word") or cols.get("annotation") or cols.get("text") or cols.get("label") or cols.get("word_annotation")
        file_col = cols.get("uid") or cols.get("video_id") or cols.get("filename") or cols.get("clip_id") or cols.get("video") or cols.get("segment")

        # Check official split files if present
        for split_fn in ("split_info.csv", "signer_split.csv"):
            sp = root / split_fn
            if sp.exists():
                sdf = pd.read_csv(sp)
                for col in sdf.columns:
                    if "split" in col.lower():
                        splits_summary[split_fn] = {str(k): int(v) for k, v in sdf[col].value_counts().items()}
                        break

        video_stem_map = {p.stem: p for p in video_files}
        video_name_map = {p.name: p for p in video_files}

        for _, row in df.iterrows():
            val = str(row[text_col]).strip() if text_col and pd.notna(row[text_col]) else ""
            if not val or val.lower() == "nan":
                empty_ann += 1
            else:
                norm_w = "".join(ch for ch in val.upper() if ch.isalpha())
                if norm_w:
                    word_counts[norm_w] += 1
                    for ch in norm_w:
                        char_counts[ch] += 1

            if file_col and pd.notna(row[file_col]):
                fn = str(row[file_col]).strip()
                if fn not in video_name_map and Path(fn).stem not in video_stem_map:
                    missing_videos.append(fn)

    if check_videos:
        for vp in video_files:
            cap = cv2.VideoCapture(str(vp))
            ok = cap.isOpened()
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if ok else 0
            cap.release()
            if not ok or frame_count <= 0:
                corrupted_videos.append(vp.name)

    return {
        "task_type": "continuous_fingerspelling",
        "status": "ready" if len(video_files) > 0 and ann_rows > 0 else "incomplete",
        "path": str(root),
        "annotation_file": ann_path.name if ann_path.exists() else None,
        "annotation_rows": ann_rows,
        "empty_annotations": empty_ann,
        "total_images": 0,
        "total_videos": len(video_files),
        "missing_annotated_videos": len(missing_videos),
        "corrupted_videos_count": len(corrupted_videos),
        "corrupted_videos_sample": corrupted_videos[:10],
        "unique_words": len(word_counts),
        "unique_letters": len(char_counts),
        "letter_distribution": dict(sorted(char_counts.items())),
        "top_15_words": word_counts.most_common(15),
        "official_splits": splits_summary,
        "split_suitability": "Use official signer_split.csv / split_info.csv when aligned with clips; otherwise group by source video ID so segments from same YouTube video stay together.",
    }


def inspect_isl_csltr_isolated(corpus_dir: Path) -> Dict[str, Any]:
    word_xlsx = corpus_dir / "corpus_csv_files" / "ISL_CSLRT_Corpus_word_details.xlsx"
    word_dir = corpus_dir / "Frames_Word_Level"
    if not word_xlsx.exists() or not word_dir.exists():
        return {"status": "missing"}

    wb = openpyxl.load_workbook(word_xlsx, read_only=True)
    sheet = wb["export_dataframe"]
    rows = 0
    missing = 0
    corrupted = 0
    seen_paths = set()
    dups = 0
    class_counts: Counter = Counter()

    for i, (word, p_str) in enumerate(sheet.iter_rows(values_only=True)):
        if i == 0 or not word or not p_str:
            continue
        rows += 1
        parts = [p.strip() for p in str(p_str).strip().replace("\\", "/").split("/") if p.strip()]
        if parts and parts[0] == "ISL_CSLRT_Corpus":
            parts = parts[1:]
        resolved = corpus_dir.joinpath(*parts)
        if str(resolved) in seen_paths:
            dups += 1
        seen_paths.add(str(resolved))
        if not resolved.is_file():
            missing += 1
        else:
            img = cv2.imread(str(resolved))
            if img is None or img.size == 0:
                corrupted += 1
        class_counts[str(word).strip().upper()] += 1
    wb.close()

    counts = list(class_counts.values())
    empty_folders = [d.name for d in word_dir.iterdir() if d.is_dir() and not any(d.iterdir())]

    return {
        "task_type": "isolated_isl_signs",
        "status": "ready",
        "path": str(word_dir),
        "annotation_rows": rows,
        "total_images": rows - missing,
        "total_videos": 0,
        "missing_files": missing,
        "corrupted_images_count": corrupted,
        "duplicate_paths": dups,
        "raw_classes": len(class_counts),
        "empty_folders_in_dir": empty_folders,
        "min_samples_per_class": int(min(counts)) if counts else 0,
        "max_samples_per_class": int(max(counts)) if counts else 0,
        "mean_samples_per_class": round(float(np.mean(counts)), 2) if counts else 0.0,
        "classes_lt_3_samples": [c for c, n in class_counts.items() if n < 3],
        "top_10_classes": class_counts.most_common(10),
        "split_suitability": "Severe class imbalance (range 2..110); filter >= 3 samples per class and use stratified split + class-weighted loss.",
    }


def inspect_isl_csltr_continuous(corpus_dir: Path) -> Dict[str, Any]:
    from app.prepare_frame_data import (
        apply_sentence_alias,
        clean_gloss_sequence,
        clean_sentence,
        resolve_frame_path,
    )

    frame_xlsx = corpus_dir / "corpus_csv_files" / "ISL_CSLRT_Corpus_frame_details.xlsx"
    gloss_csv = corpus_dir / "corpus_csv_files" / "ISL Corpus sign glosses.csv"
    videos_dir = corpus_dir / "Videos_Sentence_Level"

    gloss_df = pd.read_csv(gloss_csv)
    gloss_map = {clean_sentence(r["Sentence"]): clean_gloss_sequence(str(r["SIGN GLOSSES"])) for _, r in gloss_df.iterrows()}

    wb = openpyxl.load_workbook(frame_xlsx, read_only=True)
    sheet = wb["export_dataframe"]
    rows = 0
    missing = 0
    dups = 0
    seen = set()
    groups = set()
    sentences = set()
    unmatched = set()

    for i, row in enumerate(sheet.iter_rows(values_only=True)):
        if i == 0 or not row[1]:
            continue
        rows += 1
        resolved = resolve_frame_path(row[1], corpus_dir)
        s_path = str(resolved)
        if s_path in seen:
            dups += 1
        seen.add(s_path)
        if not resolved.is_file():
            missing += 1
            continue
        cs = apply_sentence_alias(clean_sentence(row[0]))
        sentences.add(cs)
        groups.add((cs, resolved.parent.name))
        if cs not in gloss_map:
            unmatched.add(cs)
    wb.close()

    token_counts: Counter = Counter()
    for cs in sentences:
        for tok in gloss_map.get(cs, []):
            token_counts[tok] += 1

    video_count = sum(1 for p in videos_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS) if videos_dir.exists() else 0

    return {
        "task_type": "continuous_isl_sentences",
        "status": "ready",
        "path": str(corpus_dir),
        "annotation_rows": rows,
        "total_images": rows - missing,
        "total_videos": video_count,
        "missing_files": missing,
        "duplicate_paths": dups,
        "unique_frame_sentences": len(sentences),
        "sequence_groups": len(groups),
        "gloss_csv_sentences": len(gloss_df),
        "unmatched_sentences": sorted(unmatched),
        "unique_gloss_tokens_in_frames": len(token_counts),
        "top_10_glosses": token_counts.most_common(10),
        "split_suitability": "Use deterministic sentence-held-out group splitting (seed 42) to guarantee zero sentence leakage across splits.",
    }


def run_inspection(check_videos: bool = True) -> Dict[str, Any]:
    mgr = DatasetManager()
    manifest = mgr.build_manifest()

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "manifest": manifest,
        "datasets": {
            "1_static_alphabet_isl_alphabet": inspect_isl_alphabet(EXTRACTED_DIR / "isl_alphabet"),
            "2_continuous_fingerspelling_isl": inspect_isl_fingerspelling(EXTRACTED_DIR / "isl_fingerspelling", check_videos=check_videos),
            "3_isolated_signs_isl_csltr_words": inspect_isl_csltr_isolated(LOCAL_CSLRT_DIR),
            "4_continuous_signs_isl_csltr_sentences": inspect_isl_csltr_continuous(LOCAL_CSLRT_DIR),
            "5_fdmse_isl": next(m for m in manifest if m["dataset_key"] == "fdmse_isl"),
            "6_islrtc_dictionary": next(m for m in manifest if m["dataset_key"] == "islrtc_dictionary"),
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "dataset_inspection_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# DATASET_REPORT.md — SIGNIFY Dataset Inspection & Validation",
        "",
        f"**Generated:** {report['generated_at']}",
        "",
        "> **Task Separation Policy:** Static alphabet signs, continuous fingerspelling sequences, isolated natural ISL signs, and continuous ISL gloss sentences are kept strictly separated across datasets, vocabularies, and models.",
        "",
        "## 1. Dataset Availability & Licence Summary",
        "",
        "| Dataset | Type | Source | Licence | Status | Images | Videos | Labels |",
        "|---|---|---|---|---|---:|---:|---:|",
    ]
    for m in manifest:
        md_lines.append(
            f"| {m['dataset_name']} | `{m['dataset_type']}` | {m['download_source']} | {m['licence']} | `{m['download_status']}` | {m['number_of_images']} | {m['number_of_videos']} | {m['number_of_labels']} |"
        )

    md_lines += ["", "## 2. Per-Task Inspection Details", ""]

    a = report["datasets"]["1_static_alphabet_isl_alphabet"]
    md_lines += [
        "### Task 1: Static ISL Alphabet (`isl_alphabet`)",
        f"- **Status:** `{a.get('status')}`",
        f"- **Total Images:** {a.get('total_images', 0)}",
        f"- **Classes:** {a.get('num_classes', 0)} ({', '.join(a.get('labels', []))})",
        f"- **Corrupted Images:** {a.get('corrupted_images_count', 0)}",
        f"- **Exact Duplicate Files:** {a.get('exact_duplicate_files', 0)}",
        f"- **Class Count Range:** min={a.get('min_samples_per_class', 0)}, max={a.get('max_samples_per_class', 0)}, mean={a.get('mean_samples_per_class', 0)}",
        f"- **Split Suitability:** {a.get('split_suitability', 'N/A')}",
        "",
    ]

    f = report["datasets"]["2_continuous_fingerspelling_isl"]
    md_lines += [
        "### Task 2: Continuous ISL Fingerspelling (`kirandevraj/ISL-Fingerspelling`)",
        f"- **Status:** `{f.get('status')}`",
        f"- **Annotation File:** `{f.get('annotation_file')}` ({f.get('annotation_rows', 0)} rows, empty={f.get('empty_annotations', 0)})",
        f"- **Total Video Clips:** {f.get('total_videos', 0)}",
        f"- **Missing Annotated Videos:** {f.get('missing_annotated_videos', 0)}",
        f"- **Corrupted Videos:** {f.get('corrupted_videos_count', 0)}",
        f"- **Unique Words:** {f.get('unique_words', 0)} | **Unique Letters:** {f.get('unique_letters', 0)}",
        f"- **Split Suitability:** {f.get('split_suitability', 'N/A')}",
        "",
    ]

    iso = report["datasets"]["3_isolated_signs_isl_csltr_words"]
    md_lines += [
        "### Task 3: Isolated Natural ISL Signs (`ISL-CSLRT Frames_Word_Level`)",
        f"- **Status:** `{iso.get('status')}`",
        f"- **Annotation Rows / Valid Images:** {iso.get('annotation_rows', 0)} / {iso.get('total_images', 0)}",
        f"- **Missing / Corrupted / Duplicate Paths:** {iso.get('missing_files', 0)} / {iso.get('corrupted_images_count', 0)} / {iso.get('duplicate_paths', 0)}",
        f"- **Raw Word Classes:** {iso.get('raw_classes', 0)} (range: {iso.get('min_samples_per_class', 0)}..{iso.get('max_samples_per_class', 0)}, mean={iso.get('mean_samples_per_class', 0)})",
        f"- **Split Suitability:** {iso.get('split_suitability', 'N/A')}",
        "",
    ]

    cont = report["datasets"]["4_continuous_signs_isl_csltr_sentences"]
    md_lines += [
        "### Task 4: Continuous ISL Sentences (`ISL-CSLRT Frames_Sentence_Level`)",
        f"- **Status:** `{cont.get('status')}`",
        f"- **Frame Rows / Valid Images:** {cont.get('annotation_rows', 0)} / {cont.get('total_images', 0)}",
        f"- **Sentence Videos Available (`Videos_Sentence_Level`):** {cont.get('total_videos', 0)}",
        f"- **Unique Frame Sentences / Sequence Groups:** {cont.get('unique_frame_sentences', 0)} / {cont.get('sequence_groups', 0)}",
        f"- **Unmatched Sentences:** {len(cont.get('unmatched_sentences', []))}",
        f"- **Unique Gloss Tokens:** {cont.get('unique_gloss_tokens_in_frames', 0)}",
        f"- **Split Suitability:** {cont.get('split_suitability', 'N/A')}",
        "",
        "## 3. Restricted / Reference-Only Sources",
        "- **FDMSE-ISL (`cs.rkmvu.ac.in/~isl/isl-dataset/`):** Institutional permission request required (`restricted_permission_required`). Skipped without bypassing access controls.",
        "- **ISLRTC Dictionary (`islrtc.nic.in/faq/`):** Government copyright notice (`restricted_reference_only`). Not scraped; offline Speech-to-Sign library uses locally licensed ISL-CSLRT videos instead.",
        "",
    ]

    md_text = "\n".join(md_lines)
    (REPORTS_DIR / "DATASET_REPORT.md").write_text(md_text, encoding="utf-8")
    (PROJECT_ROOT / "DATASET_REPORT.md").write_text(md_text, encoding="utf-8")
    return report


def main():
    report = run_inspection(check_videos=True)
    print(f"✔ Inspection JSON: {REPORTS_DIR / 'dataset_inspection_report.json'}")
    print(f"✔ Readable Report: {REPORTS_DIR / 'DATASET_REPORT.md'}")
    for k, v in report["datasets"].items():
        print(f"  - {k}: status={v.get('status') or v.get('download_status')}, imgs={v.get('number_of_images', v.get('total_images', 0))}, vids={v.get('number_of_videos', v.get('total_videos', 0))}")


if __name__ == "__main__":
    main()
