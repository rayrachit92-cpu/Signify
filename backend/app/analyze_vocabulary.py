"""
analyze_vocabulary.py
=====================
Comprehensive Vocabulary and Dataset Diagnostic Tool for SignBridge AI.

Audits:
- Existing baseline dataset (backend/data/isl_ctc.npz, vocab.json, manifest.csv)
- ISL-CSLRT Frame dataset (ISL_CSLRT_Corpus_frame_details.xlsx, glosses CSV)
- Word-level dataset (Frames_Word_Level/)
- Class distribution, skew, singleton tokens, and prediction collapse factors
"""

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import openpyxl
import pandas as pd


def resolve_path(p_str: str) -> Path:
    p = Path(p_str)
    if p.exists():
        return p
    if (Path("backend") / p).exists():
        return Path("backend") / p
    parts = p.parts
    if parts and parts[0] == "backend":
        sub = Path(*parts[1:])
        if sub.exists():
            return sub
    return p


def analyze_existing_npz(npz_path: Path, vocab_path: Path) -> Dict:
    """Analyze the existing isl_ctc.npz dataset."""
    if not npz_path.exists() or not vocab_path.exists():
        return {"error": f"Missing {npz_path} or {vocab_path}"}

    data = np.load(npz_path)
    features = data["features"]
    input_lengths = data["input_lengths"]
    targets = data["targets"]
    target_lengths = data["target_lengths"]
    splits = data["splits"]

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    offsets = np.concatenate(([0], np.cumsum(target_lengths)))
    sample_targets = [targets[offsets[i] : offsets[i + 1]] for i in range(len(features))]

    all_tokens = [t for seq in sample_targets for t in seq]
    token_counts = Counter(all_tokens)

    # Split-specific token counts
    train_indices = [i for i, s in enumerate(splits) if s == "train"]
    train_tokens = [t for i in train_indices for t in sample_targets[i]]
    train_token_counts = Counter(train_tokens)

    # Statistics
    gloss_frequencies = {
        (vocab[tid - 1] if 1 <= tid <= len(vocab) else f"ID_{tid}"): count
        for tid, count in token_counts.items()
    }

    counts_list = list(token_counts.values())
    singletons = [vocab[tid - 1] for tid, c in token_counts.items() if c == 1 and 1 <= tid <= len(vocab)]
    rare_le3 = [vocab[tid - 1] for tid, c in token_counts.items() if c <= 3 and 1 <= tid <= len(vocab)]
    rare_le5 = [vocab[tid - 1] for tid, c in token_counts.items() if c <= 5 and 1 <= tid <= len(vocab)]

    train_counts_list = list(train_token_counts.values())
    train_zero = [vocab[i] for i in range(len(vocab)) if (i + 1) not in train_token_counts]
    train_le2 = [vocab[tid - 1] for tid, c in train_token_counts.items() if c <= 2 and 1 <= tid <= len(vocab)]

    # Gini coefficient of inequality
    def gini(arr):
        sorted_arr = np.sort(np.asarray(arr, dtype=np.float64))
        n = len(sorted_arr)
        if n == 0 or np.sum(sorted_arr) == 0:
            return 0.0
        index = np.arange(1, n + 1)
        return (2 * np.sum(index * sorted_arr) - (n + 1) * np.sum(sorted_arr)) / (n * np.sum(sorted_arr))

    report = {
        "dataset_path": str(npz_path),
        "total_samples": int(len(features)),
        "feature_dim": int(features.shape[-1]),
        "max_time_steps": int(features.shape[1]),
        "input_lengths": {
            "min": int(input_lengths.min()),
            "max": int(input_lengths.max()),
            "mean": float(round(input_lengths.mean(), 2)),
            "std": float(round(input_lengths.std(), 2)),
        },
        "target_lengths": {
            "min": int(target_lengths.min()),
            "max": int(target_lengths.max()),
            "mean": float(round(target_lengths.mean(), 2)),
        },
        "splits_distribution": {k: int(v) for k, v in Counter(splits).items()},
        "vocabulary_size": len(vocab),
        "total_target_tokens": len(all_tokens),
        "tokens_per_gloss": {
            "min": int(min(counts_list)) if counts_list else 0,
            "max": int(max(counts_list)) if counts_list else 0,
            "mean": float(round(np.mean(counts_list), 2)) if counts_list else 0,
            "median": float(round(np.median(counts_list), 2)) if counts_list else 0,
            "gini_imbalance": float(round(gini(counts_list), 4)),
        },
        "singletons_count": len(singletons),
        "singletons_list": singletons,
        "rare_le3_count": len(rare_le3),
        "rare_le5_count": len(rare_le5),
        "train_split": {
            "total_samples": len(train_indices),
            "total_tokens": len(train_tokens),
            "unseen_glosses_count": len(train_zero),
            "unseen_glosses": train_zero,
            "glosses_le2_count": len(train_le2),
            "gini_imbalance": float(round(gini(train_counts_list), 4)),
        },
        "top_10_most_frequent": [
            {"gloss": vocab[tid - 1], "count": c, "pct": round(c / len(all_tokens) * 100, 2)}
            for tid, c in token_counts.most_common(10)
        ],
        "top_10_least_frequent": [
            {"gloss": vocab[tid - 1], "count": c, "pct": round(c / len(all_tokens) * 100, 2)}
            for tid, c in token_counts.most_common()[:-11:-1]
        ],
    }
    return report


def analyze_isl_cslrt_corpus(corpus_dir: Path) -> Dict:
    """Analyze the complete ISL-CSLRT corpus files."""
    xlsx_path = corpus_dir / "corpus_csv_files" / "ISL_CSLRT_Corpus_frame_details.xlsx"
    gloss_path = corpus_dir / "corpus_csv_files" / "ISL Corpus sign glosses.csv"
    word_dir = corpus_dir / "Frames_Word_Level"

    report = {"corpus_dir": str(corpus_dir)}

    # 1. Gloss CSV
    if gloss_path.exists():
        df_gloss = pd.read_csv(gloss_path)
        gloss_tokens = []
        sentence_gloss_map = {}
        for _, row in df_gloss.iterrows():
            s = str(row["Sentence"]).strip().lower()
            raw_g = str(row["SIGN GLOSSES"]).strip().upper()
            raw_g = raw_g.replace("CONGRATULATIIONS", "CONGRATULATIONS")
            toks = [t.strip(".,;:?!'\"") for t in raw_g.split() if t.strip()]
            gloss_tokens.extend(toks)
            sentence_gloss_map[s] = toks

        unique_glosses = sorted(list(set(gloss_tokens)))
        counts = Counter(gloss_tokens)
        report["gloss_csv"] = {
            "total_sentences": len(df_gloss),
            "total_tokens": len(gloss_tokens),
            "unique_glosses": len(unique_glosses),
            "top_10_glosses": [
                {"gloss": g, "count": c, "pct": round(c / len(gloss_tokens) * 100, 2)}
                for g, c in counts.most_common(10)
            ],
            "singletons_count": sum(1 for c in counts.values() if c == 1),
        }

    # 2. Sentence Frame Details Excel
    if xlsx_path.exists():
        wb = openpyxl.load_workbook(xlsx_path, read_only=True)
        sheet = wb["export_dataframe"]
        total_rows = 0
        groups = set()
        sentences = set()
        for i, row in enumerate(sheet.iter_rows(values_only=True)):
            if i == 0 or not row[1]:
                continue
            total_rows += 1
            clean_path = str(row[1]).strip().replace("\\", "/")
            parts = clean_path.split("/")
            if len(parts) >= 4:
                sentences.add(parts[2])
                groups.add((parts[2], parts[3]))
        wb.close()
        report["sentence_frames"] = {
            "total_frame_rows": total_rows,
            "unique_sentences": len(sentences),
            "total_sequence_groups": len(groups),
            "average_frames_per_group": round(total_rows / max(len(groups), 1), 2),
        }

    # 3. Word Level Directory
    if word_dir.exists():
        word_folders = [p for p in word_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
        word_img_counts = {}
        for wf in word_folders:
            imgs = list(wf.glob("*.jpg"))
            word_img_counts[wf.name] = len(imgs)

        total_word_imgs = sum(word_img_counts.values())
        report["word_level_frames"] = {
            "total_categories": len(word_folders),
            "total_images": total_word_imgs,
            "empty_categories": [k for k, v in word_img_counts.items() if v == 0],
            "top_10_categories": [
                {"category": k, "count": v, "pct": round(v / max(total_word_imgs, 1) * 100, 2)}
                for k, v in Counter(word_img_counts).most_common(10)
            ],
        }

    return report


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Analyze ISL vocabulary and dataset distributions.")
    parser.add_argument("--npz", default="backend/data/isl_ctc.npz")
    parser.add_argument("--vocab", default="backend/data/vocab.json")
    parser.add_argument("--corpus-dir", default="backend/data/ISL_CSLRT_Corpus")
    parser.add_argument("--output-json", default="backend/data/vocabulary_analysis_report.json")
    args = parser.parse_args()

    npz_path = resolve_path(args.npz)
    vocab_path = resolve_path(args.vocab)
    corpus_dir = resolve_path(args.corpus_dir)
    out_json = Path(args.output_json)

    print("=============================================================")
    print("   SignBridge AI — Vocabulary & Dataset Diagnostic Audit")
    print("=============================================================")

    # 1. Existing NPZ
    npz_report = analyze_existing_npz(npz_path, vocab_path)
    print(f"\n1. Existing Dataset Audit ({npz_path.name}):")
    print(f"   Samples: {npz_report.get('total_samples')}")
    print(f"   Vocabulary: {npz_report.get('vocabulary_size')} classes")
    print(f"   Total target tokens: {npz_report.get('total_target_tokens')}")
    print(f"   Gini Inequality Coefficient: {npz_report.get('tokens_per_gloss', {}).get('gini_imbalance')}")
    print(f"   Singletons (only 1 occurrence in corpus): {npz_report.get('singletons_count')}")
    print(f"   Rare tokens (<=3 occurrences): {npz_report.get('rare_le3_count')}")
    print(f"   Rare tokens (<=5 occurrences): {npz_report.get('rare_le5_count')}")

    print("\n   Top 5 most frequent tokens in baseline dataset:")
    for item in npz_report.get("top_10_most_frequent", [])[:5]:
        print(f"     {item['gloss']:15s}: {item['count']:4d} ({item['pct']}%)")

    # 2. ISL-CSLRT Corpus
    corpus_report = analyze_isl_cslrt_corpus(corpus_dir)
    print(f"\n2. Raw ISL-CSLRT Corpus Audit:")
    if "sentence_frames" in corpus_report:
        sf = corpus_report["sentence_frames"]
        print(f"   Sentence frames: {sf['total_frame_rows']} images across {sf['total_sequence_groups']} sequence groups ({sf['unique_sentences']} sentences)")
    if "word_level_frames" in corpus_report:
        wf = corpus_report["word_level_frames"]
        print(f"   Word-level frames: {wf['total_images']} images across {wf['total_categories']} isolated categories")

    # Save complete JSON
    full_audit = {
        "baseline_dataset_audit": npz_report,
        "raw_corpus_audit": corpus_report,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(full_audit, indent=2), encoding="utf-8")
    print(f"\nSaved full diagnostic audit report to: {out_json}")


if __name__ == "__main__":
    main()
