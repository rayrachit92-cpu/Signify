"""Build a validated manifest for the ISL-CSLTR sentence-level video corpus.

Run from backend/:
  python -m app.build_manifest

Creates:
  data/manifest.csv
  data/manifest_report.txt

Paths in Excel are Windows-style; this script resolves them against the extracted
corpus folder on macOS. It joins video sentence labels to glosses conservatively.
"""
from pathlib import Path
import re
import pandas as pd

DATA = Path("data/ISL_CSLRT_Corpus")
CSV_DIR = DATA / "corpus_csv_files"
VIDEO_XLSX = CSV_DIR / "ISL_CSLRT_Corpus details.xlsx"
GLOSS_CSV = CSV_DIR / "ISL Corpus sign glosses.csv"
OUTPUT = Path("data/manifest.csv")
REPORT = Path("data/manifest_report.txt")

def norm(value) -> str:
    value = str(value or "").strip().lower()
    value = re.sub(r"\s+", " ", value)
    return value

def resolve_excel_path(raw: str) -> Path:
    # Excel paths use backslashes and include the corpus folder as a prefix.
    clean = str(raw).strip().replace("\\", "/")
    parts = [p for p in clean.split("/") if p]
    # Find path from known folder name onward, so absolute prefixes are irrelevant.
    try:
        i = next(i for i, p in enumerate(parts) if p.lower() == "isl_cslrt_corpus")
        rel = Path(*parts[i + 1:])
    except StopIteration:
        rel = Path(*parts)
    return DATA / rel

def main():
    for p in (VIDEO_XLSX, GLOSS_CSV):
        if not p.exists():
            raise SystemExit(f"Required file missing: {p}")

    video_df = pd.read_excel(VIDEO_XLSX, sheet_name="Sheet1")
    video_df = video_df.dropna(subset=["Sentences", "File location"])
    gloss_df = pd.read_csv(GLOSS_CSV).dropna(subset=["Sentence", "SIGN GLOSSES"])

    # Normalize labels but preserve the original gloss text.
    gloss_df["sentence_key"] = gloss_df["Sentence"].map(norm)
    # If duplicates exist, retain the first non-empty mapping and report them.
    gloss_map = {}
    for _, row in gloss_df.iterrows():
        key = row["sentence_key"]
        gloss = str(row["SIGN GLOSSES"]).strip()
        if key and gloss and key not in gloss_map:
            gloss_map[key] = gloss

    rows, missing_files, missing_glosses = [], [], []
    for _, row in video_df.iterrows():
        sentence = str(row["Sentences"]).strip()
        path = resolve_excel_path(row["File location"])
        if not path.exists():
            # Case-insensitive filename recovery is useful for MP4/.mp4 variations.
            parent = path.parent
            if parent.exists():
                matches = [p for p in parent.iterdir() if p.name.lower() == path.name.lower()]
                if matches:
                    path = matches[0]
        if not path.exists():
            missing_files.append((sentence, str(row["File location"]), str(path)))
            continue

        gloss = gloss_map.get(norm(sentence))
        if not gloss:
            missing_glosses.append(sentence)
            continue

        rows.append({
            "video_path": path.as_posix(),
            "text": gloss.upper(),
            "sentence": sentence,
            "signer_id": "",  # Corpus workbook shown so far does not expose signer IDs.
            "split": "unassigned",
        })

    out = pd.DataFrame(rows, columns=["video_path", "text", "sentence", "signer_id", "split"])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT, index=False)

    lines = [
        "SignBridge AI dataset manifest report",
        f"Corpus root exists: {DATA.exists()}",
        f"Rows in video workbook: {len(video_df)}",
        f"Gloss mapping rows: {len(gloss_df)}",
        f"Unique normalized gloss sentence keys: {len(gloss_map)}",
        f"Valid video+gloss rows written: {len(out)}",
        f"Missing video paths: {len(missing_files)}",
        f"Missing gloss mappings: {len(missing_glosses)}",
        "",
        "NOTE: signer_id is blank because the inspected workbook did not expose signer IDs.",
        "Do not claim signer-independent evaluation until signer IDs are sourced.",
        "",
        "First missing video paths:",
    ]
    lines += [f"  sentence={s!r} excel_path={e!r} resolved={r!r}" for s, e, r in missing_files[:25]]
    lines += ["", "First sentences without gloss mappings:"]
    lines += [f"  {s}" for s in missing_glosses[:25]]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"\nManifest: {OUTPUT}")
    print(f"Report:   {REPORT}")

if __name__ == "__main__":
    main()
