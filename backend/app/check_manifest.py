"""Quickly validate the generated manifest. Run from backend/."""
from pathlib import Path
import pandas as pd

p = Path("data/manifest.csv")
if not p.exists():
    raise SystemExit("Manifest missing. Run: python -m app.build_manifest")
df = pd.read_csv(p).fillna("")
print("Rows:", len(df))
print("Columns:", list(df.columns))
print("Unique sentences:", df["sentence"].nunique() if "sentence" in df else "n/a")
print("Unique gloss sequences:", df["text"].nunique() if "text" in df else "n/a")
print("\nSample rows:")
print(df.head(10).to_string(index=False))
print("\nSplit counts:")
print(df["split"].value_counts(dropna=False).to_string())
print("\nExisting video paths:", sum(Path(x).exists() for x in df["video_path"]))
