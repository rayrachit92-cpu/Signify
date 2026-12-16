
from pathlib import Path
import pandas as pd
import random

MANIFEST = Path("data/manifest.csv")
SEED = 42

def main():
    if not MANIFEST.exists():
        raise SystemExit("manifest.csv not found. Run the manifest builder first.")

    df = pd.read_csv(MANIFEST).fillna("")

    required = {"video_path", "text", "sentence"}
    if not required.issubset(df.columns):
        raise SystemExit(f"Missing columns: {required - set(df.columns)}")

    # Keep only samples whose video paths exist.
    df = df[df["video_path"].map(lambda p: Path(p).is_file())].copy()
    df["split"] = "train"

    rng = random.Random(SEED)

    # Allocate each sentence's recordings across the splits.
    # This is a provisional video-level split, not a signer-independent split.
    for _, indices in df.groupby("sentence").groups.items():
        indices = list(indices)
        rng.shuffle(indices)
        n = len(indices)

        if n >= 3:
            n_val = max(1, round(n * 0.15))
            n_test = max(1, round(n * 0.15))

            # Always leave at least one training example.
            while n_val + n_test >= n:
                if n_test >= n_val and n_test > 1:
                    n_test -= 1
                elif n_val > 1:
                    n_val -= 1
                else:
                    break

            for i in indices[:n_val]:
                df.loc[i, "split"] = "val"

            for i in indices[n_val:n_val + n_test]:
                df.loc[i, "split"] = "test"

    df.to_csv(MANIFEST, index=False)

    print("Dataset split complete.")
    print("Total samples:", len(df))
    print("\nSplit counts:")
    print(df["split"].value_counts().to_string())

    print("\nUnique sentences per split:")
    print(df.groupby("split")["sentence"].nunique().to_string())

    print("\nManifest saved to:", MANIFEST)

if __name__ == "__main__":
    main()
