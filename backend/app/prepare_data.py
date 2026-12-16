import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd


def extract_features(result):
    """Return 126 values: 21 relative XYZ points for each of two hands."""
    output = []

    # Keep the detector's hand order; pad missing hands with zeros.
    for hand in result.hand_landmarks[:2]:
        wrist = hand[0]
        for point in hand:
            output.extend([
                point.x - wrist.x,
                point.y - wrist.y,
                point.z - wrist.z,
            ])

    while len(output) < 126:
        output.extend([0.0] * 63)

    return output[:126]


def video_features(video_path, max_frames, model_path):
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        print("Cannot open video:", video_path)
        return np.empty((0, 126), dtype=np.float32)

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(model_path)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
    )

    features = []

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            while len(features) < max_frames:
                ok, frame = capture.read()
                if not ok:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb,
                )
                result = detector.detect(image)
                features.append(extract_features(result))
    finally:
        capture.release()

    return np.asarray(features, dtype=np.float32)


def resolve_video_path(value):
    path = Path(str(value)).expanduser()

    if path.is_absolute():
        return path

    # Manifest paths such as data/ISL_CSLRT_Corpus/... are
    # already relative to the backend directory.
    if path.exists():
        return path

    # Fallback for older manifests containing paths relative to data/raw.
    fallback = Path("data/raw") / path
    if fallback.exists():
        return fallback

    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--output", default="data/isl_ctc.npz")
    parser.add_argument("--vocab", default="data/vocab.json")
    parser.add_argument("--max-frames", type=int, default=180)
    parser.add_argument(
        "--model",
        default="models/hand_landmarker.task",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only the first N rows for testing; 0 means all rows.",
    )
    args = parser.parse_args()

    manifest = Path(args.manifest)
    model_path = Path(args.model)

    if not manifest.exists():
        raise SystemExit(f"Manifest not found: {manifest}")

    if not model_path.exists() or model_path.stat().st_size == 0:
        raise SystemExit(
            f"Hand landmark model not found or empty: {model_path}"
        )

    df = pd.read_csv(manifest).fillna("")
    required = {"video_path", "text", "signer_id", "split"}

    if not required.issubset(df.columns):
        raise SystemExit(f"Manifest must contain columns: {sorted(required)}")

    if args.limit > 0:
        df = df.head(args.limit)

    rows = []

    for _, row in df.iterrows():
        video_path = resolve_video_path(row["video_path"])

        if not video_path.is_file():
            print("Missing video:", video_path)
            continue

        tokens = str(row["text"]).strip().upper().split()
        if not tokens:
            print("Skipping empty label:", video_path.name)
            continue

        try:
            sequence = video_features(
                video_path,
                args.max_frames,
                model_path,
            )
        except Exception as exc:
            print(f"Failed: {video_path.name}: {exc}")
            continue

        if len(sequence) < 2 or len(tokens) >= len(sequence):
            print("Skipping short/unusable video:", video_path.name)
            continue

        rows.append((
            sequence,
            tokens,
            str(row["signer_id"]),
            str(row["split"]).lower(),
        ))
        print(
            f"Processed {video_path.name}: "
            f"frames={len(sequence)}, tokens={len(tokens)}"
        )

    if not rows:
        raise SystemExit("No videos processed. Check the model and video paths.")

    vocabulary = sorted({
        token
        for _, tokens, _, _ in rows
        for token in tokens
    })
    token_ids = {token: index + 1 for index, token in enumerate(vocabulary)}

    lengths = [len(sequence) for sequence, _, _, _ in rows]
    max_length = max(lengths)

    features = np.zeros(
        (len(rows), max_length, 126),
        dtype=np.float32,
    )

    for index, (sequence, _, _, _) in enumerate(rows):
        features[index, :len(sequence)] = sequence

    targets = [
        np.asarray([token_ids[token] for token in tokens], dtype=np.int64)
        for _, tokens, _, _ in rows
    ]

    Path(args.vocab).parent.mkdir(parents=True, exist_ok=True)
    Path(args.vocab).write_text(json.dumps(vocabulary, indent=2))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        features=features,
        input_lengths=np.asarray(lengths),
        targets=np.concatenate(targets),
        target_lengths=np.asarray([len(target) for target in targets]),
        splits=np.asarray([split for _, _, _, split in rows]),
        signers=np.asarray([signer for _, _, signer, _ in rows]),
    )

    print(f"\nSaved {len(rows)} video sequences.")
    print(f"Feature array shape: {features.shape}")
    print(f"Vocabulary size: {len(vocabulary)}")
    print(f"Features saved to: {args.output}")
    print(f"Vocabulary saved to: {args.vocab}")
    print(
        "Note: these are hand landmarks only. "
        "This is a baseline, not a complete ISL recognition system."
    )


if __name__ == "__main__":
    main()
