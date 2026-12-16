"""
download_datasets.py
====================
CLI entry point to download, verify, extract, and manifest permitted SIGNIFY datasets.
"""

import argparse
from dataset_manager import DATASET_REGISTRY, DatasetManager


def main():
    parser = argparse.ArgumentParser(description="SIGNIFY Dataset Download Manager")
    parser.add_argument(
        "--datasets",
        nargs="*",
        choices=list(DATASET_REGISTRY.keys()),
        default=None,
        help="Specific dataset keys to download (default: all configured sources).",
    )
    parser.add_argument(
        "--max-fs-videos",
        type=int,
        default=0,
        help="Optional cap on ISL-Fingerspelling video clips (0 = download all).",
    )
    args = parser.parse_args()

    mgr = DatasetManager()
    summary = mgr.download_all(targets=args.datasets, max_fs_videos=args.max_fs_videos)

    print("\n" + "=" * 65)
    print("  SIGNIFY Dataset Manifest Summary")
    print("=" * 65)
    for key, info in summary["datasets"].items():
        print(
            f"  - {key:20s} | dl={info['download_status']:28s} | "
            f"imgs={info['number_of_images']:6d} | vids={info['number_of_videos']:5d} | "
            f"labels={info['number_of_labels']:4d}"
        )
    print("=" * 65)
    print(f"Manifest saved to: {mgr.manifest_json_path}")


if __name__ == "__main__":
    main()
