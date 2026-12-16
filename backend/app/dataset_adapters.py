"""
dataset_adapters.py
===================
Dataset adapter architecture for Indian Sign Language (ISL) corpora.

Provides extensible base interfaces and implementations for:
1. ISL-CSLRT Continuous Sign Language Corpus (frame-based sentences & word-level)
2. AI4Bharat INCLUDE Isolated Sign Language Dataset (modular adapter for future integration)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


@dataclass
class StandardSignSample:
    """Standardized representation of an ISL sign sample across different datasets."""
    sample_id: str
    dataset_source: str
    task_type: str  # 'continuous_cslr' or 'isolated_islr'
    raw_label: str
    cleaned_gloss_tokens: List[str]
    frame_paths: List[Path]
    video_path: Optional[Path] = None
    signer_id: Optional[str] = None
    split: str = "train"
    metadata: Dict = field(default_factory=dict)


class BaseISLDatasetAdapter(ABC):
    """Abstract base class for all ISL dataset adapters."""

    def __init__(self, dataset_dir: Path):
        p = Path(dataset_dir)
        if not p.exists() and (Path("backend") / p).exists():
            p = Path("backend") / p
        elif not p.exists() and p.parts and p.parts[0] == "backend":
            sub_p = Path(*p.parts[1:])
            if sub_p.exists():
                p = sub_p
        self.dataset_dir = p

    @abstractmethod
    def validate_source(self) -> bool:
        """Verify required source files and directory structure exist."""
        pass

    @abstractmethod
    def load_samples(self) -> List[StandardSignSample]:
        """Load and return all standardized sign samples from the dataset."""
        pass

    @abstractmethod
    def get_license_info(self) -> Dict[str, str]:
        """Return license, attribution, and usage terms for this dataset."""
        pass


class ISLCSLRTAdapter(BaseISLDatasetAdapter):
    """
    Adapter for the ISL-CSLRT Continuous Sign Language Corpus.
    Task: Continuous Sign Language Recognition (CSLR).
    """

    def validate_source(self) -> bool:
        xlsx = self.dataset_dir / "corpus_csv_files" / "ISL_CSLRT_Corpus_frame_details.xlsx"
        gloss = self.dataset_dir / "corpus_csv_files" / "ISL Corpus sign glosses.csv"
        frames = self.dataset_dir / "Frames_Sentence_Level"
        return xlsx.is_file() and gloss.is_file() and frames.is_dir()

    def get_license_info(self) -> Dict[str, str]:
        return {
            "name": "ISL-CSLRT Corpus",
            "license": "Research Use Only (Academic ISL Corpus)",
            "task": "Continuous Sign Language Recognition (CSLR)",
            "modalities": "Sentence-level frames, Word-level frames, Videos",
        }

    def load_samples(self) -> List[StandardSignSample]:
        from app.prepare_frame_data import (
            apply_sentence_alias,
            clean_gloss_sequence,
            clean_sentence,
            load_and_group_annotations,
        )

        xlsx = self.dataset_dir / "corpus_csv_files" / "ISL_CSLRT_Corpus_frame_details.xlsx"
        gloss = self.dataset_dir / "corpus_csv_files" / "ISL Corpus sign glosses.csv"

        seqs, _, _ = load_and_group_annotations(xlsx, gloss, self.dataset_dir)
        samples = []
        for s in seqs:
            samples.append(
                StandardSignSample(
                    sample_id=s.sequence_id,
                    dataset_source="ISL-CSLRT",
                    task_type="continuous_cslr",
                    raw_label=s.sentence_raw,
                    cleaned_gloss_tokens=s.gloss_tokens,
                    frame_paths=s.frame_paths,
                    signer_id=s.group_id,
                    split=s.split,
                    metadata={"sentence_clean": s.sentence_clean},
                )
            )
        return samples


class INCLUDEAdapter(BaseISLDatasetAdapter):
    """
    Adapter for the AI4Bharat INCLUDE dataset.
    Task: Isolated Sign Language Recognition (ISLR).
    Source: https://huggingface.co/datasets/ai4bharat/INCLUDE
    """

    def validate_source(self) -> bool:
        # Checks if INCLUDE directory and metadata CSV exist
        metadata_csv = self.dataset_dir / "INCLUDE_metadata.csv"
        videos_dir = self.dataset_dir / "videos"
        return metadata_csv.is_file() and videos_dir.is_dir()

    def get_license_info(self) -> Dict[str, str]:
        return {
            "name": "AI4Bharat INCLUDE",
            "license": "Creative Commons Attribution 4.0 (CC-BY 4.0)",
            "task": "Isolated Sign Language Recognition (ISLR)",
            "classes": "263 isolated word/phrase categories",
            "paper": "INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition (ACM MM 2020)",
        }

    def load_samples(self) -> List[StandardSignSample]:
        """
        Loads isolated video samples and maps them to standardized samples.
        Note: INCLUDE is isolated word-level recognition, requiring an isolated
        classifier or CTC sequence framing with single-token targets.
        """
        metadata_csv = self.dataset_dir / "INCLUDE_metadata.csv"
        if not metadata_csv.exists():
            return []

        df = pd.read_csv(metadata_csv)
        samples = []
        for idx, row in df.iterrows():
            word = str(row.get("Word", "")).strip().upper()
            rel_path = str(row.get("Video Path", "")).strip()
            video_file = self.dataset_dir / rel_path

            samples.append(
                StandardSignSample(
                    sample_id=f"include_{idx:05d}",
                    dataset_source="AI4Bharat-INCLUDE",
                    task_type="isolated_islr",
                    raw_label=word,
                    cleaned_gloss_tokens=[word] if word else [],
                    frame_paths=[],
                    video_path=video_file if video_file.exists() else None,
                    signer_id=str(row.get("Signer", "")),
                    split=str(row.get("Split", "train")).lower(),
                    metadata={"category": str(row.get("Category", ""))},
                )
            )
        return samples
