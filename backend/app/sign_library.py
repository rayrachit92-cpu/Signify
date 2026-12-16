"""
sign_library.py
===============
Curated Local Sign-Video Library & Multi-Stage Offline Speech-to-Sign Translator.

Implements the 6-stage offline translation pipeline:
1. Consumes offline Vosk ASR transcript (or user-edited sentence).
2. Normalizes case, punctuation, whitespace, contractions, and ASR variants.
3. Stage 3 — Exact Dataset Match (highest priority) against curated ISL sentences.
4. Stage 4 — English-to-ISL Gloss Sequence Fallback with linguistic normalization
   (longest phrase match, inflection lemmatization, safe filler filtering).
5. Stage 5 — Matches each gloss to verified H.264 single/short-gloss video clips
   inside `Videos_Sentence_Level/` and builds a sequential playback playlist.
6. Stage 6 — Honest Missing-Vocabulary reporting (`EXACT DATASET MATCH`,
   `GLOSS-BASED TRANSLATION`, `PARTIAL TRANSLATION`, `UNSUPPORTED VOCABULARY`),
   never fabricating clips or playing unrelated sentences as exact matches.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import pandas as pd

from .database import BACKEND_DIR, SignifyDatabase

CORPUS_DIR = BACKEND_DIR / "data" / "ISL_CSLRT_Corpus"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
BROWSER_SAFE_CODECS = {"h264", "avc1", "vp80", "vp90", "av01"}

# English grammatical fillers safely omitted during ISL gloss fallback
GRAMMAR_FILLERS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "being",
    "of", "to", "for", "with", "into", "at", "by", "in", "on", "that", "it",
    "this", "these", "those", "will", "would", "shall", "should", "could", "can",
    "do", "did", "does", "so", "very", "please", "some", "any", "got", "get",
    "have", "has", "had", "my", "your", "his", "her", "our", "their",
    "i", "you", "he", "she", "we", "they", "me", "him", "us", "them",
    "and", "or", "but", "feel", "feels", "feeling", "am", "m", "s", "re",
}

# Preserve meaningful negation & content tokens even if short
NEGATION_TOKENS = {"not", "no", "never", "cannot", "dont"}


def normalize_phrase(text: str) -> str:
    s = str(text or "").strip().lower()
    contractions = {
        "don't": "do not",
        "dont": "do not",
        "didn't": "did not",
        "didnt": "did not",
        "doesn't": "does not",
        "can't": "cannot",
        "cant": "cannot",
        "won't": "will not",
        "wont": "will not",
        "wouldn't": "would not",
        "couldn't": "could not",
        "shouldn't": "should not",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "haven't": "have not",
        "hasn't": "has not",
        "i'm": "i am",
        "im": "i am",
        "i've": "i have",
        "i'll": "i will",
        "it's": "it is",
        "what's": "what is",
        "whats": "what is",
        "where's": "where is",
        "who's": "who is",
        "how's": "how is",
        "you're": "you are",
        "we're": "we are",
        "they're": "they are",
        "he's": "he is",
        "she's": "she is",
        "let's": "let us",
        "wanna": "want to",
        "gonna": "going to",
        "collegeschool": "college school",
    }
    for k, v in contractions.items():
        s = re.sub(rf"\b{k}\b", v, s)
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


SPOKEN_SYNONYMS: Dict[str, str] = {
    "hi how are you doing": "hi how are you",
    "hello how are you": "hi how are you",
    "how are you": "hi how are you",
    "how do you do": "hi how are you",
    "what is up": "how are things",
    "thanks": "thank you so much",
    "thank you": "thank you so much",
    "need water": "i need water",
    "water please": "i need water",
    "please bring me water": "bring water for me",
    "give me water": "bring water for me",
    "get me some water": "bring water for me",
    "how can i assist you": "how can i help you",
    "can i assist you": "can i help you",
    "i am very hungry": "i am hungry",
    "no worries": "do not worry",
    "please repeat": "can you repeat that please",
    "say that again": "can you repeat that please",
    "talk slower": "could you please talk slower",
    "speak slowly": "could you please talk slower",
    "nice to meet u": "nice to meet you",
    "what is your name": "my name is xxxxxxxx",
}

# Safe morphological / word-form normalization onto actual verified corpus stems
WORD_TO_GLOSS_STEM: Dict[str, str] = {
    "abused": "abuse",
    "abusing": "abuse",
    "agreed": "agree",
    "agreeing": "agree",
    "angering": "angry",
    "angrily": "angry",
    "beds": "bed",
    "boring": "bored",
    "caring": "care",
    "cared": "care",
    "colder": "cold",
    "combing": "comb",
    "combed": "comb",
    "congratulate": "congratulations",
    "congrats": "congratulations",
    "cry": "crying",
    "cried": "crying",
    "cries": "crying",
    "daring": "dare",
    "dared": "dare",
    "different": "difference",
    "disappoint": "disappointed",
    "disappointing": "disappointed",
    "enjoying": "enjoy",
    "foods": "food",
    "friends": "friend",
    "happens": "happen",
    "happening": "happen",
    "hated": "hate",
    "hating": "hate",
    "hearts": "heart",
    "helping": "help",
    "helped": "help",
    "helps": "help",
    "hurting": "hurt",
    "hurts": "hurt",
    "leaving": "leave",
    "left": "leave",
    "loving": "love",
    "loved": "love",
    "loves": "love",
    "means": "mean",
    "meaning": "mean",
    "medicines": "medicine",
    "pouring": "pour",
    "poured": "pour",
    "promised": "promise",
    "promising": "promise",
    "rooms": "room",
    "serving": "serve",
    "served": "serve",
    "shirts": "shirt",
    "sit": "sitting",
    "sat": "sitting",
    "sleeping": "sleep",
    "slept": "sleep",
    "sleeps": "sleep",
    "soft": "softly",
    "stop": "stopped",
    "stopping": "stopped",
    "thing": "things",
    "times": "time",
    "trains": "train",
    "trusting": "trust",
    "trusted": "trust",
    "trusts": "trust",
    "true": "truth",
    "understanding": "understand",
    "understood": "understand",
    "ways": "way",
    "welcoming": "welcome",
    "welcomed": "welcome",
    "worried": "worry",
    "worrying": "worry",
    "worries": "worry",
    "happy": "very happy",
    "sorry": "sorry hear",
    "thank": "fine thank",
    "school": "school college",
    "college": "college school",
}


def inspect_video_clip(path: Path) -> Tuple[bool, str, float, int, int]:
    """Return (is_browser_h264, codec, duration_sec, width, height)."""
    if not path.is_file() or path.stat().st_size <= 1024:
        return False, "missing", 0.0, 0, 0
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return False, "unopenable", 0.0, 0, 0
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).strip("\x00")
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if frames <= 0 or w <= 0 or h <= 0:
        return False, codec or "empty", 0.0, w, h
    dur = round(float(frames / fps), 2) if fps and fps > 0 else 0.0
    is_safe = codec.lower() in BROWSER_SAFE_CODECS
    return is_safe, codec.lower(), dur, w, h


def _clean_clip_stem(vp: Path) -> str:
    stem = re.sub(r"\s*\(\d+\)\s*$", "", vp.stem).strip().lower()
    stem = re.sub(r"\s+\d+$", "", stem).strip()
    return normalize_phrase(stem)


class SignVideoLibrary:
    def __init__(self, db: SignifyDatabase, corpus_dir: Path = CORPUS_DIR):
        self.db = db
        self.corpus_dir = Path(corpus_dir)
        self._gesture_lib = None

    def _get_gesture_lib(self):
        if self._gesture_lib is None:
            from .gesture_library import GestureAnimationLibrary
            self._gesture_lib = GestureAnimationLibrary()
        return self._gesture_lib

    def _lookup_stick_figures_for_phrase(self, phrase: str, gloss_tokens: List[str]) -> List[Dict[str, Any]]:
        """Collect verified stick-figure animation entries for a sentence or its tokens."""
        glib = self._get_gesture_lib()
        direct = glib.lookup_gesture(phrase)
        if direct is not None:
            return [direct]
        out: List[Dict[str, Any]] = []
        seen = set()
        for tok in gloss_tokens:
            g = glib.lookup_gesture(tok)
            if g is not None and g["gesture_id"] not in seen:
                seen.add(g["gesture_id"])
                out.append(g)
        return out

    def index_local_corpus(self, validate_videos: bool = True, clear_existing: bool = True) -> Dict[str, int]:
        """
        Scan `ISL_CSLRT_Corpus/Videos_Sentence_Level/` and verify every clip's codec.
        Indexes:
        1. `category="sentence"`: top H.264 sentence clips per folder.
        2. `category="gloss"` / `"short_phrase"`: verified H.264 single-word & 2-3 word
           sub-clips extracted from filenames inside sentence folders (so new composed
           sentences can chain verified ISL gloss clips sequentially).
        """
        videos_root = self.corpus_dir / "Videos_Sentence_Level"
        gloss_csv = self.corpus_dir / "corpus_csv_files" / "ISL Corpus sign glosses.csv"
        if not videos_root.exists():
            return {"indexed": 0, "verified": 0, "unsupported_codec": 0, "gloss_clips": 0}

        if clear_existing:
            with self.db.connect() as conn:
                conn.execute("DELETE FROM sign_video_library")

        gloss_map: Dict[str, str] = {}
        if gloss_csv.exists():
            df = pd.read_csv(gloss_csv)
            for _, r in df.iterrows():
                norm = normalize_phrase(str(r.get("Sentence", "")))
                gloss = str(r.get("SIGN GLOSSES", "")).strip()
                if norm:
                    gloss_map[norm] = gloss

        indexed = 0
        verified = 0
        unsupported = 0
        gloss_clips_count = 0
        indexed_rel_paths = set()

        # Best single/short gloss clip seen across corpus
        best_subclip_by_stem: Dict[str, Tuple[int, Path, float]] = {}

        for sent_dir in sorted(d for d in videos_root.iterdir() if d.is_dir() and not d.name.startswith(".")):
            norm_phrase = normalize_phrase(sent_dir.name)
            gloss_label = gloss_map.get(norm_phrase, norm_phrase.upper())
            meaning = sent_dir.name.strip().capitalize()

            clips = sorted(
                p for p in sent_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith(".")
            )
            if not clips:
                continue

            h264_candidates: List[Tuple[int, Path, float]] = []
            for vp in clips:
                is_safe, codec, dur, w, h = inspect_video_clip(vp)
                rel = str(vp.relative_to(BACKEND_DIR))
                if is_safe:
                    stem = _clean_clip_stem(vp)
                    toks = stem.split()
                    is_single_or_short_subclip = bool(
                        stem and not stem.startswith("mvi_") and stem != norm_phrase and 1 <= len(toks) <= 3
                    )
                    if is_single_or_short_subclip:
                        # Reserve standalone single/short subclips for gloss dictionary first
                        g_score = w + (2000 if len(toks) == 1 else 0)
                        prev = best_subclip_by_stem.get(stem)
                        if prev is None or g_score > prev[0]:
                            best_subclip_by_stem[stem] = (g_score, vp, dur)

                    sent_match_bonus = 10000 if (norm_phrase in stem or stem == norm_phrase or stem.startswith("mvi_")) else (
                        0 if is_single_or_short_subclip else 5000
                    )
                    h264_candidates.append((sent_match_bonus + w, vp, dur))
                else:
                    unsupported += 1
                    if rel not in indexed_rel_paths:
                        indexed_rel_paths.add(rel)
                        self.db.upsert_sign_video({
                            "gloss_label": gloss_label,
                            "meaning": meaning,
                            "category": "sentence",
                            "normalized_phrase": norm_phrase,
                            "video_filename": vp.name,
                            "relative_path": rel,
                            "source": "ISL-CSLRT Corpus (SASTRA / Mendeley)",
                            "licence": "CC-BY-4.0 Research Use",
                            "validation_status": f"unsupported_codec_{codec}",
                            "duration_sec": dur,
                        })
                        indexed += 1

            h264_candidates.sort(key=lambda item: item[0], reverse=True)
            # Only take the best full sentence clip(s); avoid swallowing single-word subclips into sentence category
            full_sent_only = [
                c for c in h264_candidates
                if _clean_clip_stem(c[1]) == norm_phrase or len(_clean_clip_stem(c[1]).split()) > 3 or _clean_clip_stem(c[1]).startswith("mvi_")
            ]
            chosen_sentence_clips = full_sent_only[:2] if full_sent_only else h264_candidates[:1]
            for _, vp, dur in chosen_sentence_clips:
                rel = str(vp.relative_to(BACKEND_DIR))
                if rel in indexed_rel_paths:
                    continue
                indexed_rel_paths.add(rel)
                self.db.upsert_sign_video({
                    "gloss_label": gloss_label,
                    "meaning": meaning,
                    "category": "sentence",
                    "normalized_phrase": norm_phrase,
                    "video_filename": vp.name,
                    "relative_path": rel,
                    "source": "ISL-CSLRT Corpus (SASTRA / Mendeley)",
                    "licence": "CC-BY-4.0 Research Use",
                    "validation_status": "verified",
                    "duration_sec": dur,
                })
                verified += 1
                indexed += 1

        # Insert individual verified gloss & short-phrase sub-clips
        for stem, (_, vp, dur) in sorted(best_subclip_by_stem.items()):
            rel = str(vp.relative_to(BACKEND_DIR))
            cat = "gloss" if len(stem.split()) == 1 else "short_phrase"
            if rel in indexed_rel_paths:
                continue
            indexed_rel_paths.add(rel)
            self.db.upsert_sign_video({
                "gloss_label": stem.upper(),
                "meaning": stem.capitalize(),
                "category": cat,
                "normalized_phrase": stem,
                "video_filename": vp.name,
                "relative_path": rel,
                "source": "ISL-CSLRT Corpus (Extracted Gloss Clip)",
                "licence": "CC-BY-4.0 Research Use",
                "validation_status": "verified",
                "duration_sec": dur,
            })
            verified += 1
            gloss_clips_count += 1
            indexed += 1

        return {
            "indexed": indexed,
            "verified": verified,
            "gloss_clips": gloss_clips_count,
            "unsupported_codec": unsupported,
        }

    def _build_gloss_fallback(
        self,
        canonical: str,
        raw: str,
        by_sentence: Dict[str, Dict[str, Any]],
        by_gloss: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Stages 4–6 with 4-Priority Fallback:
          Priority 2: Verified individual/short-phrase H.264 gloss videos
          Priority 3: Verified ISL stick-figure gesture animations (from real signer landmarks)
          Priority 4: Honest unsupported-word reporting (never fabricating signs)
        """
        glib = self._get_gesture_lib()

        # Check if full normalized phrase has a verified corpus stick-figure (e.g., FMP4-only sentences)
        full_phrase_gesture = glib.lookup_gesture(canonical) or glib.lookup_gesture(raw)
        if full_phrase_gesture is not None:
            gloss_seq = [g.strip() for g in full_phrase_gesture["isl_gloss"].split() if g.strip()]
            return {
                "matched": True,
                "match_type": "stick_figure_sentence",
                "fallback_priority": 3,
                "translation_status": "STICK-FIGURE FALLBACK",
                "translation_method": "Verified ISL Stick-Figure Fallback",
                "score": 1.0,
                "input_text": raw,
                "normalized_text": canonical,
                "gloss_sequence": gloss_seq,
                "gloss_items": [
                    {
                        "gloss": full_phrase_gesture["isl_gloss"],
                        "meaning": full_phrase_gesture["english_meaning"],
                        "available": True,
                        "display_mode": "stick_figure",
                        "video_url": None,
                        "stick_figure": full_phrase_gesture,
                    }
                ],
                "playlist": [],
                "stick_figure_sequence": [full_phrase_gesture],
                "clip": None,
                "video_url": None,
                "message": f"No playable H.264 video available; showing verified ISL stick-figure gesture for \"{full_phrase_gesture['english_meaning']}\".",
                "unsupported_words": [],
                "suggestions": [],
            }

        words = canonical.split()
        i = 0
        # tuple: (gloss_tok, clip_or_none, stick_figure_or_none)
        matched_segments: List[Tuple[str, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]] = []
        unsupported_words: List[str] = []

        # Combine gloss dictionary + short 1..3-word sentence phrases (avoid long sentences for single words)
        gloss_lookup: Dict[str, Dict[str, Any]] = dict(by_gloss)
        for p_phrase, clip in by_sentence.items():
            if len(p_phrase.split()) <= 3 and p_phrase not in gloss_lookup:
                gloss_lookup[p_phrase] = clip

        # Normalize token stream into gloss candidates using greedy 3/2/1-gram lookup
        while i < len(words):
            matched_chunk = False
            for span in (3, 2):
                if i + span <= len(words):
                    phrase_slice = " ".join(words[i : i + span])
                    if phrase_slice in gloss_lookup:
                        clip = gloss_lookup[phrase_slice]
                        sf = glib.lookup_gesture(phrase_slice) or glib.lookup_gesture(clip["normalized_phrase"])
                        matched_segments.append((clip["gloss_label"], clip, sf))
                        i += span
                        matched_chunk = True
                        break
                    sf_phrase = glib.lookup_gesture(phrase_slice)
                    if sf_phrase is not None:
                        matched_segments.append((sf_phrase["isl_gloss"], None, sf_phrase))
                        i += span
                        matched_chunk = True
                        break
            if matched_chunk:
                continue

            w = words[i]
            i += 1

            # Allow pronouns like "i"/"you" if no filler skip needed? Wait: keep grammar filler skip for
            # auxiliary English words when they don't carry standalone glosses in fallback mode
            if w in GRAMMAR_FILLERS and w not in NEGATION_TOKENS and w not in gloss_lookup:
                continue

            mapped_stem = WORD_TO_GLOSS_STEM.get(w, w)
            # Priority 2: Verified individual H.264 gloss clip
            if mapped_stem in gloss_lookup:
                clip = gloss_lookup[mapped_stem]
                sf = glib.lookup_gesture(w) or glib.lookup_gesture(mapped_stem)
                matched_segments.append((clip["gloss_label"], clip, sf))
            elif w in gloss_lookup:
                clip = gloss_lookup[w]
                sf = glib.lookup_gesture(w)
                matched_segments.append((clip["gloss_label"], clip, sf))
            else:
                # Priority 3: Verified Stick-Figure Animation from ISL-CSLRT
                sf = glib.lookup_gesture(w) or glib.lookup_gesture(mapped_stem)
                if sf is not None:
                    matched_segments.append((sf["isl_gloss"], None, sf))
                else:
                    # Priority 4: Genuinely unsupported token — never invent fake animation
                    gloss_tok = w.upper()
                    if gloss_tok not in unsupported_words and w not in unsupported_words:
                        unsupported_words.append(w)
                    matched_segments.append((gloss_tok, None, None))

        playlist: List[Dict[str, Any]] = []
        stick_figure_sequence: List[Dict[str, Any]] = []
        gloss_items: List[Dict[str, Any]] = []
        gloss_sequence: List[str] = []
        seen_clip_ids: List[int] = []
        seen_gesture_ids: List[str] = []

        for gloss_tok, clip, sf in matched_segments:
            gloss_sequence.append(gloss_tok)
            if clip is not None:
                item = {
                    "clip_id": clip["clip_id"],
                    "gloss": gloss_tok,
                    "meaning": clip["meaning"],
                    "video_filename": clip["video_filename"],
                    "video_url": f"/api/videos/{clip['clip_id']}",
                    "duration_sec": clip["duration_sec"],
                    "category": clip.get("category", "gloss"),
                    "display_mode": "video",
                    "stick_figure": sf,
                    "available": True,
                }
                gloss_items.append(item)
                if not seen_clip_ids or seen_clip_ids[-1] != clip["clip_id"]:
                    playlist.append(item)
                    seen_clip_ids.append(clip["clip_id"])
                if sf is not None and (not seen_gesture_ids or seen_gesture_ids[-1] != sf["gesture_id"]):
                    stick_figure_sequence.append(sf)
                    seen_gesture_ids.append(sf["gesture_id"])
            elif sf is not None:
                item = {
                    "gloss": gloss_tok,
                    "meaning": sf["english_meaning"],
                    "available": True,
                    "display_mode": "stick_figure",
                    "video_url": None,
                    "stick_figure": sf,
                }
                gloss_items.append(item)
                if not seen_gesture_ids or seen_gesture_ids[-1] != sf["gesture_id"]:
                    stick_figure_sequence.append(sf)
                    seen_gesture_ids.append(sf["gesture_id"])
            else:
                gloss_items.append({
                    "gloss": gloss_tok,
                    "meaning": gloss_tok.lower(),
                    "available": False,
                    "display_mode": "unsupported",
                    "video_url": None,
                    "stick_figure": None,
                })

        # Also score sentence suggestions sharing tokens
        q_content = {WORD_TO_GLOSS_STEM.get(t, t) for t in words} - GRAMMAR_FILLERS
        scored_sent: List[Tuple[int, str]] = []
        for s_phrase, s_clip in by_sentence.items():
            s_toks = set(s_phrase.split())
            overlap = len(q_content & s_toks)
            if overlap > 0:
                scored_sent.append((overlap, s_clip["meaning"]))
        scored_sent.sort(key=lambda x: x[0], reverse=True)
        suggestions = [m for _, m in scored_sent[:4]]

        if not playlist and not stick_figure_sequence:
            return {
                "matched": False,
                "match_type": "unsupported",
                "fallback_priority": 4,
                "translation_status": "UNSUPPORTED VOCABULARY",
                "translation_method": "No Match",
                "score": 0.0,
                "input_text": raw,
                "normalized_text": canonical,
                "gloss_sequence": gloss_sequence,
                "gloss_items": gloss_items,
                "playlist": [],
                "stick_figure_sequence": [],
                "clip": None,
                "video_url": None,
                "message": "No verified ISL sign video or stick-figure gesture exists for these words.",
                "unsupported_words": unsupported_words,
                "suggestions": suggestions or [c["meaning"] for c in list(by_sentence.values())[:5]],
            }

        is_complete = len(unsupported_words) == 0
        supported_items = sum(1 for gi in gloss_items if gi["available"])
        stick_only_count = sum(1 for gi in gloss_items if gi.get("display_mode") == "stick_figure")

        if is_complete and stick_only_count == 0:
            status = "GLOSS-BASED TRANSLATION"
            method = "Gloss-Based Fallback"
            prio = 2
            match_type = "gloss_sequence"
        elif is_complete and len(playlist) == 0:
            status = "STICK-FIGURE FALLBACK"
            method = "Verified ISL Stick-Figure Fallback"
            prio = 3
            match_type = "stick_figure_sequence"
        elif is_complete:
            status = "HYBRID VIDEO + STICK-FIGURE"
            method = "Hybrid Gloss Video + Stick-Figure Fallback"
            prio = 3
            match_type = "hybrid_sequence"
        else:
            status = "PARTIAL TRANSLATION"
            method = (
                "Gloss-Based Fallback (Partial + Stick-Figure)"
                if stick_only_count > 0
                else "Gloss-Based Fallback (Partial)"
            )
            prio = 3 if stick_only_count > 0 else 2
            match_type = "partial_gloss_sequence"

        compat_clip = None
        first_video_url = None
        if playlist:
            first_item = playlist[0]
            first_video_url = first_item["video_url"]
            compat_clip = {
                "clip_id": first_item["clip_id"],
                "gloss_label": " ".join(gloss_sequence),
                "meaning": " -> ".join(p["gloss"] for p in playlist),
                "normalized_phrase": canonical,
                "video_filename": first_item["video_filename"],
                "duration_sec": round(sum(float(p.get("duration_sec", 0.0)) for p in playlist), 2),
                "source": "ISL-CSLRT Corpus (Sequential Gloss Playlist)",
                "licence": "CC-BY-4.0 Research Use",
                "category": "gloss_sequence",
            }

        if status == "STICK-FIGURE FALLBACK":
            msg = f"No H.264 sign video found; demonstrating {len(stick_figure_sequence)} verified ISL stick-figure gesture(s)."
        elif status == "HYBRID VIDEO + STICK-FIGURE":
            msg = f"Playing {len(playlist)} verified H.264 clip(s) and {stick_only_count} verified stick-figure fallback(s)."
        elif is_complete:
            msg = f"Constructed {len(playlist)}-clip sequential ISL gloss translation ({' -> '.join(p['gloss'] for p in playlist)})."
        else:
            msg = (
                f"Partial translation: {supported_items} supported item(s); missing verified sign for: {', '.join(unsupported_words)}."
            )

        return {
            "matched": True,
            "match_type": match_type,
            "fallback_priority": prio,
            "translation_status": status,
            "translation_method": method,
            "score": round(supported_items / max(1, supported_items + len(unsupported_words)), 3),
            "input_text": raw,
            "normalized_text": canonical,
            "gloss_sequence": gloss_sequence,
            "gloss_items": gloss_items,
            "playlist": playlist,
            "stick_figure_sequence": stick_figure_sequence,
            "clip": compat_clip,
            "video_url": first_video_url,
            "message": msg,
            "unsupported_words": unsupported_words,
            "suggestions": suggestions,
        }

    def lookup(self, spoken_text: str) -> Dict[str, Any]:
        raw = str(spoken_text or "").strip()
        norm = normalize_phrase(raw)
        if not norm:
            return {
                "matched": False,
                "match_type": "unsupported",
                "translation_status": "UNSUPPORTED VOCABULARY",
                "translation_method": "No Match",
                "score": 0.0,
                "input_text": raw,
                "normalized_text": norm,
                "gloss_sequence": [],
                "gloss_items": [],
                "playlist": [],
                "clip": None,
                "video_url": None,
                "message": "Empty input text.",
                "unsupported_words": [],
                "suggestions": [],
            }

        canonical = SPOKEN_SYNONYMS.get(norm, norm)
        clips = self.db.list_sign_videos(status="verified")
        # Ensure gloss subclips are indexed if DB only has older sentence entries
        has_gloss_clips = any(c.get("category") in ("gloss", "short_phrase") for c in clips)
        if not clips or not has_gloss_clips:
            self.index_local_corpus(validate_videos=True, clear_existing=True)
            clips = self.db.list_sign_videos(status="verified")

        by_sentence: Dict[str, Dict[str, Any]] = {}
        by_gloss: Dict[str, Dict[str, Any]] = {}
        for c in clips:
            clip_path = BACKEND_DIR / c["relative_path"]
            if not clip_path.is_file():
                continue
            np_key = c["normalized_phrase"]
            cat = c.get("category", "sentence")
            if cat in ("gloss", "short_phrase"):
                if np_key not in by_gloss:
                    by_gloss[np_key] = c
            else:
                if np_key not in by_sentence:
                    by_sentence[np_key] = c

        # Stage 3A: Exact curated dataset phrase match (highest priority)
        exact_clip = by_sentence.get(canonical) or by_sentence.get(norm)
        if exact_clip is None and len(canonical.split()) == 1:
            mapped_single = WORD_TO_GLOSS_STEM.get(canonical, canonical)
            exact_clip = by_gloss.get(mapped_single) or by_gloss.get(canonical)

        if exact_clip is not None:
            gloss_seq = [g.strip() for g in exact_clip["gloss_label"].split() if g.strip()]
            sf_seq = self._lookup_stick_figures_for_phrase(canonical, gloss_seq)
            clip_item = {
                "clip_id": exact_clip["clip_id"],
                "gloss": exact_clip["gloss_label"],
                "meaning": exact_clip["meaning"],
                "video_filename": exact_clip["video_filename"],
                "video_url": f"/api/videos/{exact_clip['clip_id']}",
                "duration_sec": exact_clip["duration_sec"],
                "category": exact_clip.get("category", "sentence"),
                "display_mode": "video",
                "stick_figure": sf_seq[0] if sf_seq else None,
                "available": True,
            }
            return {
                "matched": True,
                "match_type": "exact",
                "fallback_priority": 1,
                "translation_status": "EXACT DATASET MATCH",
                "translation_method": "Exact Match",
                "score": 1.0,
                "input_text": raw,
                "normalized_text": canonical,
                "gloss_sequence": gloss_seq,
                "gloss_items": [clip_item],
                "playlist": [clip_item],
                "stick_figure_sequence": sf_seq,
                "clip": exact_clip,
                "video_url": clip_item["video_url"],
                "message": f"Matched verified ISL dataset clip: \"{exact_clip['meaning']}\"",
                "unsupported_words": [],
                "suggestions": [],
            }

        # Stage 3B: High-overlap curated sentence equivalence (e.g., dropped article like "prepare bed")
        q_tokens = set(canonical.split())
        q_content = q_tokens - GRAMMAR_FILLERS or q_tokens
        scored_sent: List[Tuple[float, Dict[str, Any]]] = []
        for phrase, clip in by_sentence.items():
            p_tokens = set(phrase.split())
            p_content = p_tokens - GRAMMAR_FILLERS or p_tokens
            inter = len(q_content & p_content)
            if inter == 0:
                continue
            jaccard = inter / max(len(q_content | p_content), 1)
            coverage = inter / max(len(q_content), 1)
            # Also verify negation consistency so "do not hurt" never matches "hurt" blindly
            q_neg = bool(q_tokens & NEGATION_TOKENS)
            p_neg = bool(p_tokens & NEGATION_TOKENS)
            if q_neg != p_neg:
                continue
            score = 0.65 * jaccard + 0.35 * coverage
            scored_sent.append((score, clip))
        scored_sent.sort(key=lambda x: x[0], reverse=True)

        if scored_sent and scored_sent[0][0] >= 0.85:
            best_score, s_clip = scored_sent[0]
            gloss_seq = [g.strip() for g in s_clip["gloss_label"].split() if g.strip()]
            sf_seq = self._lookup_stick_figures_for_phrase(s_clip["normalized_phrase"], gloss_seq)
            clip_item = {
                "clip_id": s_clip["clip_id"],
                "gloss": s_clip["gloss_label"],
                "meaning": s_clip["meaning"],
                "video_filename": s_clip["video_filename"],
                "video_url": f"/api/videos/{s_clip['clip_id']}",
                "duration_sec": s_clip["duration_sec"],
                "category": "sentence",
                "display_mode": "video",
                "stick_figure": sf_seq[0] if sf_seq else None,
                "available": True,
            }
            return {
                "matched": True,
                "match_type": "exact_equivalent",
                "fallback_priority": 1,
                "translation_status": "EXACT DATASET MATCH",
                "translation_method": "Exact Match",
                "score": round(best_score, 3),
                "input_text": raw,
                "normalized_text": canonical,
                "gloss_sequence": gloss_seq,
                "gloss_items": [clip_item],
                "playlist": [clip_item],
                "stick_figure_sequence": sf_seq,
                "clip": s_clip,
                "video_url": clip_item["video_url"],
                "message": f"Matched verified ISL sentence equivalent: \"{s_clip['meaning']}\"",
                "unsupported_words": [],
                "suggestions": [s[1]["meaning"] for s in scored_sent[1:4]],
            }

        # Stage 4–6: Gloss-based sentence translation + sequential H.264 playlist
        return self._build_gloss_fallback(canonical, raw, by_sentence, by_gloss)
