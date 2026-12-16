"""
database.py
===========
Local SQLite persistence layer for SIGNIFY.

Stores:
- User profiles & preferences (strictly isolated)
- Verified user corrections / examples (never auto-saves unconfirmed predictions)
- Per-user personal adapter versions & rollback history
- Trained base model registry metadata
- Curated local sign-video library metadata for offline Speech-to-Sign
- Application settings
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = BACKEND_DIR / "data" / "signify.db"
PROFILES_DIR = BACKEND_DIR / "data" / "profiles"


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class SignifyDatabase:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        PROFILES_DIR.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._ensure_default_settings()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS user_profiles (
                    profile_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    consent_accepted INTEGER NOT NULL DEFAULT 1,
                    preferred_task TEXT NOT NULL DEFAULT 'isolated',
                    confidence_threshold REAL NOT NULL DEFAULT 0.45,
                    tts_rate REAL NOT NULL DEFAULT 0.95,
                    active_adapter_version INTEGER NOT NULL DEFAULT 0,
                    preferences_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS verified_examples (
                    example_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    predicted_label TEXT,
                    confirmed_label TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.0,
                    feature_dim INTEGER NOT NULL DEFAULT 126,
                    features_json TEXT NOT NULL,
                    session_id TEXT NOT NULL DEFAULT 'default',
                    confirmed_by_user INTEGER NOT NULL DEFAULT 1,
                    used_in_adapter_version INTEGER DEFAULT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (profile_id) REFERENCES user_profiles(profile_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_verified_profile ON verified_examples(profile_id, task_type);

                CREATE TABLE IF NOT EXISTS personal_model_versions (
                    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_id TEXT NOT NULL,
                    version_num INTEGER NOT NULL,
                    task_type TEXT NOT NULL,
                    adapter_path TEXT NOT NULL,
                    num_examples INTEGER NOT NULL,
                    baseline_val_acc REAL NOT NULL,
                    personalized_val_acc REAL NOT NULL,
                    general_regression REAL NOT NULL DEFAULT 0.0,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (profile_id) REFERENCES user_profiles(profile_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS model_registry (
                    model_key TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    training_dataset TEXT NOT NULL,
                    input_feature_size INTEGER NOT NULL,
                    vocab_size INTEGER NOT NULL,
                    architecture TEXT NOT NULL,
                    checkpoint_path TEXT NOT NULL,
                    vocab_path TEXT NOT NULL,
                    feature_config TEXT NOT NULL,
                    val_metrics_json TEXT NOT NULL DEFAULT '{}',
                    test_metrics_json TEXT NOT NULL DEFAULT '{}',
                    trained_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sign_video_library (
                    clip_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    gloss_label TEXT NOT NULL,
                    meaning TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'sentence',
                    normalized_phrase TEXT NOT NULL,
                    video_filename TEXT NOT NULL,
                    relative_path TEXT NOT NULL UNIQUE,
                    source TEXT NOT NULL,
                    licence TEXT NOT NULL,
                    validation_status TEXT NOT NULL DEFAULT 'verified',
                    duration_sec REAL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sign_video_phrase ON sign_video_library(normalized_phrase);

                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS recognition_history (
                    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    recognized_text TEXT NOT NULL,
                    english_translation TEXT DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.0,
                    model_used TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (profile_id) REFERENCES user_profiles(profile_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_rec_history_profile ON recognition_history(profile_id, created_at DESC);
                """
            )

    def _ensure_default_settings(self) -> None:
        defaults = {
            "offline_mode": True,
            "default_confidence_threshold": 0.45,
            "min_examples_for_personalization": 3,
            "max_regression_tolerance": 0.02,
        }
        with self.connect() as conn:
            for k, v in defaults.items():
                conn.execute(
                    "INSERT OR IGNORE INTO app_settings(key, value_json, updated_at) VALUES (?, ?, ?)",
                    (k, json.dumps(v), _now_iso()),
                )

    # ------------------------------------------------------------------
    # User Profiles (Isolated Local Profiles)
    # ------------------------------------------------------------------
    def create_profile(
        self,
        display_name: str,
        consent_accepted: bool = True,
        preferred_task: str = "isolated",
        confidence_threshold: float = 0.45,
        profile_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not consent_accepted:
            raise ValueError("Explicit consent acknowledgement is required to store local personalization data.")
        pid = profile_id or f"user_{uuid.uuid4().hex[:10]}"
        now = _now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO user_profiles(
                    profile_id, display_name, consent_accepted, preferred_task,
                    confidence_threshold, tts_rate, active_adapter_version,
                    preferences_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (pid, display_name.strip(), 1, preferred_task, float(confidence_threshold), 0.95, 0, "{}", now, now),
            )
        (PROFILES_DIR / pid).mkdir(parents=True, exist_ok=True)
        return self.get_profile(pid)  # type: ignore

    def list_profiles(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT p.*,
                       (SELECT COUNT(*) FROM verified_examples v WHERE v.profile_id = p.profile_id AND v.confirmed_by_user = 1) AS verified_count
                FROM user_profiles p
                ORDER BY p.created_at DESC
                """
            ).fetchall()
            return [self._row_to_profile(r) for r in rows]

    def get_profile(self, profile_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT p.*,
                       (SELECT COUNT(*) FROM verified_examples v WHERE v.profile_id = p.profile_id AND v.confirmed_by_user = 1) AS verified_count
                FROM user_profiles p
                WHERE p.profile_id = ?
                """,
                (profile_id,),
            ).fetchone()
            return self._row_to_profile(row) if row else None

    def update_profile_preferences(
        self,
        profile_id: str,
        preferred_task: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
        tts_rate: Optional[float] = None,
        display_name: Optional[str] = None,
        extra_prefs: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        existing = self.get_profile(profile_id)
        if not existing:
            return None
        prefs = dict(existing.get("preferences", {}))
        if extra_prefs:
            prefs.update(extra_prefs)
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE user_profiles
                SET display_name = ?,
                    preferred_task = ?,
                    confidence_threshold = ?,
                    tts_rate = ?,
                    preferences_json = ?,
                    updated_at = ?
                WHERE profile_id = ?
                """,
                (
                    display_name.strip() if display_name else existing["display_name"],
                    preferred_task or existing["preferred_task"],
                    float(confidence_threshold if confidence_threshold is not None else existing["confidence_threshold"]),
                    float(tts_rate if tts_rate is not None else existing["tts_rate"]),
                    json.dumps(prefs),
                    _now_iso(),
                    profile_id,
                ),
            )
        return self.get_profile(profile_id)

    def delete_profile(self, profile_id: str) -> bool:
        """Delete user profile, all verified examples, adapter versions, and disk files."""
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM user_profiles WHERE profile_id = ?", (profile_id,))
            deleted = cur.rowcount > 0
        p_dir = PROFILES_DIR / profile_id
        if p_dir.exists():
            shutil.rmtree(p_dir, ignore_errors=True)
        return deleted

    def reset_profile_personalization(self, profile_id: str) -> bool:
        """Reset adapters and verified examples for a profile while keeping the profile record."""
        if not self.get_profile(profile_id):
            return False
        with self.connect() as conn:
            conn.execute("DELETE FROM verified_examples WHERE profile_id = ?", (profile_id,))
            conn.execute("DELETE FROM personal_model_versions WHERE profile_id = ?", (profile_id,))
            conn.execute(
                "UPDATE user_profiles SET active_adapter_version = 0, updated_at = ? WHERE profile_id = ?",
                (_now_iso(), profile_id),
            )
        p_dir = PROFILES_DIR / profile_id
        if p_dir.exists():
            shutil.rmtree(p_dir, ignore_errors=True)
            p_dir.mkdir(parents=True, exist_ok=True)
        return True

    def export_profile(self, profile_id: str) -> Optional[Dict[str, Any]]:
        profile = self.get_profile(profile_id)
        if not profile:
            return None
        examples = self.get_verified_examples(profile_id, include_features=True)
        versions = self.list_adapter_versions(profile_id)
        return {
            "exported_at": _now_iso(),
            "profile": profile,
            "verified_examples": examples,
            "adapter_versions": versions,
        }

    def _row_to_profile(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["consent_accepted"] = bool(d["consent_accepted"])
        d["preferences"] = json.loads(d.pop("preferences_json", "{}") or "{}")
        return d

    # ------------------------------------------------------------------
    # Verified Corrections & Examples
    # ------------------------------------------------------------------
    def add_verified_example(
        self,
        profile_id: str,
        task_type: str,
        confirmed_label: str,
        features: List[List[float]],
        predicted_label: str = "",
        confidence: float = 0.0,
        session_id: str = "live",
        confirmed_by_user: bool = True,
    ) -> int:
        if not confirmed_by_user:
            raise ValueError("Refusing to store unconfirmed prediction in verified_examples.")
        if not self.get_profile(profile_id):
            raise ValueError(f"Profile '{profile_id}' does not exist.")
        label_clean = confirmed_label.strip().upper()
        if not label_clean:
            raise ValueError("Confirmed label cannot be empty.")
        feat_dim = len(features[0]) if features and isinstance(features[0], list) else 126
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO verified_examples(
                    profile_id, task_type, predicted_label, confirmed_label,
                    confidence, feature_dim, features_json, session_id,
                    confirmed_by_user, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile_id,
                    task_type,
                    predicted_label.strip().upper(),
                    label_clean,
                    float(confidence),
                    feat_dim,
                    json.dumps(features),
                    session_id,
                    1,
                    _now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def get_verified_examples(
        self,
        profile_id: str,
        task_type: Optional[str] = None,
        include_features: bool = True,
    ) -> List[Dict[str, Any]]:
        cols = "*" if include_features else (
            "example_id, profile_id, task_type, predicted_label, confirmed_label, "
            "confidence, feature_dim, session_id, confirmed_by_user, used_in_adapter_version, created_at"
        )
        sql = f"SELECT {cols} FROM verified_examples WHERE profile_id = ? AND confirmed_by_user = 1"
        params: List[Any] = [profile_id]
        if task_type:
            sql += " AND task_type = ?"
            params.append(task_type)
        sql += " ORDER BY example_id ASC"
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                if include_features and "features_json" in d:
                    d["features"] = json.loads(d.pop("features_json"))
                out.append(d)
            return out

    # ------------------------------------------------------------------
    # Personal Adapter Versions & Rollback
    # ------------------------------------------------------------------
    def record_adapter_version(
        self,
        profile_id: str,
        version_num: int,
        task_type: str,
        adapter_path: str,
        num_examples: int,
        baseline_val_acc: float,
        personalized_val_acc: float,
        general_regression: float,
        activate: bool,
        status: str,
        notes: str = "",
    ) -> int:
        with self.connect() as conn:
            if activate:
                conn.execute(
                    "UPDATE personal_model_versions SET is_active = 0 WHERE profile_id = ? AND task_type = ?",
                    (profile_id, task_type),
                )
                conn.execute(
                    "UPDATE user_profiles SET active_adapter_version = ?, updated_at = ? WHERE profile_id = ?",
                    (version_num, _now_iso(), profile_id),
                )
            cur = conn.execute(
                """
                INSERT INTO personal_model_versions(
                    profile_id, version_num, task_type, adapter_path, num_examples,
                    baseline_val_acc, personalized_val_acc, general_regression,
                    is_active, status, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile_id,
                    version_num,
                    task_type,
                    adapter_path,
                    num_examples,
                    float(baseline_val_acc),
                    float(personalized_val_acc),
                    float(general_regression),
                    1 if activate else 0,
                    status,
                    notes,
                    _now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def list_adapter_versions(self, profile_id: str, task_type: Optional[str] = None) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM personal_model_versions WHERE profile_id = ?"
        params: List[Any] = [profile_id]
        if task_type:
            sql += " AND task_type = ?"
            params.append(task_type)
        sql += " ORDER BY version_num DESC"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_active_adapter(self, profile_id: str, task_type: str = "isolated") -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM personal_model_versions
                WHERE profile_id = ? AND task_type = ? AND is_active = 1
                ORDER BY version_num DESC LIMIT 1
                """,
                (profile_id, task_type),
            ).fetchone()
            return dict(row) if row else None

    def set_active_adapter_version(self, profile_id: str, version_num: int, task_type: str = "isolated") -> bool:
        with self.connect() as conn:
            if version_num == 0:
                conn.execute(
                    "UPDATE personal_model_versions SET is_active = 0 WHERE profile_id = ? AND task_type = ?",
                    (profile_id, task_type),
                )
                conn.execute(
                    "UPDATE user_profiles SET active_adapter_version = 0, updated_at = ? WHERE profile_id = ?",
                    (_now_iso(), profile_id),
                )
                return True

            target = conn.execute(
                "SELECT * FROM personal_model_versions WHERE profile_id = ? AND version_num = ? AND task_type = ?",
                (profile_id, version_num, task_type),
            ).fetchone()
            if not target:
                return False
            conn.execute(
                "UPDATE personal_model_versions SET is_active = 0 WHERE profile_id = ? AND task_type = ?",
                (profile_id, task_type),
            )
            conn.execute(
                "UPDATE personal_model_versions SET is_active = 1, status = 'active_rollback' WHERE version_id = ?",
                (target["version_id"],),
            )
            conn.execute(
                "UPDATE user_profiles SET active_adapter_version = ?, updated_at = ? WHERE profile_id = ?",
                (version_num, _now_iso(), profile_id),
            )
            return True

    # ------------------------------------------------------------------
    # Model Registry & Sign Video Library
    # ------------------------------------------------------------------
    def upsert_model_registry(self, entry: Dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO model_registry(
                    model_key, model_name, model_version, task_type, training_dataset,
                    input_feature_size, vocab_size, architecture, checkpoint_path,
                    vocab_path, feature_config, val_metrics_json, test_metrics_json, trained_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_key) DO UPDATE SET
                    model_name = excluded.model_name,
                    model_version = excluded.model_version,
                    task_type = excluded.task_type,
                    training_dataset = excluded.training_dataset,
                    input_feature_size = excluded.input_feature_size,
                    vocab_size = excluded.vocab_size,
                    architecture = excluded.architecture,
                    checkpoint_path = excluded.checkpoint_path,
                    vocab_path = excluded.vocab_path,
                    feature_config = excluded.feature_config,
                    val_metrics_json = excluded.val_metrics_json,
                    test_metrics_json = excluded.test_metrics_json,
                    trained_at = excluded.trained_at
                """,
                (
                    entry["model_key"],
                    entry["model_name"],
                    entry["model_version"],
                    entry["task_type"],
                    entry["training_dataset"],
                    int(entry["input_feature_size"]),
                    int(entry["vocab_size"]),
                    entry["architecture"],
                    entry["checkpoint_path"],
                    entry["vocab_path"],
                    json.dumps(entry.get("feature_config", {})),
                    json.dumps(entry.get("val_metrics", {})),
                    json.dumps(entry.get("test_metrics", {})),
                    entry.get("trained_at", _now_iso()),
                ),
            )

    def list_models(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM model_registry ORDER BY model_key ASC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["feature_config"] = json.loads(d.pop("feature_config", "{}") or "{}")
                d["val_metrics"] = json.loads(d.pop("val_metrics_json", "{}") or "{}")
                d["test_metrics"] = json.loads(d.pop("test_metrics_json", "{}") or "{}")
                out.append(d)
            return out

    def upsert_sign_video(self, entry: Dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO sign_video_library(
                    gloss_label, meaning, category, normalized_phrase,
                    video_filename, relative_path, source, licence,
                    validation_status, duration_sec, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(relative_path) DO UPDATE SET
                    gloss_label = excluded.gloss_label,
                    meaning = excluded.meaning,
                    category = excluded.category,
                    normalized_phrase = excluded.normalized_phrase,
                    validation_status = excluded.validation_status,
                    duration_sec = excluded.duration_sec
                """,
                (
                    entry["gloss_label"],
                    entry["meaning"],
                    entry.get("category", "sentence"),
                    entry["normalized_phrase"],
                    entry["video_filename"],
                    entry["relative_path"],
                    entry["source"],
                    entry["licence"],
                    entry.get("validation_status", "verified"),
                    float(entry.get("duration_sec", 0.0)),
                    _now_iso(),
                ),
            )

    def list_sign_videos(self, status: Optional[str] = "verified") -> List[Dict[str, Any]]:
        sql = "SELECT * FROM sign_video_library"
        params: List[Any] = []
        if status:
            sql += " WHERE validation_status = ?"
            params.append(status)
        sql += " ORDER BY normalized_phrase ASC, video_filename ASC"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.connect() as conn:
            row = conn.execute("SELECT value_json FROM app_settings WHERE key = ?", (key,)).fetchone()
            return json.loads(row["value_json"]) if row else default

    def set_setting(self, key: str, value: Any) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO app_settings(key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), _now_iso()),
            )

    # ------------------------------------------------------------------
    # Per-Profile Recognition History & Personalized Vocabulary
    # ------------------------------------------------------------------
    def add_recognition_history(
        self,
        profile_id: str,
        task_type: str,
        recognized_text: str,
        english_translation: str = "",
        confidence: float = 0.0,
        model_used: str = "",
    ) -> Optional[int]:
        if not profile_id or not recognized_text.strip():
            return None
        if not self.get_profile(profile_id):
            return None
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO recognition_history(
                    profile_id, task_type, recognized_text, english_translation,
                    confidence, model_used, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (profile_id, task_type, recognized_text.strip(), english_translation or "", float(confidence), model_used, _now_iso()),
            )
            return int(cur.lastrowid)

    def get_recognition_history(self, profile_id: str, limit: int = 30) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM recognition_history WHERE profile_id = ? ORDER BY history_id DESC LIMIT ?",
                (profile_id, int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_personalized_vocabulary(self, profile_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT confirmed_label AS label, task_type, COUNT(*) AS example_count, MAX(created_at) AS last_added
                FROM verified_examples
                WHERE profile_id = ? AND confirmed_by_user = 1
                GROUP BY confirmed_label, task_type
                ORDER BY example_count DESC, label ASC
                """,
                (profile_id,),
            ).fetchall()
            return [dict(r) for r in rows]
