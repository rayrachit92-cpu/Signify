// ─── API types ───────────────────────────────────────────────────────

export interface HealthResponse {
  status: string;
  model_ready: boolean;
  vocabulary_size: number;
}

export interface PredictRequest {
  frames: number[][];
}

export interface PredictResponse {
  gloss_tokens: string[];
  text: string;
  note: string;
  confidence: number;
  token_confidences: number[];
}

export interface ModelInfo {
  vocabulary_size: number;
  input_features: number;
  model_type: string;
  model_file_exists: boolean;
  training_history?: Record<string, unknown>;
}

// ─── App types ───────────────────────────────────────────────────────

export type CameraStatus = 'idle' | 'starting' | 'ready' | 'capturing' | 'error';

export type CaptureMode = 'manual' | 'continuous';

export interface Point {
  x: number;
  y: number;
  z: number;
}

export interface TranslationEntry {
  id: string;
  text: string;
  glossTokens: string[];
  confidence: number;
  tokenConfidences: number[];
  timestamp: Date;
}

export interface SentenceToken {
  id: string;
  text: string;
  confidence: number;
}

export interface AppSettings {
  captureMode: CaptureMode;
  captureDuration: number;      // seconds for manual mode
  continuousInterval: number;   // seconds between auto-sends
  apiUrl: string;
}

export const DEFAULT_SETTINGS: AppSettings = {
  captureMode: 'manual',
  captureDuration: 4,
  continuousInterval: 3,
  apiUrl: import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000',
};
