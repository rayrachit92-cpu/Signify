import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  HealthResponse,
  PredictResponse,
  ModelInfo,
} from '../types';

export interface UseApiReturn {
  connected: boolean;
  loading: boolean;
  error: string | null;
  predict: (frames: number[][], apiUrl: string) => Promise<PredictResponse>;
  fetchVocabulary: (apiUrl: string) => Promise<string[]>;
  fetchModelInfo: (apiUrl: string) => Promise<ModelInfo>;
  checkHealth: (apiUrl: string) => Promise<HealthResponse>;
}

export function useApi(): UseApiReturn {
  const [connected, setConnected] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const lastApiUrl = useRef('');

  const checkHealth = useCallback(async (apiUrl: string): Promise<HealthResponse> => {
    const res = await fetch(`${apiUrl}/health`);
    if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
    return res.json();
  }, []);

  // Periodic health check
  useEffect(() => {
    const url = lastApiUrl.current || (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000');
    const poll = async () => {
      try {
        await checkHealth(url);
        setConnected(true);
      } catch {
        setConnected(false);
      }
    };
    poll();
    intervalRef.current = setInterval(poll, 10_000);
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current);
    };
  }, [checkHealth]);

  const predict = useCallback(
    async (frames: number[][], apiUrl: string): Promise<PredictResponse> => {
      lastApiUrl.current = apiUrl;
      setLoading(true);
      setError(null);
      try {
        const res = await fetch(`${apiUrl}/predict-sequence`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ frames }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `API error ${res.status}`);
        setConnected(true);
        return data as PredictResponse;
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        setError(msg);
        throw e;
      } finally {
        setLoading(false);
      }
    },
    []
  );

  const fetchVocabulary = useCallback(async (apiUrl: string): Promise<string[]> => {
    lastApiUrl.current = apiUrl;
    const res = await fetch(`${apiUrl}/api/vocabulary`);
    if (!res.ok) throw new Error(`Failed to fetch vocabulary: ${res.status}`);
    setConnected(true);
    return res.json();
  }, []);

  const fetchModelInfo = useCallback(async (apiUrl: string): Promise<ModelInfo> => {
    lastApiUrl.current = apiUrl;
    const res = await fetch(`${apiUrl}/api/model-info`);
    if (!res.ok) throw new Error(`Failed to fetch model info: ${res.status}`);
    setConnected(true);
    return res.json();
  }, []);

  return { connected, loading, error, predict, fetchVocabulary, fetchModelInfo, checkHealth };
}
