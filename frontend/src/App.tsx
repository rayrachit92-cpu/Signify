import { useEffect, useRef, useState, useCallback } from 'react';
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import { WavRecorder } from './utils/wavRecorder';
import { StickFigurePlayer, GestureAnimation } from './components/StickFigurePlayer';
import {
  IconAlert,
  IconCamera,
  IconCheck,
  IconCopy,
  IconCpu,
  IconDashboard,
  IconLogo,
  IconMic,
  IconPause,
  IconPlay,
  IconReplay,
  IconTrash,
  IconUser,
  IconVolume,
} from './components/Icons';

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';
const LOCAL_WASM_PATH = '/wasm';
const CDN_WASM_PATH = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm';
const LOCAL_MODEL_PATH = '/models/hand_landmarker.task';
const CDN_MODEL_PATH =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

type TabId = 'dashboard' | 'sign_to_speech' | 'speech_to_sign' | 'profiles' | 'system_status';
type TaskMode = 'auto' | 'isolated' | 'alphabet' | 'fingerspelling' | 'continuous';
type CameraStatus = 'idle' | 'starting' | 'ready' | 'error';
type VideoPlayerState = 'idle' | 'loading' | 'playing' | 'paused' | 'error';
type SignStage =
  | 'WAITING FOR SIGN'
  | 'HAND DETECTED'
  | 'SIGN IN PROGRESS'
  | 'PREDICTION CANDIDATE'
  | 'SIGN RECOGNIZED'
  | 'LOW CONFIDENCE – PLEASE TRY AGAIN';
type Point = { x: number; y: number; z: number };

interface HistoryItem {
  id: string;
  sentence: string;
  english?: string;
  confidence: number;
  time: string;
}

interface Profile {
  profile_id: string;
  display_name: string;
  consent_accepted: boolean;
  preferred_task: string;
  confidence_threshold: number;
  tts_rate: number;
  active_adapter_version: number;
  verified_count?: number;
  created_at: string;
}

interface AdapterVersion {
  version_id: number;
  version_num: number;
  task_type: string;
  num_examples: number;
  baseline_val_acc: number;
  personalized_val_acc: number;
  general_regression: number;
  is_active: number;
  status: string;
  notes: string;
  created_at: string;
}

interface SignClip {
  clip_id: number;
  gloss_label: string;
  meaning: string;
  category: string;
  normalized_phrase: string;
  video_filename: string;
  source: string;
  licence: string;
  duration_sec?: number;
}

interface PlaylistClipItem {
  clip_id: number;
  gloss: string;
  meaning: string;
  video_filename: string;
  video_url: string;
  duration_sec?: number;
  category?: string;
  available?: boolean;
}

interface GlossSequenceItem {
  gloss: string;
  meaning: string;
  available: boolean;
  display_mode?: 'video' | 'stick_figure' | 'unsupported';
  clip_id?: number;
  video_url?: string | null;
  video_filename?: string;
  duration_sec?: number;
  stick_figure?: GestureAnimation | null;
}

interface SpeechToSignResult {
  matched: boolean;
  match_type?: string;
  fallback_priority?: number;
  translation_status?: string;
  translation_method?: string;
  score?: number;
  input_text: string;
  normalized_text: string;
  gloss_sequence?: string[];
  gloss_items?: GlossSequenceItem[];
  playlist?: PlaylistClipItem[];
  stick_figure_sequence?: GestureAnimation[];
  clip?: SignClip | null;
  video_url?: string | null;
  message: string;
  unsupported_words: string[];
  suggestions: string[];
}

interface AlternativePred {
  label: string;
  confidence: number;
}

interface DebugInfo {
  recognitionState: string;
  frameCount: number;
  bufferLength: number;
  modelStatus: string;
  lastInferenceStatus: string;
  lastPrediction: string;
  lastConfidence: number | null;
  lastError: string;
  inferenceCount: number;
  lastMotion: number;
  backendRawTokens: string;
  backendNote: string;
}

const HAND_LINKS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('dashboard');

  // Camera & MediaPipe refs
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const recognitionTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const audioPlayerRef = useRef<HTMLAudioElement | null>(null);
  const recorderRef = useRef<WavRecorder | null>(null);
  const recElapsedTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const s2sVideoRef = useRef<HTMLVideoElement | null>(null);

  const rollingBufferRef = useRef<number[][]>([]);
  const lastSampleWindowRef = useRef<number[][]>([]);
  const inFlightRef = useRef(false);
  const lastRecognizedWordRef = useRef<string>('');
  const lastRecognizedTimeRef = useRef<number>(0);
  const lastHandSeenTimeRef = useRef<number>(0);
  const cooldownUntilRef = useRef<number>(0);
  const candidateStreakRef = useRef<{ label: string; count: number }>({ label: '', count: 0 });

  const isPausedRef = useRef(false);
  const cameraStatusRef = useRef<CameraStatus>('idle');
  const voiceMutedRef = useRef(false);
  const inferenceCountRef = useRef(0);
  const handsCountRef = useRef(0);
  const taskModeRef = useRef<TaskMode>('auto');
  const activeProfileIdRef = useRef<string>('');

  // Connection & System state
  const [backendConnected, setBackendConnected] = useState<boolean | null>(null);
  const [healthPayload, setHealthPayload] = useState<Record<string, any> | null>(null);
  const [offlineStatus, setOfflineStatus] = useState<Record<string, any> | null>(null);
  const [registryData, setRegistryData] = useState<Record<string, any>>({});
  const [datasetsManifest, setDatasetsManifest] = useState<any[]>([]);

  // Sign-to-Speech state
  const [cameraStatus, setCameraStatus] = useState<CameraStatus>('idle');
  const [isPaused, setIsPaused] = useState(false);
  const [taskMode, setTaskMode] = useState<TaskMode>('auto');
  const [signStage, setSignStage] = useState<SignStage>('WAITING FOR SIGN');
  const [statusMessage, setStatusMessage] = useState('Waiting for hand sign...');
  const [handsCount, setHandsCount] = useState(0);
  const [latestWord, setLatestWord] = useState('');
  const [latestWordConf, setLatestWordConf] = useState<number | null>(null);
  const [modelUsed, setModelUsed] = useState<string>('');
  const [editableText, setEditableText] = useState('');
  const [lastSpokenText, setLastSpokenText] = useState('');
  const [naturalTranslation, setNaturalTranslation] = useState<string | null>(null);
  const [overallConf, setOverallConf] = useState<number | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [voiceMuted, setVoiceMuted] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [copied, setCopied] = useState(false);

  // Uncertain confirmation & personalization feedback
  const [uncertainPrompt, setUncertainPrompt] = useState<{
    rawLabel: string;
    confidence: number;
    alternatives: AlternativePred[];
    taskType: string;
  } | null>(null);
  const [correctionInput, setCorrectionInput] = useState('');
  const [feedbackNotice, setFeedbackNotice] = useState('');

  // Speech-to-Sign state (strictly separating ASR vs Manual input)
  const [isRecording, setIsRecording] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [recSeconds, setRecSeconds] = useState(0);
  const [asrStatusMsg, setAsrStatusMsg] = useState('Press Record and speak clearly into your microphone.');
  const [asrError, setAsrError] = useState('');
  const [asrRawTranscript, setAsrRawTranscript] = useState('');
  const [asrConfidence, setAsrConfidence] = useState<number | null>(null);
  const [asrAudioStats, setAsrAudioStats] = useState<{ duration_sec?: number; rms?: number } | null>(null);
  const [spokenQuery, setSpokenQuery] = useState('');
  const [phraseFilter, setPhraseFilter] = useState('');
  const [s2sResult, setS2sResult] = useState<SpeechToSignResult | null>(null);
  const [playlistIndex, setPlaylistIndex] = useState(0);
  const [stickIndex, setStickIndex] = useState(0);
  const [demoViewMode, setDemoViewMode] = useState<'video' | 'stick_figure'>('video');
  const [videoState, setVideoState] = useState<VideoPlayerState>('idle');
  const [videoErrorMsg, setVideoErrorMsg] = useState('');
  const [libraryClips, setLibraryClips] = useState<SignClip[]>([]);

  // Profiles & Personalization state
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [activeProfileId, setActiveProfileId] = useState<string>('');
  const [newProfileName, setNewProfileName] = useState('');
  const [newProfileConsent, setNewProfileConsent] = useState(true);
  const [adapterVersions, setAdapterVersions] = useState<AdapterVersion[]>([]);
  const [profileExamples, setProfileExamples] = useState<any[]>([]);
  const [profileVocab, setProfileVocab] = useState<any[]>([]);
  const [profileHistory, setProfileHistory] = useState<any[]>([]);
  const [personalizeStatusMsg, setPersonalizeStatusMsg] = useState('');
  const [showDebug, setShowDebug] = useState(false);

  const [debugInfo, setDebugInfo] = useState<DebugInfo>({
    recognitionState: 'IDLE',
    frameCount: 0,
    bufferLength: 0,
    modelStatus: 'Checking…',
    lastInferenceStatus: 'None',
    lastPrediction: 'None',
    lastConfidence: null,
    lastError: 'None',
    inferenceCount: 0,
    lastMotion: 0,
    backendRawTokens: '',
    backendNote: '',
  });

  useEffect(() => { isPausedRef.current = isPaused; }, [isPaused]);
  useEffect(() => { cameraStatusRef.current = cameraStatus; }, [cameraStatus]);
  useEffect(() => { voiceMutedRef.current = voiceMuted; }, [voiceMuted]);
  useEffect(() => { taskModeRef.current = taskMode; }, [taskMode]);
  useEffect(() => { activeProfileIdRef.current = activeProfileId; }, [activeProfileId]);

  const activeProfile = profiles.find((p) => p.profile_id === activeProfileId) || null;

  // ---------------------------------------------------------------------------
  // System & Profile Loaders
  // ---------------------------------------------------------------------------
  const refreshSystemData = useCallback(async () => {
    try {
      const controller = new AbortController();
      const tid = setTimeout(() => controller.abort(), 2500);
      const res = await fetch(`${API}/health`, { signal: controller.signal });
      clearTimeout(tid);
      if (!res.ok) {
        setBackendConnected(false);
        return;
      }
      const data = await res.json();
      setHealthPayload(data);
      setBackendConnected(true);
      setDebugInfo((prev) => ({
        ...prev,
        modelStatus: data.model_ready
          ? `Ready (${data.isolated_active_model || 'isolated'}=${data.isolated_classes}, alpha=${data.alphabet_classes}, fs=${data.fingerspelling_letters}, cont=${data.continuous_tokens})`
          : 'No models loaded',
      }));

      const [offRes, profRes, regRes, dsRes, vidRes] = await Promise.all([
        fetch(`${API}/api/system/offline-status`).catch(() => null),
        fetch(`${API}/api/profiles`).catch(() => null),
        fetch(`${API}/api/models/registry`).catch(() => null),
        fetch(`${API}/api/datasets/status`).catch(() => null),
        fetch(`${API}/api/videos`).catch(() => null),
      ]);
      if (offRes?.ok) setOfflineStatus(await offRes.json());
      if (profRes?.ok) {
        const pd = await profRes.json();
        setProfiles(pd.profiles || []);
      }
      if (regRes?.ok) {
        const rd = await regRes.json();
        setRegistryData(rd.registry || {});
      }
      if (dsRes?.ok) {
        const dd = await dsRes.json();
        setDatasetsManifest(dd.manifest || []);
      }
      if (vidRes?.ok) {
        const vd = await vidRes.json();
        setLibraryClips(vd.clips || []);
      }
    } catch {
      setBackendConnected(false);
      setDebugInfo((prev) => ({ ...prev, modelStatus: 'Backend offline' }));
    }
  }, []);

  useEffect(() => {
    refreshSystemData();
    const interval = setInterval(refreshSystemData, 6000);
    return () => clearInterval(interval);
  }, [refreshSystemData]);

  const loadProfileDetails = useCallback(async (pid: string) => {
    if (!pid) {
      setAdapterVersions([]);
      setProfileExamples([]);
      setProfileVocab([]);
      setProfileHistory([]);
      return;
    }
    try {
      const [vRes, exRes, vocRes, histRes] = await Promise.all([
        fetch(`${API}/api/personalize/${pid}/versions`).catch(() => null),
        fetch(`${API}/api/personalize/${pid}/examples`).catch(() => null),
        fetch(`${API}/api/profiles/${pid}/vocabulary`).catch(() => null),
        fetch(`${API}/api/profiles/${pid}/history`).catch(() => null),
      ]);
      if (vRes?.ok) setAdapterVersions((await vRes.json()).versions || []);
      if (exRes?.ok) setProfileExamples((await exRes.json()).examples || []);
      if (vocRes?.ok) setProfileVocab((await vocRes.json()).personalized_vocabulary || []);
      if (histRes?.ok) setProfileHistory((await histRes.json()).history || []);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    loadProfileDetails(activeProfileId);
  }, [activeProfileId, loadProfileDetails]);

  // ---------------------------------------------------------------------------
  // Offline TTS (Backend WAV first, Web Speech fallback)
  // ---------------------------------------------------------------------------
  const stopSpeech = useCallback(() => {
    if (audioPlayerRef.current) {
      audioPlayerRef.current.pause();
      audioPlayerRef.current.currentTime = 0;
    }
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    setSpeaking(false);
  }, []);

  const speakText = useCallback(async (text: string) => {
    const clean = text.trim();
    if (voiceMutedRef.current || !clean) return;
    stopSpeech();
    setSpeaking(true);
    setLastSpokenText(clean);

    try {
      const controller = new AbortController();
      const tid = setTimeout(() => controller.abort(), 5000);
      const res = await fetch(`${API}/api/tts`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: clean.replace(/-/g, ' '), rate_wpm: 175 }),
        signal: controller.signal,
      });
      clearTimeout(tid);
      if (res.ok) {
        const blob = await res.blob();
        if (blob.size > 100) {
          const url = URL.createObjectURL(blob);
          const audio = new Audio(url);
          audioPlayerRef.current = audio;
          audio.onended = () => {
            setSpeaking(false);
            URL.revokeObjectURL(url);
          };
          audio.onerror = () => {
            setSpeaking(false);
            URL.revokeObjectURL(url);
          };
          await audio.play();
          return;
        }
      }
    } catch {
      // fall through cleanly to browser Web Speech API
    }

    if ('speechSynthesis' in window) {
      const utt = new SpeechSynthesisUtterance(clean.replace(/-/g, ' '));
      utt.lang = 'en-IN';
      utt.rate = 0.95;
      utt.onend = () => setSpeaking(false);
      utt.onerror = () => setSpeaking(false);
      window.speechSynthesis.speak(utt);
    } else {
      setSpeaking(false);
    }
  }, [stopSpeech]);

  // ---------------------------------------------------------------------------
  // Landmark Extraction & Continuous Sign Recognition
  // ---------------------------------------------------------------------------
  function extractVector(hands: Point[][], handedness?: any[][]): number[] {
    const out: number[] = new Array(126).fill(0);
    if (!hands || hands.length === 0) return out;

    let leftHand: Point[] | null = null;
    let rightHand: Point[] | null = null;
    const unassigned: Point[][] = [];

    for (let i = 0; i < hands.length; i++) {
      const hand = hands[i];
      let cat: string | null = null;
      if (handedness && handedness[i] && handedness[i][0]) {
        cat = handedness[i][0].categoryName || handedness[i][0].displayName;
      }
      if (cat === 'Left' && !leftHand) leftHand = hand;
      else if (cat === 'Right' && !rightHand) rightHand = hand;
      else unassigned.push(hand);
    }
    if (!leftHand && unassigned.length > 0) leftHand = unassigned.shift()!;
    if (!rightHand && unassigned.length > 0) rightHand = unassigned.shift()!;

    const fillSlot = (hand: Point[] | null, offsetStart: number) => {
      if (!hand || hand.length === 0) return;
      const wrist = hand[0];
      let off = offsetStart;
      for (const p of hand) {
        out[off] = p.x - wrist.x;
        out[off + 1] = p.y - wrist.y;
        out[off + 2] = p.z - wrist.z;
        off += 3;
      }
    };
    fillSlot(leftHand, 0);
    fillSlot(rightHand, 63);
    return out;
  }

  const stopCamera = useCallback(() => {
    if (recognitionTimerRef.current) {
      clearInterval(recognitionTimerRef.current);
      recognitionTimerRef.current = null;
    }
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) videoRef.current.srcObject = null;
    if (landmarkerRef.current) {
      try { landmarkerRef.current.close(); } catch { /* ignore */ }
      landmarkerRef.current = null;
    }
    rollingBufferRef.current = [];
    inFlightRef.current = false;
    candidateStreakRef.current = { label: '', count: 0 };
    cooldownUntilRef.current = 0;
    cameraStatusRef.current = 'idle';
    setCameraStatus('idle');
    setHandsCount(0);
    setSignStage('WAITING FOR SIGN');
    setStatusMessage('Camera stopped. Waiting for hand sign...');
    setDebugInfo((prev) => ({ ...prev, recognitionState: 'STOPPED', bufferLength: 0 }));
  }, []);

  useEffect(() => () => stopCamera(), [stopCamera]);

  const runContinuousInference = useCallback(async () => {
    if (isPausedRef.current || cameraStatusRef.current !== 'ready' || inFlightRef.current) return;
    if (handsCountRef.current === 0) {
      setSignStage('WAITING FOR SIGN');
      setStatusMessage('Waiting for hand sign...');
      setDebugInfo((prev) => ({ ...prev, recognitionState: 'WAITING FOR SIGN', lastInferenceStatus: 'No hand detected' }));
      return;
    }

    if (Date.now() < cooldownUntilRef.current) {
      setDebugInfo((prev) => ({ ...prev, lastInferenceStatus: 'Cooldown after sign recognition' }));
      return;
    }

    const buffer = rollingBufferRef.current;
    const mode = taskModeRef.current;
    const minFrames = mode === 'alphabet' ? 4 : 8;
    if (buffer.length < minFrames) {
      setSignStage('HAND DETECTED');
      setDebugInfo((prev) => ({ ...prev, recognitionState: 'HAND DETECTED', bufferLength: buffer.length }));
      return;
    }

    const recentWindow = buffer.slice(-(mode === 'alphabet' ? 10 : 30));
    lastSampleWindowRef.current = recentWindow;

    let framesWithHands = 0;
    for (const f of recentWindow) {
      if (f.some((v) => Math.abs(v) > 0.001)) framesWithHands++;
    }
    if (framesWithHands < Math.max(4, Math.floor(recentWindow.length * 0.45))) {
      setSignStage('HAND DETECTED');
      setStatusMessage('Hand detected — keep full hand clearly in frame.');
      return;
    }

    let totalMotion = 0;
    for (let i = 1; i < recentWindow.length; i++) {
      for (let j = 0; j < 126; j++) totalMotion += Math.abs(recentWindow[i][j] - recentWindow[i - 1][j]);
    }
    setDebugInfo((prev) => ({ ...prev, lastMotion: Math.round(totalMotion * 100) / 100 }));
    if (mode !== 'alphabet' && totalMotion < 0.09) {
      setSignStage('HAND DETECTED');
      setStatusMessage('Hand resting — perform a clear ISL sign to begin.');
      setDebugInfo((prev) => ({ ...prev, recognitionState: 'HAND DETECTED', lastInferenceStatus: `Resting pose (motion=${totalMotion.toFixed(2)})` }));
      return;
    }
    setSignStage('SIGN IN PROGRESS');

    try {
      inFlightRef.current = true;
      inferenceCountRef.current += 1;
      const count = inferenceCountRef.current;
      setDebugInfo((prev) => ({ ...prev, recognitionState: 'SIGN IN PROGRESS', inferenceCount: count, lastInferenceStatus: `Sending #${count}…` }));

      const controller = new AbortController();
      const tid = setTimeout(() => controller.abort(), 3500);
      const res = await fetch(`${API}/predict-sequence`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          frames: recentWindow,
          task_mode: mode,
          profile_id: activeProfileIdRef.current || null,
        }),
        signal: controller.signal,
      });
      clearTimeout(tid);

      if (!res.ok) {
        const errTxt = await res.text().catch(() => 'API error');
        setDebugInfo((prev) => ({ ...prev, lastInferenceStatus: `HTTP ${res.status}`, lastError: errTxt.slice(0, 160) }));
        return;
      }

      setBackendConnected(true);
      const data = await res.json();
      if (typeof data.latency_ms === 'number') setLatencyMs(data.latency_ms);
      if (data.model_used) setModelUsed(data.model_used);

      setDebugInfo((prev) => ({
        ...prev,
        lastInferenceStatus: `OK (${data.latency_ms?.toFixed(0) || '?'}ms · ${data.model_used || 'auto'})`,
        backendRawTokens: (data.raw_tokens || []).join(' ') || '(empty)',
        backendNote: data.note || '',
        lastConfidence: data.confidence,
      }));

      // Explicit No-Sign rejection from backend
      if (data.is_no_sign || data.recognition_state === 'WAITING_FOR_SIGN') {
        candidateStreakRef.current = { label: '', count: 0 };
        setUncertainPrompt(null);
        const stage: SignStage =
          handsCountRef.current === 0 || data.recognition_state === 'WAITING_FOR_SIGN'
            ? 'WAITING FOR SIGN'
            : data.recognition_state === 'SIGN_IN_PROGRESS'
            ? 'SIGN IN PROGRESS'
            : 'HAND DETECTED';
        setSignStage(stage);
        setStatusMessage(data.note || 'Waiting for hand sign...');
        setDebugInfo((prev) => ({ ...prev, recognitionState: stage }));
        return;
      }

      const words = (data.gloss_tokens || []).filter(
        (w: string) => w && w.trim().length > 0 && w !== 'UNKNOWN' && w !== 'NO_SIGN'
      );
      const conf = typeof data.confidence === 'number' ? data.confidence : 0;

      // Candidate stage (between tau_candidate and tau_final)
      if (data.recognition_state === 'PREDICTION_CANDIDATE' && data.candidate_label) {
        setSignStage('PREDICTION CANDIDATE');
        setStatusMessage(
          `Candidate: ${data.candidate_label} (${((data.candidate_confidence || conf) * 100).toFixed(0)}%) — hold steady or confirm below.`
        );
        setUncertainPrompt({
          rawLabel: data.candidate_label,
          confidence: data.candidate_confidence || conf,
          alternatives: data.alternatives || [],
          taskType: mode === 'alphabet' ? 'alphabet' : 'isolated',
        });
        setDebugInfo((prev) => ({ ...prev, recognitionState: 'PREDICTION CANDIDATE' }));
        return;
      }

      if (data.uncertain) {
        candidateStreakRef.current = { label: '', count: 0 };
        setSignStage('LOW CONFIDENCE – PLEASE TRY AGAIN');
        if (data.raw_tokens && data.raw_tokens.length > 0 && conf >= 0.2) {
          setUncertainPrompt({
            rawLabel: data.raw_tokens[0],
            confidence: conf,
            alternatives: data.alternatives || [],
            taskType: mode === 'alphabet' ? 'alphabet' : 'isolated',
          });
        } else {
          setUncertainPrompt(null);
        }
        setStatusMessage('LOW CONFIDENCE – PLEASE TRY AGAIN');
        setDebugInfo((prev) => ({ ...prev, recognitionState: 'LOW CONFIDENCE – PLEASE TRY AGAIN' }));
        return;
      }

      if (words.length > 0) {
        const primary = words.join(' ');
        // Temporal stability across consecutive windows (2 hits unless strongly confident)
        const prevCand = candidateStreakRef.current;
        const streak = prevCand.label === primary ? prevCand.count + 1 : 1;
        candidateStreakRef.current = { label: primary, count: streak };

        if (streak < 2 && conf < 0.52) {
          setSignStage('PREDICTION CANDIDATE');
          setStatusMessage(`Candidate: "${primary}" (${(conf * 100).toFixed(1)}%) — verifying stability…`);
          setDebugInfo((prev) => ({ ...prev, recognitionState: 'PREDICTION CANDIDATE' }));
          return;
        }

        setUncertainPrompt(null);
        const now = Date.now();
        setDebugInfo((prev) => ({ ...prev, recognitionState: 'SIGN RECOGNIZED', lastPrediction: primary }));
        setSignStage('SIGN RECOGNIZED');

        const isDup = primary === lastRecognizedWordRef.current && now - lastRecognizedTimeRef.current < 2600;
        if (!isDup) {
          lastRecognizedWordRef.current = primary;
          lastRecognizedTimeRef.current = now;
          cooldownUntilRef.current = now + 2400;
          rollingBufferRef.current = [];
          candidateStreakRef.current = { label: '', count: 0 };
          setLatestWord(primary);
          setLatestWordConf(conf);
          setOverallConf(conf);
          setEditableText((prev) => {
            if (mode === 'alphabet' && primary.length === 1) return prev + primary;
            return prev ? `${prev} ${primary}` : primary;
          });
          if (data.english_translation) setNaturalTranslation(data.english_translation);
          speakText(primary);
          setStatusMessage(`Recognized "${primary}" (${(conf * 100).toFixed(1)}% · ${data.model_used || mode})`);
          if (activeProfileIdRef.current) loadProfileDetails(activeProfileIdRef.current);
        }
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setBackendConnected(false);
      setDebugInfo((prev) => ({ ...prev, lastInferenceStatus: 'BACKEND OFFLINE', lastError: msg }));
      setStatusMessage('Backend offline (http://127.0.0.1:8000). Start backend with ./run.sh');
    } finally {
      inFlightRef.current = false;
    }
  }, [speakText, loadProfileDetails]);

  const renderLoop = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const landmarker = landmarkerRef.current;
    if (!video || !canvas || !landmarker) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let frameCount = 0;
    const draw = () => {
      if (!video.videoWidth || !video.videoHeight) {
        rafRef.current = requestAnimationFrame(draw);
        return;
      }
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      let detected = 0;
      try {
        const result = landmarker.detectForVideo(video, performance.now());
        const rawHands = (result.landmarks || []) as Point[][];
        const rawHanded = (result as any).handedness || [];
        // Filter out ultra-low confidence phantom hand detections (< 0.55)
        const validIndices: number[] = [];
        for (let i = 0; i < rawHands.length; i++) {
          const score = rawHanded[i]?.[0]?.score;
          if (score === undefined || score >= 0.55) {
            validIndices.push(i);
          }
        }
        const filteredHands = validIndices.map((i) => rawHands[i]);
        const filteredHanded = validIndices.map((i) => rawHanded[i]);
        detected = filteredHands.length;
        handsCountRef.current = detected;
        setHandsCount(detected);

        const nowMs = Date.now();
        if (detected > 0) {
          lastHandSeenTimeRef.current = nowMs;
          for (const hand of filteredHands) {
            ctx.strokeStyle = '#42e8b4';
            ctx.fillStyle = '#fcd34d';
            ctx.lineWidth = 3;
            for (const [a, b] of HAND_LINKS) {
              if (hand[a] && hand[b]) {
                ctx.beginPath();
                ctx.moveTo(hand[a].x * canvas.width, hand[a].y * canvas.height);
                ctx.lineTo(hand[b].x * canvas.width, hand[b].y * canvas.height);
                ctx.stroke();
              }
            }
            for (const p of hand) {
              ctx.beginPath();
              ctx.arc(p.x * canvas.width, p.y * canvas.height, 4, 0, Math.PI * 2);
              ctx.fill();
            }
          }
        } else if (nowMs - lastHandSeenTimeRef.current > 700 && rollingBufferRef.current.length > 0) {
          // Reset rolling buffer & candidate streak cleanly when hand exits frame
          rollingBufferRef.current = [];
          candidateStreakRef.current = { label: '', count: 0 };
          setSignStage('WAITING FOR SIGN');
          setStatusMessage('Waiting for hand sign...');
        }
        frameCount++;
        if (frameCount % 2 === 0 && detected > 0) {
          const vec = extractVector(filteredHands, filteredHanded);
          const buf = rollingBufferRef.current;
          buf.push(vec);
          if (buf.length > 50) buf.shift();
          if (frameCount % 10 === 0) {
            setDebugInfo((prev) => ({ ...prev, frameCount, bufferLength: buf.length }));
          }
        }
      } catch {
        // ignore transient frame error
      }
      rafRef.current = requestAnimationFrame(draw);
    };
    rafRef.current = requestAnimationFrame(draw);
  }, []);

  async function startCamera() {
    if (cameraStatus === 'starting' || cameraStatus === 'ready') return;
    try {
      setCameraStatus('starting');
      cameraStatusRef.current = 'starting';
      setStatusMessage('Requesting camera permission…');
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Webcam not supported in this browser.');
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      streamRef.current = stream;
      const video = videoRef.current;
      if (!video) throw new Error('Video element missing.');
      video.srcObject = stream;
      video.playsInline = true;
      video.muted = true;
      await new Promise<void>((resolve, reject) => {
        const onLoaded = () => {
          video.removeEventListener('loadedmetadata', onLoaded);
          video.play().then(() => resolve()).catch(reject);
        };
        if (video.readyState >= 1) video.play().then(() => resolve()).catch(reject);
        else video.addEventListener('loadedmetadata', onLoaded);
      });

      setStatusMessage('Loading local MediaPipe HandLandmarker…');
      let vision;
      try { vision = await FilesetResolver.forVisionTasks(LOCAL_WASM_PATH); }
      catch { vision = await FilesetResolver.forVisionTasks(CDN_WASM_PATH); }
      try {
        landmarkerRef.current = await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: LOCAL_MODEL_PATH },
          runningMode: 'VIDEO',
          numHands: 2,
        });
      } catch {
        landmarkerRef.current = await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: CDN_MODEL_PATH },
          runningMode: 'VIDEO',
          numHands: 2,
        });
      }

      cameraStatusRef.current = 'ready';
      setCameraStatus('ready');
      isPausedRef.current = false;
      setIsPaused(false);
      setStatusMessage('Live offline recognition active.');
      setDebugInfo((prev) => ({ ...prev, recognitionState: 'ACTIVE' }));
      renderLoop();
      if (recognitionTimerRef.current) clearInterval(recognitionTimerRef.current);
      recognitionTimerRef.current = setInterval(runContinuousInference, 850);
    } catch (err: any) {
      stopCamera();
      setCameraStatus('error');
      cameraStatusRef.current = 'error';
      const msg =
        err?.name === 'NotAllowedError'
          ? 'Camera permission denied. Allow camera access in browser settings.'
          : err?.name === 'NotFoundError'
          ? 'No webcam detected.'
          : err?.message || 'Could not start camera.';
      setStatusMessage(`Error: ${msg}`);
      setDebugInfo((prev) => ({ ...prev, recognitionState: 'ERROR', lastError: msg }));
    }
  }

  function clearSentence() {
    if (editableText.trim()) {
      const item: HistoryItem = {
        id: `${Date.now()}`,
        sentence: editableText.trim(),
        english: naturalTranslation || undefined,
        confidence: overallConf || 0,
        time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
      };
      setHistory((prev) => [item, ...prev].slice(0, 12));
    }
    setEditableText('');
    setLatestWord('');
    setLatestWordConf(null);
    setNaturalTranslation(null);
    setOverallConf(null);
    setUncertainPrompt(null);
    lastRecognizedWordRef.current = '';
  }

  async function saveConfirmedFeedback(confirmedLabel: string) {
    if (!activeProfileId) {
      setFeedbackNotice('Select or create a user profile first in "Profiles & Personalization".');
      return;
    }
    const feats = lastSampleWindowRef.current.length > 0 ? lastSampleWindowRef.current : rollingBufferRef.current.slice(-15);
    if (feats.length === 0) {
      setFeedbackNotice('No landmark frames captured yet.');
      return;
    }
    const res = await fetch(`${API}/api/personalize/feedback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        profile_id: activeProfileId,
        task_type: uncertainPrompt?.taskType || (taskMode === 'alphabet' ? 'alphabet' : 'isolated'),
        predicted_label: uncertainPrompt?.rawLabel || latestWord || '',
        confirmed_label: confirmedLabel.trim().toUpperCase(),
        confidence: uncertainPrompt?.confidence || overallConf || 0,
        features: feats,
        confirmed_by_user: true,
      }),
    });
    if (res.ok) {
      const d = await res.json();
      setFeedbackNotice(`Saved verified example "${confirmedLabel.toUpperCase()}" (${d.verified_count} total for profile).`);
      setUncertainPrompt(null);
      setCorrectionInput('');
      refreshSystemData();
      loadProfileDetails(activeProfileId);
    } else {
      const err = await res.json().catch(() => ({ detail: 'Failed to save feedback' }));
      setFeedbackNotice(`Error: ${err.detail}`);
    }
  }

  // ---------------------------------------------------------------------------
  // Speech-to-Sign Actions (Clean separation of Mic ASR vs Manual Input + Video State)
  // ---------------------------------------------------------------------------
  const lookupSignPhrase = useCallback(async (text: string) => {
    const q = text.trim();
    if (!q) {
      setAsrError('Enter or transcribe a phrase first.');
      return;
    }
    setAsrError('');
    setVideoErrorMsg('');
    try {
      const res = await fetch(`${API}/api/speech-to-sign`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: q }),
      });
      if (!res.ok) {
        setAsrError(`Phrase lookup error (HTTP ${res.status}).`);
        return;
      }
      const data: SpeechToSignResult = await res.json();
      setS2sResult(data);
      setPlaylistIndex(0);
      setStickIndex(0);
      const hasVideos = Boolean(data.matched && ((data.playlist && data.playlist.length > 0) || data.video_url));
      const hasStick = Boolean(data.stick_figure_sequence && data.stick_figure_sequence.length > 0);
      if (hasVideos) {
        setDemoViewMode('video');
        setVideoState('loading');
      } else if (hasStick) {
        setDemoViewMode('stick_figure');
        setVideoState('idle');
      } else {
        setVideoState('idle');
      }
    } catch {
      setAsrError('Backend offline — cannot query local sign-video library.');
    }
  }, []);

  async function startMicRecording() {
    setAsrError('');
    setAsrRawTranscript('');
    setAsrConfidence(null);
    setAsrAudioStats(null);
    setRecSeconds(0);
    try {
      const rec = new WavRecorder();
      await rec.start();
      recorderRef.current = rec;
      setIsRecording(true);
      setAsrStatusMsg('Listening… speak clearly into your microphone.');
      if (recElapsedTimerRef.current) clearInterval(recElapsedTimerRef.current);
      recElapsedTimerRef.current = setInterval(() => {
        setRecSeconds((s) => Number((s + 0.1).toFixed(1)));
      }, 100);
    } catch (e: any) {
      setAsrError(
        e?.name === 'NotAllowedError'
          ? 'Microphone permission denied. Allow microphone access in browser settings.'
          : e?.message || 'Microphone failed to initialize.'
      );
      setAsrStatusMsg('Microphone error.');
    }
  }

  async function stopAndTranscribeMic() {
    if (recElapsedTimerRef.current) {
      clearInterval(recElapsedTimerRef.current);
      recElapsedTimerRef.current = null;
    }
    setIsRecording(false);
    if (!recorderRef.current) return;

    setIsTranscribing(true);
    setAsrStatusMsg('Transcribing audio locally with Vosk offline ASR…');
    try {
      const recResult = await recorderRef.current.stop();
      if (recResult.durationSec < 0.15) {
        setAsrError('Recording too short. Hold Record and speak for at least 1 second.');
        setAsrStatusMsg('Recording failed: too short.');
        return;
      }

      const form = new FormData();
      form.append('file', recResult.blob, 'speech.wav');
      const res = await fetch(`${API}/api/asr/transcribe`, { method: 'POST', body: form });
      const data = await res.json().catch(() => ({}));

      if (!res.ok) {
        setAsrError(data.detail || `Offline ASR failed (HTTP ${res.status}).`);
        setAsrStatusMsg('Transcription failed.');
        return;
      }

      const asr = data.asr || {};
      setAsrAudioStats(asr.audio_stats || { duration_sec: recResult.durationSec, rms: recResult.rmsLevel });

      if (!data.success || asr.status !== 'ok' || !asr.text) {
        setAsrRawTranscript('');
        setAsrConfidence(0);
        setS2sResult(null);
        setVideoState('idle');
        setAsrError(asr.message || 'No recognizable speech detected. Previous typed text was NOT substituted.');
        setAsrStatusMsg('Speech not recognized.');
        return;
      }

      // Update BOTH raw transcript display and editable box strictly from genuine ASR text
      setAsrRawTranscript(asr.text);
      setAsrConfidence(typeof asr.confidence === 'number' ? asr.confidence : null);
      setSpokenQuery(asr.text);
      setAsrStatusMsg(`Transcribed (${(asr.confidence * 100).toFixed(0)}% confidence).`);

      if (data.sign_match) {
        setS2sResult(data.sign_match);
        setPlaylistIndex(0);
        setStickIndex(0);
        const hasClips =
          data.sign_match.matched &&
          ((data.sign_match.playlist && data.sign_match.playlist.length > 0) || data.sign_match.video_url);
        const hasStick = Boolean(
          data.sign_match.stick_figure_sequence && data.sign_match.stick_figure_sequence.length > 0
        );
        if (hasClips) {
          setDemoViewMode('video');
          setVideoState('loading');
        } else if (hasStick) {
          setDemoViewMode('stick_figure');
          setVideoState('idle');
        } else {
          setVideoState('idle');
        }
      }
    } catch {
      setAsrError('Could not reach backend Vosk ASR service. Verify backend is running.');
      setAsrStatusMsg('Transcription failed.');
    } finally {
      setIsTranscribing(false);
    }
  }

  function clearSpeechToSign() {
    setAsrError('');
    setAsrRawTranscript('');
    setAsrConfidence(null);
    setAsrAudioStats(null);
    setSpokenQuery('');
    setS2sResult(null);
    setPlaylistIndex(0);
    setStickIndex(0);
    setDemoViewMode('video');
    setVideoState('idle');
    setVideoErrorMsg('');
    setAsrStatusMsg('Press Record and speak clearly into your microphone.');
  }

  function handleReplayVideo() {
    if (s2sResult?.playlist && s2sResult.playlist.length > 1) {
      setPlaylistIndex(0);
      setVideoState('loading');
    }
    const v = s2sVideoRef.current;
    if (!v) return;
    v.currentTime = 0;
    v.play().catch(() => {});
  }

  function handleToggleVideoPlay() {
    const v = s2sVideoRef.current;
    if (!v) return;
    if (v.paused) v.play().catch(() => {});
    else v.pause();
  }

  // ---------------------------------------------------------------------------
  // Profile & Personalization Actions
  // ---------------------------------------------------------------------------
  async function handleCreateProfile() {
    if (!newProfileName.trim()) return;
    if (!newProfileConsent) {
      setPersonalizeStatusMsg('Consent acknowledgement is required before creating a local profile.');
      return;
    }
    const res = await fetch(`${API}/api/profiles`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        display_name: newProfileName.trim(),
        consent_accepted: newProfileConsent,
        preferred_task: 'isolated',
        confidence_threshold: 0.35,
      }),
    });
    if (res.ok) {
      const d = await res.json();
      setNewProfileName('');
      setActiveProfileId(d.profile.profile_id);
      setPersonalizeStatusMsg(`Created isolated local profile "${d.profile.display_name}".`);
      refreshSystemData();
    }
  }

  async function handleTrainAdapter(pid: string) {
    setPersonalizeStatusMsg('Training & validating personal adapter (φ_u)…');
    const res = await fetch(`${API}/api/personalize/${pid}/train?task_type=isolated`, { method: 'POST' });
    const d = await res.json();
    setPersonalizeStatusMsg(d.notes || d.message || JSON.stringify(d));
    loadProfileDetails(pid);
    refreshSystemData();
  }

  async function handleRollback(pid: string, versionNum: number) {
    const res = await fetch(`${API}/api/personalize/${pid}/rollback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ version_num: versionNum, task_type: 'isolated' }),
    });
    if (res.ok) {
      setPersonalizeStatusMsg(`Rolled back active adapter to v${versionNum}.`);
      loadProfileDetails(pid);
      refreshSystemData();
    }
  }

  async function handleDeleteProfile(pid: string) {
    const res = await fetch(`${API}/api/profiles/${pid}`, { method: 'DELETE' });
    if (res.ok) {
      if (activeProfileId === pid) setActiveProfileId('');
      setPersonalizeStatusMsg('Deleted profile and all local verified examples.');
      refreshSystemData();
    }
  }

  const filteredPhrases = Array.from(new Set(libraryClips.map((c) => c.meaning)))
    .filter((p) => !phraseFilter.trim() || p.toLowerCase().includes(phraseFilter.trim().toLowerCase()));

  // ---------------------------------------------------------------------------
  // Render
  // ---------------------------------------------------------------------------
  return (
    <main className="shell">
      {/* Top Bar */}
      <header className="topbar">
        <div className="brand-cluster">
          <div className="brand-mark"><IconLogo size={24} /></div>
          <div>
            <div className="brand">
              SIGNIFY <span className="brand-badge">OFFLINE ISL</span>
            </div>
            <div className="subbrand">PERSONALIZED BIDIRECTIONAL SIGN LANGUAGE &amp; SPEECH TRANSLATOR</div>
          </div>
        </div>
        <div className="topbar-pills">
          <div className={`status-pill ${activeProfile ? 'ready' : ''}`}>
            <i />
            {activeProfile
              ? `${activeProfile.display_name.toUpperCase()} · ADAPTER v${activeProfile.active_adapter_version}`
              : 'SHARED BASE MODEL'}
          </div>
          <div className={`status-pill ${offlineStatus?.offline_asr?.offline_asr_ready ? 'ready' : 'paused'}`}>
            <i />
            {offlineStatus?.offline_asr?.offline_asr_ready ? 'VOSK + TTS OFFLINE READY' : 'CHECKING SPEECH'}
          </div>
          <div className={`status-pill ${backendConnected ? 'ready' : backendConnected === false ? 'error' : ''}`}>
            <i />
            {backendConnected === null ? 'CONNECTING…' : backendConnected ? 'API HEALTHY' : 'BACKEND OFFLINE'}
          </div>
        </div>
      </header>

      {/* Navigation Tabs */}
      <nav className="nav-tabs" aria-label="SIGNIFY Navigation">
        <button className={`nav-tab ${activeTab === 'dashboard' ? 'active' : ''}`} onClick={() => setActiveTab('dashboard')}>
          <IconDashboard /> Dashboard
        </button>
        <button className={`nav-tab ${activeTab === 'sign_to_speech' ? 'active' : ''}`} onClick={() => setActiveTab('sign_to_speech')}>
          <IconCamera /> Sign to Text &amp; Speech
        </button>
        <button className={`nav-tab ${activeTab === 'speech_to_sign' ? 'active' : ''}`} onClick={() => setActiveTab('speech_to_sign')}>
          <IconMic /> Speech to Sign
        </button>
        <button className={`nav-tab ${activeTab === 'profiles' ? 'active' : ''}`} onClick={() => setActiveTab('profiles')}>
          <IconUser /> Profiles &amp; Personalization
        </button>
        <button className={`nav-tab ${activeTab === 'system_status' ? 'active' : ''}`} onClick={() => setActiveTab('system_status')}>
          <IconCpu /> Models, Datasets &amp; Offline Status
        </button>
      </nav>

      {/* ==================== TAB 1: DASHBOARD ==================== */}
      {activeTab === 'dashboard' && (
        <section>
          <div className="hero-card">
            <div className="eyebrow">ZERO-CLOUD · ON-DEVICE MULTIMODAL ISL ENGINE</div>
            <h1>
              Natural Bidirectional ISL.<br />
              <em>Personalized, offline, verifiable.</em>
            </h1>
            <p>
              SIGNIFY bridges Deaf and hearing communication completely offline on Apple Silicon:
              multi-task sign recognition (Static Alphabet, Continuous Fingerspelling, Isolated Signs,
              and Continuous Gloss Sentences), per-user validated adapters, offline Vosk Indian-English ASR,
              curated H.264 ISL video playback, and offline speech synthesis.
            </p>
            <div className="actions">
              <button className="primary" onClick={() => setActiveTab('sign_to_speech')}>
                <IconCamera /> Launch Sign-to-Speech
              </button>
              <button className="secondary" onClick={() => setActiveTab('speech_to_sign')}>
                <IconMic /> Launch Speech-to-Sign
              </button>
              <button className="secondary" onClick={() => setActiveTab('profiles')}>
                <IconUser /> Manage User Profiles
              </button>
            </div>
          </div>

          <div className="grid-4" style={{ marginBottom: 20 }}>
            <div className="stat-card">
              <div className="stat-label">Registered AI Models</div>
              <div className="stat-val">{Object.keys(registryData).length || 0}</div>
              <div className="stat-sub">Alphabet · Fingerspelling · Isolated v3 · Continuous v2</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Verified H.264 Sign Clips</div>
              <div className="stat-val">{offlineStatus?.sign_videos_verified ?? libraryClips.length}</div>
              <div className="stat-sub">100 supported ISL-CSLRT phrases</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Offline Speech Engine</div>
              <div className="stat-val">{offlineStatus?.offline_asr?.offline_asr_ready ? 'READY' : '—'}</div>
              <div className="stat-sub">Vosk en-IN ASR + {offlineStatus?.offline_tts?.engine || 'local'} TTS</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Local User Profiles</div>
              <div className="stat-val">{profiles.length}</div>
              <div className="stat-sub">Isolated SQLite store &amp; versioned rollback</div>
            </div>
          </div>

          <div className="grid-2">
            <div className="panel">
              <div className="panel-head">
                <div className="panel-head-left">
                  <span className="step-badge">PATH A</span>
                  <h2>Sign-to-Text &amp; Offline Speech</h2>
                </div>
                <span className="chip-tag fast">{healthPayload?.isolated_active_model || 'isolated_v3'}</span>
              </div>
              <p className="empty" style={{ marginBottom: 16 }}>
                Webcam → Local MediaPipe HandLandmarker (126-d canonical L/R) → Multi-window temporal smoothing
                + User Adapter (φ_u) → Confidence-gated confirmation → Editable text &amp; offline WAV TTS.
              </p>
              <button className="primary" onClick={() => setActiveTab('sign_to_speech')}>
                <IconCamera /> Open Sign-to-Speech Workspace
              </button>
            </div>

            <div className="panel">
              <div className="panel-head">
                <div className="panel-head-left">
                  <span className="step-badge">PATH B</span>
                  <h2>Offline Speech-to-Sign</h2>
                </div>
                <span className="chip-tag fast">H.264 VERIFIED</span>
              </div>
              <p className="empty" style={{ marginBottom: 16 }}>
                Microphone 16kHz PCM → Offline Vosk Indian-English ASR (pause-aware multi-segment decoding)
                → Phrase normalization &amp; synonym lookup → Verified H.264 sign video playback with unsupported-word detection.
              </p>
              <button className="primary" onClick={() => setActiveTab('speech_to_sign')}>
                <IconMic /> Open Speech-to-Sign Workspace
              </button>
            </div>
          </div>
        </section>
      )}

      {/* ==================== TAB 2: SIGN TO TEXT & SPEECH ==================== */}
      {activeTab === 'sign_to_speech' && (
        <section>
          <div className="mode-bar">
            <span className="mono" style={{ fontSize: 11, color: '#94a3b8' }}>TASK PIPELINE:</span>
            {([
              ['auto', 'Auto (Isolated → Continuous)'],
              ['isolated', 'Isolated Words (113)'],
              ['alphabet', 'Static Alphabet (A–Z)'],
              ['fingerspelling', 'Continuous Fingerspelling'],
              ['continuous', 'Continuous Sentences (164)'],
            ] as [TaskMode, string][]).map(([m, label]) => (
              <button key={m} className={`mode-pill ${taskMode === m ? 'active' : ''}`} onClick={() => setTaskMode(m)}>
                {label}
              </button>
            ))}
          </div>

          <div className="workspace">
            {/* Left Panel: Camera + Landmarks + Controls */}
            <div className="panel">
              <div className="panel-head">
                <div className="panel-head-left">
                  <span className="step-badge">01</span>
                  <h2>Live Camera &amp; Landmark Vision</h2>
                </div>
                {latencyMs !== null && <span className="chip-tag fast">⚡ {latencyMs.toFixed(0)} ms</span>}
              </div>

              <div className="video-frame">
                <video ref={videoRef} playsInline muted autoPlay />
                <canvas ref={canvasRef} />
                {cameraStatus === 'ready' && (
                  <div className={`rec-overlay-badge ${isPaused ? 'paused' : 'active'}`}>
                    <i />
                    <span>{isPaused ? 'PAUSED' : `${signStage} · ${taskMode.toUpperCase()}`}</span>
                  </div>
                )}
                {cameraStatus !== 'idle' && (
                  <div className={`hands-badge ${handsCount === 0 ? 'none' : ''}`}>
                    <span>{handsCount} {handsCount === 1 ? 'hand' : 'hands'}</span>
                  </div>
                )}
                {cameraStatus === 'idle' && (
                  <div className="video-placeholder">
                    <IconCamera size={38} />
                    <strong>Camera Offline</strong>
                    <span style={{ fontSize: 12 }}>Click &quot;Start Camera&quot; to stream local MediaPipe hand landmarks</span>
                  </div>
                )}
              </div>

              <div className={`message-bar ${cameraStatus === 'error' ? 'error' : ''}`} role="status">
                {statusMessage}
              </div>

              <div className="actions">
                {cameraStatus === 'idle' || cameraStatus === 'error' ? (
                  <button className="primary" onClick={startCamera}>
                    <IconPlay /> Start Camera
                  </button>
                ) : (
                  <>
                    <button className="primary" onClick={() => setIsPaused((p) => !p)}>
                      {isPaused ? <><IconPlay /> Resume Recognition</> : <><IconPause /> Pause Recognition</>}
                    </button>
                    <button className="secondary" onClick={stopCamera}>Stop Camera</button>
                  </>
                )}
              </div>

              <div className="debug-panel">
                <div className="debug-header" onClick={() => setShowDebug((d) => !d)}>
                  <span>Vision &amp; Inference Diagnostics</span>
                  <span>{showDebug ? 'Hide ▲' : 'Show ▼'}</span>
                </div>
                {showDebug && (
                  <div className="debug-body">
                    <div className="debug-row"><span>State / Task:</span><span className="debug-val">{debugInfo.recognitionState} · {taskMode}</span></div>
                    <div className="debug-row"><span>Window Buffer:</span><span className="debug-val">{debugInfo.bufferLength} frames (motion={debugInfo.lastMotion})</span></div>
                    <div className="debug-row"><span>Active Models:</span><span className="debug-val">{debugInfo.modelStatus}</span></div>
                    <div className="debug-row"><span>Inference #{debugInfo.inferenceCount}:</span><span className="debug-val">{debugInfo.lastInferenceStatus}</span></div>
                    <div className="debug-row"><span>Raw Tokens:</span><span className="debug-val">{debugInfo.backendRawTokens || '—'}</span></div>
                    <div className="debug-row"><span>Note:</span><span className="debug-val">{debugInfo.backendNote || '—'}</span></div>
                  </div>
                )}
              </div>
            </div>

            {/* Right Panel: Translation + Confirmation + Offline TTS + History */}
            <div className="result-column">
              <div className="panel">
                <div className="panel-head">
                  <div className="panel-head-left">
                    <span className="step-badge">02</span>
                    <h2>Live Translation &amp; Offline Speech</h2>
                  </div>
                  {modelUsed && <span className="chip-tag">{modelUsed}</span>}
                </div>

                <div className="spotlight-card">
                  <div>
                    <div className="spotlight-label">
                      Latest Recognized Sign · <span style={{ color: '#42e8b4' }}>{signStage}</span>
                    </div>
                    <div className={`spotlight-word ${!latestWord ? 'empty-word' : ''}`}>
                      {latestWord || (backendConnected === false ? 'Backend offline' : 'Waiting for hand sign...')}
                    </div>
                  </div>
                  {latestWordConf !== null && (
                    <span className="chip-tag fast">{(latestWordConf * 100).toFixed(1)}% conf</span>
                  )}
                </div>

                {uncertainPrompt && (
                  <div className="confirm-banner">
                    <h4><IconAlert /> Uncertain Prediction ({(uncertainPrompt.confidence * 100).toFixed(1)}%)</h4>
                    <p>Confirm one candidate or enter the true label below. Only confirmed examples train your personal adapter:</p>
                    <div className="alt-chips">
                      {uncertainPrompt.alternatives.map((alt) => (
                        <button key={alt.label} className="alt-chip" onClick={() => saveConfirmedFeedback(alt.label)}>
                          Confirm &quot;{alt.label}&quot; ({(alt.confidence * 100).toFixed(0)}%)
                        </button>
                      ))}
                    </div>
                    <div className="inline-input-row">
                      <input
                        className="text-input"
                        value={correctionInput}
                        onChange={(e) => setCorrectionInput(e.target.value)}
                        placeholder="Type true gloss label (e.g. WATER)…"
                      />
                      <button className="secondary" disabled={!correctionInput.trim()} onClick={() => saveConfirmedFeedback(correctionInput)}>
                        Save Correction
                      </button>
                    </div>
                  </div>
                )}

                {feedbackNotice && <div className="message-bar success">{feedbackNotice}</div>}

                <div className="sentence-card">
                  <div className="sentence-header">
                    <span className="sentence-title">ASSEMBLED SENTENCE (EDITABLE)</span>
                    {latestWord && activeProfileId && (
                      <button className="text-button" onClick={() => saveConfirmedFeedback(latestWord)}>
                        + Confirm &quot;{latestWord}&quot;
                      </button>
                    )}
                  </div>
                  <textarea
                    className="textarea-input"
                    value={editableText}
                    onChange={(e) => setEditableText(e.target.value)}
                    placeholder="Recognized signs / letters appear here automatically. Edit text before speaking if needed…"
                  />
                  {naturalTranslation && (
                    <div className="natural-trans">English Meaning: &quot;{naturalTranslation}&quot;</div>
                  )}
                </div>

                {overallConf !== null && (
                  <div className="confidence-container">
                    <span className="mono">Confidence</span>
                    <div className="confidence-bar-bg">
                      <div className="confidence-bar-fill" style={{ width: `${Math.round(overallConf * 100)}%` }} />
                    </div>
                    <span className="mono" style={{ color: '#42e8b4', fontWeight: 700 }}>{(overallConf * 100).toFixed(1)}%</span>
                  </div>
                )}

                <div className="actions">
                  <button className="primary" onClick={() => speakText(editableText)} disabled={!editableText.trim() || speaking}>
                    <IconVolume /> {speaking ? 'Speaking…' : 'Speak Offline'}
                  </button>
                  <button className="secondary" onClick={() => speakText(lastSpokenText || editableText)} disabled={!(lastSpokenText || editableText.trim())}>
                    <IconReplay /> Replay
                  </button>
                  <button className="secondary" onClick={stopSpeech} disabled={!speaking}>
                    Stop
                  </button>
                  <button className={`secondary ${voiceMuted ? 'active' : ''}`} onClick={() => setVoiceMuted((v) => !v)}>
                    {voiceMuted ? 'Muted' : 'Auto Speak'}
                  </button>
                  <button
                    className="secondary"
                    onClick={() => {
                      navigator.clipboard.writeText(editableText);
                      setCopied(true);
                      setTimeout(() => setCopied(false), 1800);
                    }}
                    disabled={!editableText.trim()}
                  >
                    {copied ? <><IconCheck /> Copied</> : <><IconCopy /> Copy</>}
                  </button>
                  <button className="secondary" onClick={clearSentence} disabled={!editableText.trim()}>
                    <IconTrash /> Clear
                  </button>
                </div>
              </div>

              <div className="panel">
                <div className="panel-head">
                  <div className="panel-head-left">
                    <span className="step-badge">03</span>
                    <h2>Recognition History</h2>
                  </div>
                  {history.length > 0 && <button className="text-button" onClick={() => setHistory([])}>Clear all</button>}
                </div>
                {history.length === 0 ? (
                  <div className="empty">Cleared translations are archived here for one-click offline replay.</div>
                ) : (
                  <ul className="history-list">
                    {history.map((item) => (
                      <li key={item.id} className="history-item" onClick={() => speakText(item.sentence)}>
                        <div>
                          <strong>{item.sentence}</strong>
                          <div className="mono" style={{ fontSize: 10, color: '#94a3b8', marginTop: 2 }}>
                            {item.time} · {(item.confidence * 100).toFixed(0)}% conf
                          </div>
                        </div>
                        <span className="chip-tag fast"><IconVolume size={13} /> Speak</span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* ==================== TAB 3: SPEECH TO SIGN ==================== */}
      {activeTab === 'speech_to_sign' && (
        <section className="workspace">
          {/* Left Panel: Microphone + Vosk Transcription + Editable Box + Phrases */}
          <div className="panel">
            <div className="panel-head">
              <div className="panel-head-left">
                <span className="step-badge">01</span>
                <h2>Offline Vosk Microphone &amp; Phrase Input</h2>
              </div>
              <span className={`chip-tag ${offlineStatus?.offline_asr?.offline_asr_ready ? 'fast' : 'warn'}`}>
                {offlineStatus?.offline_asr?.offline_asr_ready ? 'VOSK en-IN READY' : 'ASR UNAVAILABLE'}
              </span>
            </div>

            <div className={`mic-studio-card ${isRecording ? 'recording' : ''}`}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                  <IconMic size={20} />
                  <div>
                    <div style={{ fontWeight: 700, fontSize: 13 }}>
                      {isRecording ? `Recording Audio (${recSeconds.toFixed(1)}s)` : isTranscribing ? 'Transcribing Offline…' : 'Offline Speech Capture'}
                    </div>
                    <div className="mono" style={{ fontSize: 11, color: '#94a3b8' }}>{asrStatusMsg}</div>
                  </div>
                </div>
                <div className="mic-wave" aria-hidden="true">
                  <span /><span /><span /><span /><span />
                </div>
              </div>

              <div className="actions">
                {!isRecording ? (
                  <button className="primary" onClick={startMicRecording} disabled={isTranscribing}>
                    <IconMic /> Record Mic
                  </button>
                ) : (
                  <button className="primary danger" onClick={stopAndTranscribeMic}>
                    <IconPause /> Stop &amp; Transcribe
                  </button>
                )}
                <button className="secondary" onClick={clearSpeechToSign} disabled={isRecording || isTranscribing}>
                  <IconTrash /> Clear
                </button>
              </div>
            </div>

            {asrError && (
              <div className="message-bar error">
                <IconAlert /> {asrError}
              </div>
            )}

            {asrRawTranscript && (
              <div className="spotlight-card" style={{ marginBottom: 14 }}>
                <div>
                  <div className="spotlight-label">Vosk Microphone Transcript</div>
                  <div style={{ fontSize: 15, fontWeight: 700, color: '#e2e8f0', marginTop: 4 }}>{asrRawTranscript}</div>
                  {asrAudioStats && (
                    <div className="mono" style={{ fontSize: 10, color: '#94a3b8', marginTop: 4 }}>
                      Audio: {asrAudioStats.duration_sec}s · Peak {(Number(asrAudioStats.rms || 0) * 100).toFixed(2)}%
                    </div>
                  )}
                </div>
                {asrConfidence !== null && (
                  <span className={`chip-tag ${asrConfidence >= 0.65 ? 'fast' : 'warn'}`}>
                    {(asrConfidence * 100).toFixed(0)}% ASR conf
                  </span>
                )}
              </div>
            )}

            <div className="sentence-card">
              <div className="sentence-header">
                <span className="sentence-title">SENTENCE TO TRANSLATE (EDITABLE)</span>
              </div>
              <div className="inline-input-row">
                <input
                  className="text-input"
                  value={spokenQuery}
                  onChange={(e) => setSpokenQuery(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && lookupSignPhrase(spokenQuery)}
                  placeholder="Transcribed speech appears here (or type e.g. 'bring water for me')…"
                />
                <button className="primary" onClick={() => lookupSignPhrase(spokenQuery)} disabled={!spokenQuery.trim()}>
                  Find Sign Video
                </button>
              </div>
            </div>

            <div>
              <div className="inline-input-row" style={{ marginBottom: 10 }}>
                <span className="mono" style={{ fontSize: 10, color: '#94a3b8' }}>
                  SUPPORTED ISL PHRASES ({filteredPhrases.length} H.264 VERIFIED):
                </span>
                <input
                  className="text-input"
                  style={{ maxWidth: 210, padding: '6px 10px', fontSize: 12 }}
                  value={phraseFilter}
                  onChange={(e) => setPhraseFilter(e.target.value)}
                  placeholder="Filter phrases…"
                />
              </div>
              <div className="alt-chips" style={{ maxHeight: 165, overflowY: 'auto' }}>
                {filteredPhrases.slice(0, 24).map((phrase) => (
                  <button
                    key={phrase}
                    className={`mode-pill ${spokenQuery.toLowerCase() === phrase.toLowerCase() ? 'active' : ''}`}
                    onClick={() => {
                      setSpokenQuery(phrase);
                      lookupSignPhrase(phrase);
                    }}
                  >
                    {phrase}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Right Panel: Multi-Stage H.264 Video Playlist Player + Gloss Sequence */}
          <div className="panel">
            <div className="panel-head">
              <div className="panel-head-left">
                <span className="step-badge">02</span>
                <h2>Sign Language Video Player</h2>
              </div>
              {s2sResult && (
                <span
                  className={`chip-tag ${
                    s2sResult.translation_status === 'EXACT DATASET MATCH' ||
                    s2sResult.translation_status === 'GLOSS-BASED TRANSLATION' ||
                    s2sResult.translation_status === 'STICK-FIGURE FALLBACK' ||
                    s2sResult.translation_status === 'HYBRID VIDEO + STICK-FIGURE'
                      ? 'fast'
                      : 'warn'
                  }`}
                >
                  {s2sResult.translation_status || (s2sResult.matched ? 'MATCHED' : 'UNSUPPORTED VOCABULARY')}
                </span>
              )}
            </div>

            {s2sResult ? (
              (() => {
                const playlist = s2sResult.playlist && s2sResult.playlist.length > 0
                  ? s2sResult.playlist
                  : s2sResult.matched && s2sResult.clip && s2sResult.video_url
                  ? [
                      {
                        clip_id: s2sResult.clip.clip_id,
                        gloss: s2sResult.clip.gloss_label,
                        meaning: s2sResult.clip.meaning,
                        video_filename: s2sResult.clip.video_filename,
                        video_url: s2sResult.video_url,
                        duration_sec: s2sResult.clip.duration_sec,
                      },
                    ]
                  : [];
                const stickSeq = s2sResult.stick_figure_sequence || [];
                const activeClip = playlist[playlistIndex] || playlist[0] || null;
                const activeView: 'video' | 'stick_figure' =
                  demoViewMode === 'stick_figure' && stickSeq.length > 0
                    ? 'stick_figure'
                    : playlist.length > 0
                    ? 'video'
                    : 'stick_figure';
                const isComplete =
                  s2sResult.translation_status === 'EXACT DATASET MATCH' ||
                  s2sResult.translation_status === 'GLOSS-BASED TRANSLATION' ||
                  s2sResult.translation_status === 'STICK-FIGURE FALLBACK' ||
                  s2sResult.translation_status === 'HYBRID VIDEO + STICK-FIGURE';

                return (
                  <div>
                    {(playlist.length > 0 || stickSeq.length > 0) && (
                      <div className="view-toggle" role="tablist" aria-label="Sign Demonstration Mode">
                        <button
                          className={activeView === 'video' ? 'active' : ''}
                          disabled={playlist.length === 0}
                          onClick={() => setDemoViewMode('video')}
                        >
                          Video Demonstration {playlist.length > 0 ? `(${playlist.length})` : '(Unavailable)'}
                        </button>
                        <button
                          className={activeView === 'stick_figure' ? 'active' : ''}
                          disabled={stickSeq.length === 0}
                          onClick={() => setDemoViewMode('stick_figure')}
                        >
                          Stick Figure Demonstration {stickSeq.length > 0 ? `(${stickSeq.length})` : '(Unavailable)'}
                        </button>
                      </div>
                    )}

                    {activeView === 'stick_figure' && stickSeq.length > 0 ? (
                      <StickFigurePlayer
                        gestures={stickSeq}
                        activeIndex={stickIndex}
                        onIndexChange={setStickIndex}
                      />
                    ) : playlist.length > 0 && activeClip ? (
                      <>
                        <div className="video-player-box" style={{ marginBottom: 14 }}>
                          {videoState === 'loading' && (
                            <div className="video-loading-overlay">
                              <div className="spinner" />
                              <span>Loading verified H.264 sign clip ({activeClip.gloss})…</span>
                            </div>
                          )}
                          {videoState === 'error' ? (
                            <div className="video-placeholder">
                              <IconAlert size={32} />
                              <strong>Video Playback Failed</strong>
                              <span style={{ fontSize: 12 }}>{videoErrorMsg || 'Could not decode video stream.'}</span>
                            </div>
                          ) : (
                            <video
                              ref={s2sVideoRef}
                              key={`${activeClip.clip_id}-${playlistIndex}`}
                              src={`${API}${activeClip.video_url}`}
                              controls
                              autoPlay
                              muted
                              loop={playlist.length === 1}
                              playsInline
                              preload="auto"
                              onLoadStart={() => setVideoState('loading')}
                              onCanPlay={() => {
                                if (s2sVideoRef.current && s2sVideoRef.current.paused) {
                                  s2sVideoRef.current.play().catch(() => setVideoState('paused'));
                                }
                              }}
                              onPlaying={() => setVideoState('playing')}
                              onPause={() => setVideoState((cur) => (cur === 'error' ? 'error' : 'paused'))}
                              onEnded={() => {
                                if (playlistIndex + 1 < playlist.length) {
                                  setPlaylistIndex((idx) => idx + 1);
                                  setVideoState('loading');
                                } else {
                                  setVideoState('paused');
                                }
                              }}
                              onError={() => {
                                setVideoState('error');
                                setVideoErrorMsg(`Failed loading ${activeClip.video_filename}. Verify backend is running.`);
                              }}
                            />
                          )}
                        </div>

                        <div className="actions" style={{ marginBottom: 14 }}>
                          <button className="primary" onClick={handleToggleVideoPlay}>
                            {videoState === 'playing' ? <><IconPause /> Pause Clip</> : <><IconPlay /> Play Clip</>}
                          </button>
                          {playlist.length > 1 && (
                            <>
                              <button
                                className="secondary"
                                disabled={playlistIndex <= 0}
                                onClick={() => {
                                  setPlaylistIndex((i) => Math.max(0, i - 1));
                                  setVideoState('loading');
                                }}
                              >
                                Prev Gloss
                              </button>
                              <button
                                className="secondary"
                                disabled={playlistIndex >= playlist.length - 1}
                                onClick={() => {
                                  setPlaylistIndex((i) => Math.min(playlist.length - 1, i + 1));
                                  setVideoState('loading');
                                }}
                              >
                                Next Gloss
                              </button>
                            </>
                          )}
                          <button className="secondary" onClick={handleReplayVideo}>
                            <IconReplay /> {playlist.length > 1 ? 'Replay Sequence' : 'Replay from Start'}
                          </button>
                        </div>
                      </>
                    ) : (
                      <div className="video-player-box" style={{ marginBottom: 14 }}>
                        <div className="video-placeholder">
                          <IconAlert size={34} />
                          <strong>No Verified Sign Video or Stick-Figure Gesture</strong>
                          <span style={{ fontSize: 12 }}>{s2sResult.message}</span>
                        </div>
                      </div>
                    )}

                    <div className="spotlight-card" style={{ marginBottom: 12 }}>
                      <div style={{ width: '100%' }}>
                        <div className="spotlight-label" style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 6 }}>
                          <span>
                            Method: <strong>{s2sResult.translation_method || 'Exact Match'}</strong>
                            {activeView === 'video' && playlist.length > 1 ? ` · Playing Clip ${playlistIndex + 1} / ${playlist.length}` : ''}
                            {activeView === 'stick_figure' && stickSeq.length > 1 ? ` · Gesture ${stickIndex + 1} / ${stickSeq.length}` : ''}
                          </span>
                          <span>{isComplete ? 'Complete Translation' : (playlist.length > 0 || stickSeq.length > 0) ? 'Partial Translation' : 'Unsupported'}</span>
                        </div>

                        <div style={{ fontSize: 13, color: '#cbd5e1', marginTop: 6 }}>
                          <strong>Recognized English:</strong> {s2sResult.input_text}
                        </div>

                        {s2sResult.gloss_items && s2sResult.gloss_items.length > 0 ? (
                          <div style={{ marginTop: 10 }}>
                            <div className="mono" style={{ fontSize: 10, color: '#94a3b8', marginBottom: 6 }}>
                              ISL GLOSS SEQUENCE ({s2sResult.gloss_sequence?.join(' → ') || ''}):
                            </div>
                            <div className="alt-chips">
                              {s2sResult.gloss_items.map((item, idx) => {
                                const plIdx = playlist.findIndex((p) => p.clip_id === item.clip_id);
                                const sfIdx = item.stick_figure
                                  ? stickSeq.findIndex((g) => g.gesture_id === item.stick_figure?.gesture_id)
                                  : -1;
                                const isActiveChip =
                                  (activeView === 'video' && plIdx >= 0 && plIdx === playlistIndex) ||
                                  (activeView === 'stick_figure' && sfIdx >= 0 && sfIdx === stickIndex);
                                const badge =
                                  item.display_mode === 'video'
                                    ? 'Video'
                                    : item.display_mode === 'stick_figure'
                                    ? 'Stick Figure'
                                    : 'Missing';
                                return (
                                  <button
                                    key={`${item.gloss}-${idx}`}
                                    disabled={!item.available}
                                    className={`mode-pill ${isActiveChip ? 'active' : ''}`}
                                    style={{
                                      opacity: item.available ? 1 : 0.6,
                                      borderColor: item.available ? undefined : '#f59e0b',
                                    }}
                                    onClick={() => {
                                      if (plIdx >= 0) {
                                        setDemoViewMode('video');
                                        setPlaylistIndex(plIdx);
                                        setVideoState('loading');
                                      } else if (sfIdx >= 0) {
                                        setDemoViewMode('stick_figure');
                                        setStickIndex(sfIdx);
                                      }
                                    }}
                                  >
                                    {item.gloss} · {badge}
                                  </button>
                                );
                              })}
                            </div>
                          </div>
                        ) : (
                          <div className="spotlight-word" style={{ marginTop: 6 }}>
                            {s2sResult.clip?.gloss_label || 'UNSUPPORTED'}
                          </div>
                        )}

                        {activeView === 'video' && activeClip && (
                          <div className="mono" style={{ fontSize: 10, color: '#64748b', marginTop: 8 }}>
                            Active Clip: {activeClip.video_filename} ({activeClip.duration_sec || '?'}s)
                          </div>
                        )}
                      </div>
                    </div>

                    {s2sResult.unsupported_words && s2sResult.unsupported_words.length > 0 && (
                      <div className="confirm-banner">
                        <h4><IconAlert /> Unsupported Words ({s2sResult.unsupported_words.length})</h4>
                        <p>
                          No verified ISL video or stick-figure gesture was found for: <strong>{s2sResult.unsupported_words.join(', ')}</strong>.
                          {(playlist.length > 0 || stickSeq.length > 0) ? ' Remaining glosses are shown as a partial translation.' : ''}
                        </p>
                        {s2sResult.suggestions.length > 0 && (
                          <div>
                            <div className="mono" style={{ fontSize: 10, marginBottom: 8, color: '#fcd34d' }}>
                              AVAILABLE SIGN ALTERNATIVES:
                            </div>
                            <div className="alt-chips">
                              {s2sResult.suggestions.map((sug) => (
                                <button key={sug} className="alt-chip" onClick={() => { setSpokenQuery(sug); lookupSignPhrase(sug); }}>
                                  {sug}
                                </button>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                );
              })()
            ) : (
              <div className="video-player-box">
                <div className="video-placeholder">
                  <IconPlay size={36} />
                  <strong>No Sign Video Selected</strong>
                  <span style={{ fontSize: 12 }}>Record speech via Vosk or select a supported phrase to play its verified H.264 ISL video.</span>
                </div>
              </div>
            )}
          </div>
        </section>
      )}

      {/* ==================== TAB 4: PROFILES & PERSONALIZATION ==================== */}
      {activeTab === 'profiles' && (
        <section className="grid-2">
          <div className="panel">
            <div className="panel-head">
              <div className="panel-head-left">
                <span className="step-badge">01</span>
                <h2>User Profiles (Local SQLite Isolation)</h2>
              </div>
            </div>

            <div className="inline-input-row" style={{ marginBottom: 10 }}>
              <input
                className="text-input"
                value={newProfileName}
                onChange={(e) => setNewProfileName(e.target.value)}
                placeholder="New user profile name (e.g. Rachit)…"
              />
              <button className="primary" onClick={handleCreateProfile} disabled={!newProfileName.trim()}>Create Profile</button>
            </div>
            <label style={{ display: 'flex', gap: 8, alignItems: 'center', fontSize: 12, color: '#94a3b8', marginBottom: 16 }}>
              <input type="checkbox" checked={newProfileConsent} onChange={(e) => setNewProfileConsent(e.target.checked)} />
              Consent to local-only SQLite storage for confirmed landmark examples (never uploaded externally).
            </label>

            {personalizeStatusMsg && <div className="message-bar success">{personalizeStatusMsg}</div>}

            {profiles.length === 0 ? (
              <div className="empty">No local profiles created yet. Create one above to enable personalized adaptation.</div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {profiles.map((p) => (
                  <div
                    key={p.profile_id}
                    className="stat-card"
                    style={{ borderColor: p.profile_id === activeProfileId ? 'var(--mint)' : undefined }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                      <div>
                        <strong style={{ fontSize: 15 }}>{p.display_name}</strong>
                        <div className="mono" style={{ fontSize: 11, color: '#94a3b8', marginTop: 3 }}>
                          {p.profile_id} · {p.verified_count || 0} verified examples · Adapter v{p.active_adapter_version}
                        </div>
                      </div>
                      <div style={{ display: 'flex', gap: 7 }}>
                        <button className={`mode-pill ${p.profile_id === activeProfileId ? 'active' : ''}`} onClick={() => setActiveProfileId(p.profile_id)}>
                          {p.profile_id === activeProfileId ? '✓ Active' : 'Select'}
                        </button>
                        <button className="secondary" style={{ padding: '6px 11px' }} onClick={() => handleDeleteProfile(p.profile_id)}>
                          Delete
                        </button>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="panel">
            <div className="panel-head">
              <div className="panel-head-left">
                <span className="step-badge">02</span>
                <h2>Personal Adapter, History &amp; Vocabulary</h2>
              </div>
            </div>

            {!activeProfile ? (
              <div className="empty">Select a profile to train personal adapters (φ_u), view personalized vocabulary, and inspect recognition history.</div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
                <div>
                  <p className="empty" style={{ marginTop: 0 }}>
                    Profile <strong>{activeProfile.display_name}</strong> has <strong>{activeProfile.verified_count || 0}</strong> explicitly verified examples.
                    Updates freeze the shared base model and pass a regression validation gate before activation.
                  </p>
                  <div className="actions">
                    <button className="primary" onClick={() => handleTrainAdapter(activeProfile.profile_id)}>
                      Train &amp; Validate Adapter (φ_u)
                    </button>
                    <button className="secondary" onClick={() => handleRollback(activeProfile.profile_id, 0)}>
                      Rollback to Base (v0)
                    </button>
                  </div>
                </div>

                <div>
                  <div className="sentence-title" style={{ marginBottom: 8 }}>ADAPTER VERSIONS</div>
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead><tr><th>Ver</th><th>Examples</th><th>Val Acc</th><th>Status</th><th>Action</th></tr></thead>
                      <tbody>
                        {adapterVersions.length === 0 ? (
                          <tr><td colSpan={5} className="empty">No personal adapter versions trained yet (using shared Base v0).</td></tr>
                        ) : (
                          adapterVersions.map((v) => (
                            <tr key={v.version_id}>
                              <td>v{v.version_num} {v.is_active ? '★' : ''}</td>
                              <td>{v.num_examples}</td>
                              <td>{(v.baseline_val_acc * 100).toFixed(0)}% → {(v.personalized_val_acc * 100).toFixed(0)}%</td>
                              <td>{v.status}</td>
                              <td>
                                {!v.is_active && (
                                  <button className="text-button" onClick={() => handleRollback(activeProfile.profile_id, v.version_num)}>
                                    Activate
                                  </button>
                                )}
                              </td>
                            </tr>
                          ))
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div>
                  <div className="sentence-title" style={{ marginBottom: 8 }}>PERSONALIZED VOCABULARY ({profileVocab.length} SIGNS)</div>
                  {profileVocab.length === 0 ? (
                    <div className="empty">Confirm uncertain or corrected signs in Sign-to-Speech to build your personal vocabulary.</div>
                  ) : (
                    <div className="alt-chips">
                      {profileVocab.map((pv) => (
                        <span key={`${pv.label}-${pv.task_type}`} className="chip-tag fast">
                          {pv.label} × {pv.example_count}
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                <div>
                  <div className="sentence-title" style={{ marginBottom: 8 }}>VERIFIED CORRECTIONS ({profileExamples.length}) &amp; RECOGNITION LOG ({profileHistory.length})</div>
                  <div className="table-wrap" style={{ maxHeight: 180, overflowY: 'auto' }}>
                    <table className="data-table">
                      <thead><tr><th>Time</th><th>Mode</th><th>Recognized Text</th><th>Conf</th></tr></thead>
                      <tbody>
                        {profileHistory.length === 0 ? (
                          <tr><td colSpan={4} className="empty">No profile recognition events logged yet.</td></tr>
                        ) : (
                          profileHistory.slice(0, 12).map((h) => (
                            <tr key={h.history_id}>
                              <td className="mono">{String(h.created_at).slice(11, 19)}</td>
                              <td>{h.task_type}</td>
                              <td><strong>{h.recognized_text}</strong></td>
                              <td>{(Number(h.confidence) * 100).toFixed(0)}%</td>
                            </tr>
                          ))
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}
          </div>
        </section>
      )}

      {/* ==================== TAB 5: MODELS, DATASETS & OFFLINE STATUS ==================== */}
      {activeTab === 'system_status' && (
        <section style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
          <div className="grid-4">
            <div className="stat-card">
              <div className="stat-label">Backend API</div>
              <div className="stat-val" style={{ fontSize: 20 }}>{backendConnected ? 'ONLINE' : 'OFFLINE'}</div>
              <div className="stat-sub">{API}</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Offline ASR (Vosk)</div>
              <div className="stat-val" style={{ fontSize: 20 }}>{offlineStatus?.offline_asr?.offline_asr_ready ? 'READY' : 'MISSING'}</div>
              <div className="stat-sub">{offlineStatus?.offline_asr?.model_name || 'N/A'}</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Offline TTS Engine</div>
              <div className="stat-val" style={{ fontSize: 20 }}>{offlineStatus?.offline_tts?.offline_tts_ready ? 'READY' : 'MISSING'}</div>
              <div className="stat-sub">{offlineStatus?.offline_tts?.engine || 'unavailable'}</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Curated Gloss Map</div>
              <div className="stat-val" style={{ fontSize: 20 }}>{offlineStatus?.gloss_mappings_count || 0}</div>
              <div className="stat-sub">SQLite + 100 H.264 sentence phrases</div>
            </div>
          </div>

          <div className="panel">
            <div className="panel-head">
              <div className="panel-head-left">
                <span className="step-badge">01</span>
                <h2>Trained Model Registry (Measured Test Metrics)</h2>
              </div>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr><th>Model Key</th><th>Task</th><th>Vocab</th><th>Input</th><th>Validation</th><th>Held-Out Test</th></tr>
                </thead>
                <tbody>
                  {Object.values(registryData).map((m: any) => (
                    <tr key={m.model_key}>
                      <td><strong>{m.model_key}</strong></td>
                      <td>{m.task_type}</td>
                      <td>{m.vocab_size}</td>
                      <td className="mono">{m.input_feature_size}d</td>
                      <td className="mono" style={{ fontSize: 11 }}>{JSON.stringify(m.val_metrics)}</td>
                      <td className="mono" style={{ fontSize: 11 }}>{JSON.stringify(m.test_metrics)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="panel">
            <div className="panel-head">
              <div className="panel-head-left">
                <span className="step-badge">02</span>
                <h2>Dataset Availability &amp; Licensing Manifest</h2>
              </div>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr><th>Dataset</th><th>Licence</th><th>Status</th><th>Images</th><th>Videos</th><th>Labels</th></tr>
                </thead>
                <tbody>
                  {datasetsManifest.map((d: any) => (
                    <tr key={d.dataset_key}>
                      <td><strong>{d.dataset_name}</strong></td>
                      <td>{d.licence}</td>
                      <td><span className="chip-tag">{d.download_status}</span></td>
                      <td>{d.number_of_images}</td>
                      <td>{d.number_of_videos}</td>
                      <td>{d.number_of_labels}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}

      <footer>
        <span>SIGNIFY · Personalized Offline Bidirectional ISL Translator (SignBridge AI Core)</span>
        <span>Python 3.11 ARM64 · PyTorch · MediaPipe · SQLite · Vosk Offline ASR · H.264 Local Library</span>
      </footer>
    </main>
  );
}
