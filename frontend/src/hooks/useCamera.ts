import { useCallback, useEffect, useRef, useState } from 'react';
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import type { CameraStatus, Point } from '../types';

const LOCAL_WASM_PATH = '/wasm';
const CDN_WASM_PATH = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm';
const LOCAL_MODEL_PATH = '/models/hand_landmarker.task';
const CDN_MODEL_PATH =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

/** Convert landmarks from up to 2 hands into a 126-float feature vector. */
function landmarksToVector(hands: Point[][]): number[] {
  const out: number[] = [];
  for (let h = 0; h < 2; h++) {
    const pts = hands[h];
    if (!pts) {
      out.push(...Array(63).fill(0));
      continue;
    }
    const wrist = pts[0];
    for (const p of pts) out.push(p.x - wrist.x, p.y - wrist.y, p.z - wrist.z);
  }
  return out;
}

export interface UseCameraReturn {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  status: CameraStatus;
  statusMessage: string;
  handsDetected: boolean;
  startCamera: () => Promise<void>;
  stopCamera: () => void;
  startCapture: (durationMs: number) => Promise<number[][]>;
  getLatestFrames: (count: number) => number[][];
}

export function useCamera(): UseCameraReturn {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const frameBufferRef = useRef<number[][]>([]);
  const rollingBufferRef = useRef<number[][]>([]);
  const capturingRef = useRef(false);
  const handsRef = useRef(false);

  const [status, setStatus] = useState<CameraStatus>('idle');
  const [statusMessage, setStatusMessage] = useState('Start the camera to begin.');
  const [handsDetected, setHandsDetected] = useState(false);

  const stopCamera = useCallback(() => {
    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    landmarkerRef.current?.close();
    landmarkerRef.current = null;
    frameBufferRef.current = [];
    rollingBufferRef.current = [];
    setStatus('idle');
    setStatusMessage('Camera stopped.');
    setHandsDetected(false);
  }, []);

  // Cleanup on unmount
  useEffect(() => () => stopCamera(), [stopCamera]);

  const renderLoop = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const landmarker = landmarkerRef.current;
    if (!video || !canvas || !landmarker) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const draw = () => {
      if (!video.videoWidth || !video.videoHeight) {
        rafRef.current = requestAnimationFrame(draw);
        return;
      }
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      const result = landmarker.detectForVideo(video, performance.now());
      const detected = result.landmarks.length > 0;
      if (detected !== handsRef.current) {
        handsRef.current = detected;
        setHandsDetected(detected);
      }

      // Draw landmarks
      for (const hand of result.landmarks) {
        ctx.strokeStyle = '#6df0c2';
        ctx.fillStyle = '#ffcf70';
        ctx.lineWidth = 3;
        for (const [a, b] of HAND_CONNECTIONS) {
          ctx.beginPath();
          ctx.moveTo(hand[a].x * canvas.width, hand[a].y * canvas.height);
          ctx.lineTo(hand[b].x * canvas.width, hand[b].y * canvas.height);
          ctx.stroke();
        }
        for (const p of hand) {
          ctx.beginPath();
          ctx.arc(p.x * canvas.width, p.y * canvas.height, 4, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Record frame vector
      const vec = landmarksToVector(result.landmarks as Point[][]);
      if (capturingRef.current) {
        frameBufferRef.current.push(vec);
      }
      // Always maintain rolling buffer for continuous mode
      rollingBufferRef.current.push(vec);
      if (rollingBufferRef.current.length > 300) {
        rollingBufferRef.current = rollingBufferRef.current.slice(-200);
      }

      rafRef.current = requestAnimationFrame(draw);
    };
    rafRef.current = requestAnimationFrame(draw);
  }, []);

  const startCamera = useCallback(async () => {
    try {
      setStatus('starting');
      setStatusMessage('Requesting camera permission…');
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      streamRef.current = stream;
      const video = videoRef.current!;
      video.srcObject = stream;
      video.playsInline = true;
      video.muted = true;

      await new Promise<void>((resolve, reject) => {
        const onLoaded = () => {
          video.removeEventListener('loadedmetadata', onLoaded);
          video.play().then(() => resolve()).catch(reject);
        };
        if (video.readyState >= 1) {
          video.play().then(() => resolve()).catch(reject);
        } else {
          video.addEventListener('loadedmetadata', onLoaded);
        }
      });

      setStatusMessage('Loading hand detection model…');
      let vision;
      try {
        vision = await FilesetResolver.forVisionTasks(LOCAL_WASM_PATH);
      } catch {
        vision = await FilesetResolver.forVisionTasks(CDN_WASM_PATH);
      }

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

      setStatus('ready');
      setStatusMessage('Camera ready. Sign in frame, then capture a sequence.');
      renderLoop();
    } catch (e: unknown) {
      setStatus('error');
      let msg = 'Could not start camera';
      const anyErr = e as { name?: string; message?: string };
      if (anyErr?.name === 'NotAllowedError' || anyErr?.name === 'PermissionDeniedError') {
        msg = 'Camera permission denied. Please allow access in browser.';
      } else if (anyErr?.message) {
        msg = anyErr.message;
      } else {
        msg = String(e);
      }
      setStatusMessage(`Error: ${msg}`);
    }
  }, [renderLoop]);

  /** Capture frames for `durationMs` and return down-sampled frames. */
  const startCapture = useCallback(
    async (durationMs: number): Promise<number[][]> => {
      frameBufferRef.current = [];
      capturingRef.current = true;
      setStatus('capturing');
      setStatusMessage(`Capturing ${(durationMs / 1000).toFixed(0)}s of landmarks…`);

      await new Promise((r) => setTimeout(r, durationMs));

      capturingRef.current = false;
      setStatus('ready');

      // Down-sample: take every 3rd frame
      return frameBufferRef.current.filter((_, i) => i % 3 === 0);
    },
    []
  );

  /** Get the latest `count` frames from rolling buffer (for continuous mode). */
  const getLatestFrames = useCallback((count: number): number[][] => {
    const buf = rollingBufferRef.current;
    const sampled = buf.filter((_, i) => i % 3 === 0);
    return sampled.slice(-count);
  }, []);

  return {
    videoRef,
    canvasRef,
    status,
    statusMessage,
    handsDetected,
    startCamera,
    stopCamera,
    startCapture,
    getLatestFrames,
  };
}
