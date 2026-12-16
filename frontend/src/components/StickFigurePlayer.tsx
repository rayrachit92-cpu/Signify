import React, { useEffect, useMemo, useRef, useState } from 'react';
import { IconPause, IconPlay, IconReplay, IconCheck } from './Icons';

export interface Point2D {
  x: number;
  y: number;
}

export interface StickKeyframe {
  t: number;
  head: Point2D;
  neck: Point2D;
  hip: Point2D;
  left_shoulder: Point2D;
  right_shoulder: Point2D;
  left_elbow: Point2D;
  right_elbow: Point2D;
  left_wrist: Point2D;
  right_wrist: Point2D;
  left_hand?: Point2D[] | null;
  right_hand?: Point2D[] | null;
}

export interface GestureAnimation {
  gesture_id: string;
  isl_gloss: string;
  english_meaning: string;
  aliases?: string[];
  source: string;
  verification_status: string;
  facial_expression: 'neutral' | 'happy' | 'question' | 'concerned' | string;
  two_handed: boolean;
  duration_ms: number;
  keyframes: StickKeyframe[];
}

interface Props {
  gestures: GestureAnimation[];
  activeIndex?: number;
  onIndexChange?: (idx: number) => void;
}

function lerp(a: number, b: number, u: number): number {
  return a + (b - a) * u;
}

function lerpPt(a: Point2D, b: Point2D, u: number): Point2D {
  return { x: lerp(a.x, b.x, u), y: lerp(a.y, b.y, u) };
}

function easeInOut(u: number): number {
  return u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
}

function interpolateHand(
  hA: Point2D[] | null | undefined,
  hB: Point2D[] | null | undefined,
  wrist: Point2D,
  u: number
): Point2D[] | null {
  if (!hA && !hB) return null;
  if (hA && hB && hA.length === hB.length) {
    return hA.map((pt, idx) => lerpPt(pt, hB[idx], u));
  }
  if (hB && !hA) {
    return hB.map((pt) => lerpPt(wrist, pt, u));
  }
  if (hA && !hB) {
    return hA.map((pt) => lerpPt(pt, wrist, u));
  }
  return null;
}

function interpolateKeyframe(keyframes: StickKeyframe[], normTime: number): StickKeyframe | null {
  if (!keyframes || keyframes.length === 0) return null;
  if (keyframes.length === 1 || normTime <= keyframes[0].t) return keyframes[0];
  const last = keyframes[keyframes.length - 1];
  if (normTime >= last.t) return last;

  let idx = 0;
  while (idx < keyframes.length - 2 && normTime > keyframes[idx + 1].t) {
    idx++;
  }
  const kfA = keyframes[idx];
  const kfB = keyframes[idx + 1];
  const span = Math.max(1e-5, kfB.t - kfA.t);
  const u = easeInOut(Math.max(0, Math.min(1, (normTime - kfA.t) / span)));

  const left_wrist = lerpPt(kfA.left_wrist, kfB.left_wrist, u);
  const right_wrist = lerpPt(kfA.right_wrist, kfB.right_wrist, u);

  return {
    t: normTime,
    head: lerpPt(kfA.head, kfB.head, u),
    neck: lerpPt(kfA.neck, kfB.neck, u),
    hip: lerpPt(kfA.hip, kfB.hip, u),
    left_shoulder: lerpPt(kfA.left_shoulder, kfB.left_shoulder, u),
    right_shoulder: lerpPt(kfA.right_shoulder, kfB.right_shoulder, u),
    left_elbow: lerpPt(kfA.left_elbow, kfB.left_elbow, u),
    right_elbow: lerpPt(kfA.right_elbow, kfB.right_elbow, u),
    left_wrist,
    right_wrist,
    left_hand: interpolateHand(kfA.left_hand, kfB.left_hand, left_wrist, u),
    right_hand: interpolateHand(kfA.right_hand, kfB.right_hand, right_wrist, u),
  };
}

function renderHandSVG(wrist: Point2D, hand: Point2D[] | null | undefined, accent: string, sideKey: string) {
  if (!hand || hand.length < 5) {
    return (
      <circle
        key={`${sideKey}-rest`}
        cx={wrist.x}
        cy={wrist.y}
        r={0.032}
        fill={accent}
        stroke="#08121f"
        strokeWidth={0.01}
      />
    );
  }
  // `hand` stores [4,8,12,16,20 (tips), 5,9,13,17 (MCPs)] relative to wrist
  const tips = hand.slice(0, 5);
  const mcps = hand.length >= 9 ? hand.slice(5, 9) : tips;

  return (
    <g key={sideKey}>
      {/* Palm triangle / fan lines */}
      {mcps.map((m, i) => (
        <line
          key={`${sideKey}-palm-${i}`}
          x1={wrist.x}
          y1={wrist.y}
          x2={m.x}
          y2={m.y}
          stroke={accent}
          strokeWidth={0.014}
          strokeLinecap="round"
          opacity={0.85}
        />
      ))}
      {/* Finger rays from wrist/MCP to tips */}
      {tips.map((tip, i) => {
        const base = i === 0 ? wrist : (mcps[Math.min(i - 1, mcps.length - 1)] || wrist);
        return (
          <g key={`${sideKey}-f-${i}`}>
            <line
              x1={base.x}
              y1={base.y}
              x2={tip.x}
              y2={tip.y}
              stroke={accent}
              strokeWidth={0.014}
              strokeLinecap="round"
            />
            <circle cx={tip.x} cy={tip.y} r={0.013} fill="#fcd34d" />
          </g>
        );
      })}
      <circle cx={wrist.x} cy={wrist.y} r={0.024} fill={accent} stroke="#08121f" strokeWidth={0.008} />
    </g>
  );
}

export const StickFigurePlayer: React.FC<Props> = ({ gestures, activeIndex, onIndexChange }) => {
  const [internalIdx, setInternalIdx] = useState(0);
  const currentIdx = activeIndex !== undefined ? Math.min(activeIndex, Math.max(0, gestures.length - 1)) : internalIdx;

  const [isPlaying, setIsPlaying] = useState(true);
  const [speed, setSpeed] = useState<number>(1.0);
  const [progress, setProgress] = useState(0);

  const animRef = useRef<number | null>(null);
  const lastFrameRef = useRef<number>(0);

  const currentGesture = gestures[currentIdx] || null;

  const setIdx = (nextIdx: number) => {
    setProgress(0);
    lastFrameRef.current = 0;
    if (onIndexChange) onIndexChange(nextIdx);
    else setInternalIdx(nextIdx);
  };

  useEffect(() => {
    setProgress(0);
    lastFrameRef.current = 0;
    setIsPlaying(true);
  }, [gestures]);

  useEffect(() => {
    if (!currentGesture || !isPlaying) {
      if (animRef.current !== null) cancelAnimationFrame(animRef.current);
      lastFrameRef.current = 0;
      return;
    }

    const duration = Math.max(900, currentGesture.duration_ms || 1600);
    const tick = (ts: number) => {
      if (!lastFrameRef.current) lastFrameRef.current = ts;
      const dt = (ts - lastFrameRef.current) * speed;
      lastFrameRef.current = ts;

      setProgress((prev) => {
        const next = prev + dt / duration;
        if (next >= 1.0) {
          if (gestures.length > 1) {
            const nextIdx = (currentIdx + 1) % gestures.length;
            setTimeout(() => setIdx(nextIdx), 0);
            return 0;
          }
          return 0; // Loop smoothly when single gesture
        }
        return next;
      });
      animRef.current = requestAnimationFrame(tick);
    };

    animRef.current = requestAnimationFrame(tick);
    return () => {
      if (animRef.current !== null) cancelAnimationFrame(animRef.current);
    };
  }, [currentGesture, isPlaying, speed, currentIdx, gestures.length]);

  const pose = useMemo(() => {
    if (!currentGesture) return null;
    return interpolateKeyframe(currentGesture.keyframes, progress);
  }, [currentGesture, progress]);

  if (!currentGesture || !pose) {
    return null;
  }

  const expr = currentGesture.facial_expression || 'neutral';
  const isVerified = currentGesture.verification_status === 'verified';

  return (
    <div className="stick-player-wrap">
      <div className="stick-stage-card">
        <div className="stick-stage-header">
          <div>
            <span className="stick-badge">
              {isVerified ? <><IconCheck size={12} /> VERIFIED CORPUS STICK-FIGURE</> : 'ILLUSTRATIVE GESTURE'}
            </span>
            <h3 className="stick-gloss-title">
              {currentGesture.isl_gloss}
              {gestures.length > 1 && (
                <span className="stick-seq-counter"> ({currentIdx + 1} / {gestures.length})</span>
              )}
            </h3>
          </div>
          <span className="chip-tag">
            {currentGesture.two_handed ? 'Two-Handed' : 'One-Handed'} · {(speed).toFixed(2).replace(/\.00$/, '')}x
          </span>
        </div>

        <svg
          className="stick-svg"
          viewBox="-1.05 -0.82 2.10 1.48"
          role="img"
          aria-label={`Animated stick figure demonstrating ISL sign ${currentGesture.isl_gloss}`}
        >
          <defs>
            <radialGradient id="stageGlow" cx="50%" cy="45%" r="55%">
              <stop offset="0%" stopColor="rgba(66, 232, 180, 0.14)" />
              <stop offset="100%" stopColor="rgba(9, 17, 30, 0)" />
            </radialGradient>
            <filter id="mintGlow" x="-30%" y="-30%" width="160%" height="160%">
              <feGaussianBlur stdDeviation="0.015" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {/* Subtle signing space stage rings */}
          <rect x="-1.05" y="-0.82" width="2.10" height="1.48" fill="#07111f" rx="0.08" />
          <circle cx="0" cy="-0.08" r="0.72" fill="url(#stageGlow)" />
          <ellipse cx="0" cy="0.46" rx="0.62" ry="0.06" fill="rgba(66, 232, 180, 0.08)" />

          {/* Spine, Shoulders & Torso */}
          <line
            x1={pose.head.x}
            y1={pose.head.y + 0.13}
            x2={pose.neck.x}
            y2={pose.neck.y}
            stroke="#94a3b8"
            strokeWidth={0.036}
            strokeLinecap="round"
          />
          <line
            x1={pose.neck.x}
            y1={pose.neck.y}
            x2={pose.hip.x}
            y2={pose.hip.y}
            stroke="#cbd5e1"
            strokeWidth={0.048}
            strokeLinecap="round"
          />
          <line
            x1={pose.left_shoulder.x}
            y1={pose.left_shoulder.y}
            x2={pose.right_shoulder.x}
            y2={pose.right_shoulder.y}
            stroke="#cbd5e1"
            strokeWidth={0.044}
            strokeLinecap="round"
          />

          {/* Head + Facial Expression */}
          <circle
            cx={pose.head.x}
            cy={pose.head.y}
            r={0.145}
            fill="#0d1b2e"
            stroke="#42e8b4"
            strokeWidth={0.028}
            filter="url(#mintGlow)"
          />
          {/* Eyes & Brows */}
          {expr === 'question' ? (
            <>
              <path d="M -0.075 -0.555 Q -0.05 -0.575 -0.025 -0.555" stroke="#42e8b4" strokeWidth={0.012} fill="none" />
              <path d="M 0.025 -0.565 Q 0.05 -0.59 0.075 -0.565" stroke="#42e8b4" strokeWidth={0.012} fill="none" />
            </>
          ) : expr === 'concerned' ? (
            <>
              <line x1={-0.075} y1={-0.555} x2={-0.025} y2={-0.54} stroke="#fcd34d" strokeWidth={0.011} strokeLinecap="round" />
              <line x1={0.075} y1={-0.555} x2={0.025} y2={-0.54} stroke="#fcd34d" strokeWidth={0.011} strokeLinecap="round" />
            </>
          ) : null}
          <circle cx={pose.head.x - 0.048} cy={pose.head.y - 0.02} r={0.014} fill="#e2e8f0" />
          <circle cx={pose.head.x + 0.048} cy={pose.head.y - 0.02} r={0.014} fill="#e2e8f0" />
          {expr === 'happy' ? (
            <path d="M -0.055 -0.445 Q 0 -0.395 0.055 -0.445" stroke="#42e8b4" strokeWidth={0.015} fill="none" strokeLinecap="round" />
          ) : expr === 'question' ? (
            <circle cx={0} cy={-0.435} r={0.022} stroke="#fcd34d" strokeWidth={0.012} fill="none" />
          ) : expr === 'concerned' ? (
            <path d="M -0.045 -0.425 Q 0 -0.455 0.045 -0.425" stroke="#fcd34d" strokeWidth={0.014} fill="none" strokeLinecap="round" />
          ) : (
            <line x1={-0.04} y1={-0.435} x2={0.04} y2={-0.435} stroke="#94a3b8" strokeWidth={0.013} strokeLinecap="round" />
          )}

          {/* Left Arm (Viewer Left - Mint Accent) */}
          <polyline
            points={`${pose.left_shoulder.x},${pose.left_shoulder.y} ${pose.left_elbow.x},${pose.left_elbow.y} ${pose.left_wrist.x},${pose.left_wrist.y}`}
            fill="none"
            stroke="#42e8b4"
            strokeWidth={0.034}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <circle cx={pose.left_shoulder.x} cy={pose.left_shoulder.y} r={0.026} fill="#e2e8f0" />
          <circle cx={pose.left_elbow.x} cy={pose.left_elbow.y} r={0.023} fill="#38bdf8" />

          {/* Right Arm (Viewer Right - Turquoise/Cyan Accent) */}
          <polyline
            points={`${pose.right_shoulder.x},${pose.right_shoulder.y} ${pose.right_elbow.x},${pose.right_elbow.y} ${pose.right_wrist.x},${pose.right_wrist.y}`}
            fill="none"
            stroke="#2dd4bf"
            strokeWidth={0.034}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <circle cx={pose.right_shoulder.x} cy={pose.right_shoulder.y} r={0.026} fill="#e2e8f0" />
          <circle cx={pose.right_elbow.x} cy={pose.right_elbow.y} r={0.023} fill="#38bdf8" />

          {/* Detailed Finger Tips & Palm Silhouettes */}
          {renderHandSVG(pose.left_wrist, pose.left_hand, '#42e8b4', 'L')}
          {renderHandSVG(pose.right_wrist, pose.right_hand, '#38bdf8', 'R')}
        </svg>

        {/* Timeline Scrubber Bar */}
        <div className="stick-progress-track">
          <div className="stick-progress-fill" style={{ width: `${Math.min(100, progress * 100).toFixed(1)}%` }} />
        </div>

        {/* Playback & Speed Controls */}
        <div className="stick-controls-row">
          <div className="actions" style={{ gap: 8 }}>
            <button className="primary" onClick={() => setIsPlaying((p) => !p)}>
              {isPlaying ? <><IconPause /> Pause</> : <><IconPlay /> Play</>}
            </button>
            <button
              className="secondary"
              onClick={() => {
                setIdx(0);
                setIsPlaying(true);
              }}
            >
              <IconReplay /> Replay
            </button>
          </div>

          <div className="speed-group" role="group" aria-label="Animation Speed">
            <span className="mono" style={{ fontSize: 10, color: '#94a3b8' }}>SPEED:</span>
            {[0.5, 0.75, 1.0, 1.25, 1.5].map((sp) => (
              <button
                key={sp}
                className={`mode-pill ${speed === sp ? 'active' : ''}`}
                style={{ padding: '4px 8px', fontSize: 11 }}
                onClick={() => setSpeed(sp)}
              >
                {sp}x
              </button>
            ))}
          </div>
        </div>

        <div className="mono" style={{ fontSize: 10, color: '#64748b', marginTop: 8 }}>
          Meaning: {currentGesture.english_meaning} · Source: {currentGesture.source} · Status: {currentGesture.verification_status}
        </div>
      </div>
    </div>
  );
};
