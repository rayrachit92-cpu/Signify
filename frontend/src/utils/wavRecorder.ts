/**
 * Pure Web Audio API 16kHz Mono PCM WAV recorder for offline Vosk ASR upload.
 *
 * Fixes:
 * - Explicitly resumes suspended AudioContext on user gesture.
 * - Routes processor through a zero-gain node so speakers never produce mic feedback.
 * - Tracks duration and RMS energy so empty/silent recordings are diagnosed clearly.
 */
export interface RecordedAudioResult {
  blob: Blob;
  durationSec: number;
  rmsLevel: number;
  sampleRate: number;
}

export class WavRecorder {
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private processor: ScriptProcessorNode | null = null;
  private silentGain: GainNode | null = null;
  private chunks: Float32Array[] = [];
  private sampleRate = 16000;
  private startTime = 0;

  async start(): Promise<void> {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Microphone recording is not supported in this browser.');
    }
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
      video: false,
    });
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    this.ctx = new AudioCtx();
    if (this.ctx.state === 'suspended') {
      await this.ctx.resume();
    }
    this.sampleRate = this.ctx.sampleRate;
    this.chunks = [];
    this.startTime = performance.now();

    this.source = this.ctx.createMediaStreamSource(this.stream);
    this.processor = this.ctx.createScriptProcessor(4096, 1, 1);
    this.silentGain = this.ctx.createGain();
    this.silentGain.gain.value = 0;

    this.processor.onaudioprocess = (ev) => {
      const input = ev.inputBuffer.getChannelData(0);
      this.chunks.push(new Float32Array(input));
    };

    this.source.connect(this.processor);
    this.processor.connect(this.silentGain);
    this.silentGain.connect(this.ctx.destination);
  }

  async stop(): Promise<RecordedAudioResult> {
    const elapsedSec = Math.max(0, (performance.now() - this.startTime) / 1000);
    if (this.processor) {
      this.processor.disconnect();
      this.processor.onaudioprocess = null;
      this.processor = null;
    }
    if (this.silentGain) {
      this.silentGain.disconnect();
      this.silentGain = null;
    }
    if (this.source) {
      this.source.disconnect();
      this.source = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    const origRate = this.sampleRate;
    if (this.ctx) {
      await this.ctx.close().catch(() => {});
      this.ctx = null;
    }

    const totalLen = this.chunks.reduce((acc, c) => acc + c.length, 0);
    const merged = new Float32Array(totalLen);
    let offset = 0;
    let sumSq = 0;
    for (const c of this.chunks) {
      merged.set(c, offset);
      for (let i = 0; i < c.length; i++) sumSq += c[i] * c[i];
      offset += c.length;
    }
    const rmsLevel = totalLen > 0 ? Math.sqrt(sumSq / totalLen) : 0;
    const resampled = downsampleFloat32(merged, origRate, 16000);
    const blob = encodeWav16k(resampled, 16000);
    return {
      blob,
      durationSec: Number((totalLen / Math.max(origRate, 1) || elapsedSec).toFixed(2)),
      rmsLevel: Number(rmsLevel.toFixed(5)),
      sampleRate: 16000,
    };
  }
}

function downsampleFloat32(buffer: Float32Array, inRate: number, outRate: number): Float32Array {
  if (inRate === outRate || buffer.length === 0) return buffer;
  const ratio = inRate / outRate;
  const newLen = Math.max(1, Math.round(buffer.length / ratio));
  const out = new Float32Array(newLen);
  for (let i = 0; i < newLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(buffer.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    let count = 0;
    for (let j = start; j < end; j++) {
      sum += buffer[j];
      count++;
    }
    out[i] = count > 0 ? sum / count : buffer[Math.min(buffer.length - 1, start)];
  }
  return out;
}

function encodeWav16k(samples: Float32Array, sampleRate: number): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  const writeStr = (off: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, samples.length * 2, true);

  let idx = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(idx, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    idx += 2;
  }
  return new Blob([buffer], { type: 'audio/wav' });
}
