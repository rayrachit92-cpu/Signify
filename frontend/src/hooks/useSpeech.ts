import { useCallback, useEffect, useState } from 'react';

export interface UseSpeechReturn {
  voices: SpeechSynthesisVoice[];
  selectedVoice: SpeechSynthesisVoice | null;
  rate: number;
  pitch: number;
  speaking: boolean;
  supported: boolean;
  setSelectedVoice: (v: SpeechSynthesisVoice | null) => void;
  setRate: (r: number) => void;
  setPitch: (p: number) => void;
  speak: (text: string) => void;
  stop: () => void;
}

export function useSpeech(): UseSpeechReturn {
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [selectedVoice, setSelectedVoice] = useState<SpeechSynthesisVoice | null>(null);
  const [rate, setRate] = useState(1);
  const [pitch, setPitch] = useState(1);
  const [speaking, setSpeaking] = useState(false);
  const supported = 'speechSynthesis' in window;

  useEffect(() => {
    if (!supported) return;
    const loadVoices = () => {
      const v = window.speechSynthesis.getVoices();
      setVoices(v);
      if (!selectedVoice && v.length > 0) {
        // Prefer en-IN, then en-US, then first English voice
        const preferred =
          v.find((x) => x.lang === 'en-IN') ||
          v.find((x) => x.lang === 'en-US') ||
          v.find((x) => x.lang.startsWith('en')) ||
          v[0];
        setSelectedVoice(preferred);
      }
    };
    loadVoices();
    window.speechSynthesis.addEventListener('voiceschanged', loadVoices);
    return () => window.speechSynthesis.removeEventListener('voiceschanged', loadVoices);
  }, [supported, selectedVoice]);

  const speak = useCallback(
    (text: string) => {
      if (!supported || !text) return;
      window.speechSynthesis.cancel();
      const utt = new SpeechSynthesisUtterance(text.replace(/-/g, ' '));
      if (selectedVoice) utt.voice = selectedVoice;
      utt.lang = selectedVoice?.lang || 'en-IN';
      utt.rate = rate;
      utt.pitch = pitch;
      utt.onstart = () => setSpeaking(true);
      utt.onend = () => setSpeaking(false);
      utt.onerror = () => setSpeaking(false);
      window.speechSynthesis.speak(utt);
    },
    [supported, selectedVoice, rate, pitch]
  );

  const stop = useCallback(() => {
    if (!supported) return;
    window.speechSynthesis.cancel();
    setSpeaking(false);
  }, [supported]);

  return {
    voices,
    selectedVoice,
    rate,
    pitch,
    speaking,
    supported,
    setSelectedVoice,
    setRate,
    setPitch,
    speak,
    stop,
  };
}
