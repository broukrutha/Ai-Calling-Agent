// All timing follows recorded audio, independent of main-thread timer jitter.
export class TurnDetector {
  constructor() {
    this.floor = 0.0012;
    this.tail = 0;
    this.background = [];
    this.reset();
  }

  reset() {
    this.frames = [];
    this.hearing = false;
    this.attack = this.quiet = this.voiced = 0;
  }

  push(frame, playing, interruptible, playbackLevel = 0) {
    let energy = 0;
    let crossings = 0;
    for (let i = 0; i < frame.length; i++) {
      energy += frame[i] ** 2;
      if (i && (frame[i] < 0) !== (frame[i - 1] < 0)) crossings++;
    }
    const level = Math.sqrt(energy / frame.length);
    // Allow time for acoustic reflections after playback stops.
    this.tail = playing ? 7 : Math.max(0, this.tail - 1);
    const echo = this.tail > 0;
    if (!this.hearing && echo && !interruptible) {
      this.reset();
      return;
    }
    // Track the quietest part of the last second. A fan starting mid-turn
    // must not keep the microphone transmitting until the 30 second limit.
    if (!echo) {
      this.background.push(level);
      if (this.background.length > 50) this.background.shift();
      if (this.background.length === 50) {
        const base = Math.min(...this.background);
        if (base > this.floor && Math.max(...this.background) < base * 1.9) {
          this.floor = base;
          if (this.hearing && this.voiced <= 50) {
            this.reset();
            return { frames: null };
          }
        }
      }
    }
    this.frames.push(frame);
    if (!this.hearing) {
      if (this.frames.length > 21) this.frames.shift();
      const gate = echo ? Math.max(0.024, this.floor * 4, playbackLevel * 0.24)
                        : Math.max(0.0025, this.floor * 1.95);
      // Reject low rumble, broadband hiss and isolated clicks.
      const candidate = level > gate && crossings >= 3 && crossings < Math.min(185, frame.length * 0.42);
      this.attack = candidate ? this.attack + 1 : Math.max(0, this.attack - 1);
      if (!candidate && !echo && !this.attack) {
        this.floor += (Math.min(level, 0.04) - this.floor) * (level < this.floor ? 0.1 : 0.025);
      }
      if (this.attack < (echo ? 6 : 3)) return;
      this.hearing = true;
      this.voiced = this.attack;
      return { start: true };
    }
    if (level > Math.max(0.0022, this.floor * 1.55)) {
      this.voiced++;
      this.quiet = 0;
    } else this.quiet++;
    // Short acknowledgments finish quickly. Leave room to pause in longer sentences.
    const hangover = this.voiced < 26 ? 20 : this.voiced < 85 ? 26 : 34;
    if (this.quiet < hangover && this.frames.length < 1500) return;
    const frames = this.voiced >= 3 ? this.frames.slice(0, this.frames.length - Math.max(0, this.quiet - 7)) : null;
    // A short word can arrive immediately after activation. Give the recognizer
    // enough context without dropping the turn at the 300 ms transport guard.
    if (frames && frames.length < 50) {
      const silence = new Float32Array(frame.length);
      // Pad in memory, never wait another second for real microphone input.
      while (frames.length < 35) frames.unshift(silence);
      while (frames.length < 50) frames.push(silence);
    }
    this.reset();
    return { frames };
  }
}

// Input is low-pass filtered before conversion to 16 kHz mono PCM.
export function wavClip(frames, rate) {
  const size = frames[0].length;
  const count = Math.round(frames.length * size * 16000 / rate);
  let peak = 0;
  for (const frame of frames) for (const x of frame) peak = Math.max(peak, Math.abs(x));
  const gain = Math.min(5, Math.max(1, 0.45 / (peak || 1)));
  const bytes = new ArrayBuffer(44 + count * 2);
  const view = new DataView(bytes);
  const text = (at, value) => [...value].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  const u32 = (at, n) => view.setUint32(at, n, true);
  const u16 = (at, n) => view.setUint16(at, n, true);
  text(0, 'RIFF'); u32(4, bytes.byteLength - 8); text(8, 'WAVEfmt ');
  u32(16, 16); u16(20, 1); u16(22, 1); u32(24, 16000);
  u32(28, 32000); u16(32, 2); u16(34, 16); text(36, 'data'); u32(40, count * 2);
  for (let i = 0; i < count; i++) {
    const j = Math.floor(i * rate / 16000);
    const sample = frames[Math.floor(j / size)][j % size];
    view.setInt16(44 + 2 * i, Math.max(-1, Math.min(1, sample * gain)) * 32767, true);
  }
  return { blob: new Blob([bytes], { type: 'audio/wav' }), mimeType: 'audio/wav', durationMs: count / 16 };
}
