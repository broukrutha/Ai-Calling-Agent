/**
 * Microphone → 16 kHz 16-bit PCM, in 32 ms frames, for Live mode.
 *
 * Runs on the audio thread. The input arrives at the device rate (usually
 * 48 kHz); it is low-pass filtered below 8 kHz (so nothing above the new
 * Nyquist folds back as noise) and resampled by linear interpolation.
 * Each frame is 512 samples: exactly one window of the server's Silero VAD.
 */

const TARGET_RATE = 16000;
const FRAME = 512;

class LiveCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / TARGET_RATE;
    this.t = 0;            // position of the next output sample, in input samples from this block's start
    this.prev = 0;         // last filtered sample of the previous block
    this.frame = new Int16Array(FRAME);
    this.fill = 0;
    this.setupFilter(Math.min(7000, sampleRate * 0.45));
  }

  // Second-order Butterworth low-pass (RBJ cookbook biquad), applied twice.
  setupFilter(cutoff) {
    const w = (2 * Math.PI * cutoff) / sampleRate;
    const alpha = Math.sin(w) / Math.SQRT2;
    const cos = Math.cos(w);
    const a0 = 1 + alpha;
    this.b0 = (1 - cos) / 2 / a0;
    this.b1 = (1 - cos) / a0;
    this.b2 = this.b0;
    this.a1 = (-2 * cos) / a0;
    this.a2 = (1 - alpha) / a0;
    this.z = [0, 0, 0, 0, 0, 0, 0, 0];   // x1, x2, y1, y2 for each of the two passes
    this.filtered = new Float32Array(256);
  }

  lowpass(input) {
    if (this.filtered.length < input.length) this.filtered = new Float32Array(input.length);
    const out = this.filtered;
    const z = this.z;
    for (let i = 0; i < input.length; i += 1) {
      let x = input[i];
      for (let pass = 0; pass < 2; pass += 1) {
        const o = pass * 4;
        const y = this.b0 * x + this.b1 * z[o] + this.b2 * z[o + 1] - this.a1 * z[o + 2] - this.a2 * z[o + 3];
        z[o + 1] = z[o]; z[o] = x;
        z[o + 3] = z[o + 2]; z[o + 2] = y;
        x = y;
      }
      out[i] = x;
    }
    return out;
  }

  push(sample) {
    const clamped = sample < -1 ? -1 : sample > 1 ? 1 : sample;
    this.frame[this.fill] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
    this.fill += 1;
    if (this.fill === FRAME) {
      this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
      this.frame = new Int16Array(FRAME);
      this.fill = 0;
    }
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel || !channel.length) return true;
    const n = channel.length;
    if (this.ratio === 1) {
      for (let i = 0; i < n; i += 1) this.push(channel[i]);
      return true;
    }
    const y = this.lowpass(channel);
    while (this.t <= n - 1) {
      const i = Math.floor(this.t);
      const frac = this.t - i;
      const a = i < 0 ? this.prev : y[i];
      const b = i + 1 < n ? y[i + 1] : a;
      this.push(a + (b - a) * frac);
      this.t += this.ratio;
    }
    this.t -= n;
    this.prev = y[n - 1];
    return true;
  }
}

registerProcessor('live-capture', LiveCapture);
