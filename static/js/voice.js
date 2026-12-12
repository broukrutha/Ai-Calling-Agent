/**
 * Voice I/O for the playground.
 *
 * Speaker      – gapless playback: every sentence is decoded and scheduled on
 *                one Web Audio timeline, so there is no click or pause between
 *                sentences, and playback can be stopped instantly (barge-in).
 * Microphone   – one open stream, a level meter, and MediaRecorder recordings
 *                (push to talk).
 * LiveCapture  – Live mode: the microphone as a stream of 16 kHz PCM frames.
 *                The server listens to the stream and decides when the caller
 *                has finished speaking (voice_agent/turn_detection.py), so the
 *                browser never has to guess from loudness.
 */

function base64ToArrayBuffer(base64) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes.buffer;
}

function rms(analyser, buffer) {
  analyser.getFloatTimeDomainData(buffer);
  let sum = 0;
  for (let i = 0; i < buffer.length; i += 1) sum += buffer[i] * buffer[i];
  return Math.sqrt(sum / buffer.length);
}

export class Speaker {
  constructor() {
    this.ctx = null;
    this.analyser = null;
    this.samples = null;
    this.nextStart = 0;
    this.sources = new Set();
    this.chain = Promise.resolve();
    this.generation = 0;
    this.speaking = false;
    this.onchange = () => {};
  }

  /** Must first be called from a user gesture (browsers block audio otherwise). */
  unlock() {
    if (!this.ctx) {
      const Context = window.AudioContext || window.webkitAudioContext;
      this.ctx = new Context();
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 1024;
      this.samples = new Float32Array(this.analyser.fftSize);
      this.analyser.connect(this.ctx.destination);
    }
    if (this.ctx.state === 'suspended') this.ctx.resume().catch(() => {});
  }

  _setSpeaking(value) {
    if (this.speaking !== value) {
      this.speaking = value;
      this.onchange(value);
    }
  }

  /** Queue one WAV clip (base64). Clips play strictly in the order queued. */
  enqueue(base64) {
    this.unlock();
    const generation = this.generation;
    this.chain = this.chain.then(async () => {
      let buffer;
      try {
        buffer = await this.ctx.decodeAudioData(base64ToArrayBuffer(base64));
      } catch (_) {
        return;   // an undecodable clip is skipped, the rest still plays
      }
      if (generation !== this.generation) return;
      const source = this.ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(this.analyser);
      const start = Math.max(this.ctx.currentTime + 0.03, this.nextStart);
      source.start(start);
      this.nextStart = start + buffer.duration;
      this.sources.add(source);
      this._setSpeaking(true);
      source.onended = () => {
        this.sources.delete(source);
        if (!this.sources.size && generation === this.generation) this._setSpeaking(false);
      };
    });
  }

  /** Stop at once and drop anything queued. */
  stop() {
    this.generation += 1;
    for (const source of this.sources) {
      try { source.stop(); } catch (_) { /* already stopped */ }
    }
    this.sources.clear();
    this.nextStart = 0;
    this.chain = Promise.resolve();
    this._setSpeaking(false);
  }

  level() {
    return this.analyser && this.speaking ? rms(this.analyser, this.samples) : 0;
  }
}

const MIME_TYPES = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4'];

export class Microphone {
  constructor() {
    this.stream = null;
    this.ctx = null;
    this.analyser = null;
    this.samples = null;
    this.recorder = null;
    this.startedAt = 0;
  }

  static supported() {
    return Boolean(navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.MediaRecorder);
  }

  get open() { return Boolean(this.stream); }
  get recording() { return Boolean(this.recorder && this.recorder.state === 'recording'); }

  async start() {
    if (this.stream) return;
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    const Context = window.AudioContext || window.webkitAudioContext;
    this.ctx = new Context();
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 1024;
    this.samples = new Float32Array(this.analyser.fftSize);
    this.ctx.createMediaStreamSource(this.stream).connect(this.analyser);
  }

  level() {
    return this.analyser ? rms(this.analyser, this.samples) : 0;
  }

  record() {
    const mimeType = MIME_TYPES.find((type) => MediaRecorder.isTypeSupported(type)) || '';
    const recorder = new MediaRecorder(this.stream, mimeType ? { mimeType } : undefined);
    // Each recording keeps its own chunks: a new recording started while the
    // last one is still finalising must not mix into it.
    const chunks = [];
    recorder.chunks = chunks;
    recorder.addEventListener('dataavailable', (event) => { if (event.data.size) chunks.push(event.data); });
    recorder.start(250);
    this.recorder = recorder;
    this.startedAt = performance.now();
  }

  /** Stop recording. Resolves to {blob, mimeType, durationMs}, or null if nothing was captured. */
  finish() {
    const recorder = this.recorder;
    this.recorder = null;
    if (!recorder || recorder.state === 'inactive') return Promise.resolve(null);
    const durationMs = performance.now() - this.startedAt;
    return new Promise((resolve) => {
      recorder.addEventListener('stop', () => {
        const mimeType = (recorder.mimeType || 'audio/webm').split(';')[0];
        const { chunks } = recorder;
        resolve(chunks.length ? { blob: new Blob(chunks, { type: mimeType }), mimeType, durationMs } : null);
      }, { once: true });
      recorder.stop();
    });
  }

  discard() {
    const recorder = this.recorder;
    this.recorder = null;
    if (recorder && recorder.state !== 'inactive') recorder.stop();
  }

  stop() {
    this.discard();
    if (this.stream) this.stream.getTracks().forEach((track) => track.stop());
    if (this.ctx) this.ctx.close().catch(() => {});
    this.stream = null;
    this.ctx = null;
    this.analyser = null;
  }
}

/**
 * Live mode capture. ``start(onFrame)`` opens the microphone and calls
 * ``onFrame`` with an ArrayBuffer of 512 16-bit samples at 16 kHz (32 ms)
 * for as long as it runs. Echo cancellation stays on so the agent's own voice,
 * played through the speakers, is removed before it reaches the server.
 */
export class LiveCapture {
  constructor() {
    this.stream = null;
    this.ctx = null;
    this.node = null;
    this.analyser = null;
    this.samples = null;
    this.muted = false;
  }

  static supported() {
    return Boolean(navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.AudioWorkletNode);
  }

  get active() { return Boolean(this.stream); }

  async start(onFrame) {
    if (this.stream) return;
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    try {
      const Context = window.AudioContext || window.webkitAudioContext;
      const ctx = new Context({ latencyHint: 'interactive' });
      await ctx.audioWorklet.addModule('/static/js/live-capture.worklet.js');
      const source = ctx.createMediaStreamSource(stream);
      const node = new AudioWorkletNode(ctx, 'live-capture', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
      node.port.onmessage = (event) => { if (!this.muted) onFrame(event.data); };
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      source.connect(analyser);
      source.connect(node);
      node.connect(ctx.destination);    // outputs silence; keeps the node running in every browser
      if (ctx.state === 'suspended') await ctx.resume();
      Object.assign(this, { stream, ctx, node, analyser, samples: new Float32Array(analyser.fftSize) });
    } catch (error) {
      stream.getTracks().forEach((track) => track.stop());
      throw error;
    }
  }

  /** Muting stops the track itself, so the browser's mic indicator shows it too. */
  setMuted(muted) {
    this.muted = muted;
    if (this.stream) this.stream.getAudioTracks().forEach((track) => { track.enabled = !muted; });
  }

  level() {
    return this.analyser && !this.muted ? rms(this.analyser, this.samples) : 0;
  }

  stop() {
    if (this.node) this.node.port.onmessage = null;
    if (this.stream) this.stream.getTracks().forEach((track) => track.stop());
    if (this.ctx) this.ctx.close().catch(() => {});
    Object.assign(this, { stream: null, ctx: null, node: null, analyser: null, samples: null, muted: false });
  }
}

export function blobToBase64(blob) {
  // FileReader handles recordings of any length (spreading bytes into
  // String.fromCharCode overflows the call stack around 100 KB).
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error);
    reader.onload = () => resolve(String(reader.result).split(',', 2)[1] || '');
    reader.readAsDataURL(blob);
  });
}
