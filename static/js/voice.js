import { TurnDetector, wavClip } from './turns.js';
/**
 * Voice I/O for the playground.
 *
 * Speaker      – gapless playback: every sentence is decoded and scheduled on
 *                one Web Audio timeline, so there is no click or pause between
 *                sentences, and playback can be stopped instantly (barge-in).
 * Microphone   – one open stream, a level meter, and MediaRecorder recordings.
 * HandsFree    – speech detection on top of the microphone: an utterance is
 *                sent after a short silence, and listening resumes on its own.
 *                Speaking while the agent talks interrupts it.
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
    this.chunks = [];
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
    await this.ctx.resume();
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
    this.recorder = new MediaRecorder(this.stream, mimeType ? { mimeType } : undefined);
    const chunks = this.recorder.chunks = [];
    this.recorder.addEventListener('dataavailable', (event) => { if (event.data.size) chunks.push(event.data); });
    this.recorder.start(250);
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
        resolve(recorder.chunks.length ? { blob: new Blob(recorder.chunks, { type: mimeType }), mimeType, durationMs } : null);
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

export class HandsFree {
  constructor(mic, speaker, callbacks) {
    this.mic = mic;
    this.speaker = speaker;
    Object.assign(this, callbacks);
    this.active = false;
    this.detector = new TurnDetector();
  }

  async start() {
    this.active = true;
    const ctx = this.mic.ctx;
    const consume = (frame) => {
      if (!this.active) return;
      const event = this.detector.push(frame, this.speaker.speaking, this.bargeIn(), this.speaker.level());
      if (!event) return;
      if (event.start) {
        this.onBargeIn();
        this.onState('hearing');
      } else if (event.frames) this.onUtterance(wavClip(event.frames, ctx.sampleRate));
      else this.onState('listening');
    };
    try {
      await ctx.audioWorklet.addModule(new URL('./capture.js', import.meta.url));
      if (!this.active) return;
      this.node = new AudioWorkletNode(ctx, 'voice-capture');
      this.node.port.onmessage = ({ data }) => consume(data);
    } catch {
      if (!this.active) return;
      // Compatibility path for browsers without AudioWorklet support.
      this.node = ctx.createScriptProcessor(1024, 1, 1);
      let frame = new Float32Array(Math.round(ctx.sampleRate / 50));
      let pos = 0;
      this.node.onaudioprocess = ({ inputBuffer }) => {
        for (const sample of inputBuffer.getChannelData(0)) {
          frame[pos++] = sample;
          if (pos === frame.length) {
            consume(frame);
            frame = new Float32Array(frame.length);
            pos = 0;
          }
        }
      };
    }
    const high = ctx.createBiquadFilter();
    high.type = 'highpass';
    high.frequency.value = 105;
    const low = ctx.createBiquadFilter();
    low.type = 'lowpass';
    low.frequency.value = 7000;
    this.mic.analyser.connect(high).connect(low).connect(this.node).connect(ctx.destination);
    this.onState('listening');
  }

  stop() {
    this.active = false;
    this.node?.disconnect();
    this.node?.port?.close();
    this.detector.reset();
    this.onState('idle');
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
