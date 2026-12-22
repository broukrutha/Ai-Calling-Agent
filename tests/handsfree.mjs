// Run with node --test tests/handsfree.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { TurnDetector, wavClip } from '../static/js/turns.js';

function feed(detector, count, amplitude, playing = false, interruptible = true, output = 0) {
  const frame = Float32Array.from({ length: 960 }, (_, i) => amplitude * Math.sin(2 * Math.PI * i / 120));
  return Array.from({ length: count }, () => detector.push(frame, playing, interruptible, output)).filter(Boolean);
}

test('idle buffer stays bounded, quiet voice survives and the WAV length is accurate', async () => {
  const d = new TurnDetector();
  assert.equal(feed(d, 2000, 0.001).length, 0);
  assert.equal(d.frames.length, 21);
  assert.equal(feed(d, 12, 0.014)[0].start, true);
  const [{ frames }] = feed(d, 20, 0);
  const clip = wavClip(frames, 48000);
  assert.equal(clip.durationMs, 1000);
  assert.ok(frames.slice(-15).every(frame => frame.every(x => x === 0)));
  const wav = new DataView(await clip.blob.arrayBuffer());
  assert.equal(wav.getUint32(24, true), 16000);
  assert.equal(wav.byteLength, 44 + 32 * clip.durationMs);
});

test('a mid-sentence pause stays in one turn and a new turn can follow immediately', () => {
  const d = new TurnDetector();
  for (let i = 0; i < 9; i++) feed(d, 10, i % 2 ? 0.018 : 0.05);
  assert.deepEqual(feed(d, 30, 0), []);
  assert.deepEqual(feed(d, 20, 0.05), []);
  assert.ok(feed(d, 34, 0)[0].frames);
  assert.ok(feed(d, 6, 0.05)[0].start);
});

test('a click, residual echo and disabled interruption never interrupt playback', () => {
  const d = new TurnDetector();
  assert.deepEqual(feed(d, 2, 0.4), []);
  feed(d, 20, 0);
  assert.deepEqual(feed(d, 40, 0.04, true, true, 0.2), []);
  assert.deepEqual(feed(d, 40, 0.3, true, false), []);
  assert.deepEqual(feed(d, 9, 0.1, true), [{ start: true }]);
});

test('steady background hum does not cause repeated uploads', () => {
  const d = new TurnDetector();
  assert.equal(feed(d, 2000, 0.025).filter(e => e.frames).length, 0);
  assert.equal(d.hearing, false);
});

test('a 60 ms word at startup gets padding and bounded gain', async () => {
  for (const rate of [16000, 22050, 44100, 48000]) {
    const d = new TurnDetector();
    const frame = Float32Array.from({ length: rate / 50 }, (_, i) => 0.012 * Math.sin(2*Math.PI*230*i/rate));
    for (let i=0; i<3; i++) d.push(frame, false, true);
    const silence = new Float32Array(frame.length);
    let event;
    for (let i=0; i<20; i++) event = d.push(silence, false, true);
    const clip = wavClip(event.frames, rate);
    assert.equal(clip.durationMs, 1000);
    const samples = new Int16Array(await clip.blob.arrayBuffer(),44);
    assert.ok(Math.max(...samples) > 1500);
  }
});
