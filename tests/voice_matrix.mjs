// node tests/voice_matrix.mjs /tmp/words [optional detector module path]
import { readFileSync, readdirSync } from 'node:fs';
import assert from 'node:assert/strict';
const { TurnDetector, wavClip } = await import(process.argv[3] || '../static/js/turns.js');
const folder = process.argv[2];
let total = 0, accepted = 0, falseStarts = 0, negatives = 0;
const misses = {};
function run(samples, rate, peak, noise, delay, seed) {
  const detector = new TurnDetector();
  const width = Math.round(rate / 50);
  const clips = [];
  for (let i = -delay; i < samples.length + rate; i += width) {
    const frame = new Float32Array(width);
    for (let j = 0; j < width; j++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      frame[j] = (samples[i+j] || 0) * peak + noise * (seed / 2147483648 - 1);
    }
    const event = detector.push(frame, false, true);
    if (event?.frames) clips.push(wavClip(event.frames, rate));
  }
  return clips;
}
for (const file of readdirSync(folder).filter(x => x.endsWith('.wav')).sort()) {
  const wav = readFileSync(folder+'/'+file);
  const rate = wav.readUInt32LE(24);
  const samples = new Float32Array((wav.length - 44) / 2);
  let max = 0;
  for (let i = 0; i < samples.length; i++) {
    samples[i] = wav.readInt16LE(44 + 2*i);
    max = Math.max(max, Math.abs(samples[i]));
  }
  assert.ok(max);
  for (let i = 0; i < samples.length; i++) samples[i] /= max;
  for (const peak of [0.035,0.065,0.14,0.42]) for (const noise of [0,0.001,0.003]) {
    for (const delay of [0, Math.round(rate * 0.817)]) {
      const clips = run(samples, rate, peak, noise, delay, ++total);
      if (clips.length === 1 && clips[0].durationMs >= 300 && clips[0].durationMs <= 1800) accepted++;
      else {
        const key = file.split('-')[1];
        misses[key] = (misses[key] || 0) + 1;
      }
    }
  }
}
for (const rate of [16000,44100,48000]) for (let i = 0; i < 60; i++) {
  const click = new Float32Array(Math.round(rate*0.05));
  if (i%3) click.fill(0.2, 0, 1+i);
  const clips = run(click,rate,1,(i%12)/1000,Math.round(rate*0.2),i+10);
  negatives++;
  if (clips.length) falseStarts++;
}
console.log({total,accepted,misses,negatives,falseStarts});
assert.equal(total,1440);
assert.equal(falseStarts,0);
assert.ok(accepted / total >= 0.98);
