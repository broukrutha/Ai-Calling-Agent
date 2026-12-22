// Audio rendering thread. Send 20 ms mono frames to the local detector.
// The output stays silent, so the microphone never feeds the speakers.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.frame = new Float32Array(Math.round(sampleRate / 50));
    this.offset = 0;
  }
  process(inputs) {
    const channel = inputs[0]?.[0];
    if (channel) {
      for (const sample of channel) {
        this.frame[this.offset++] = sample;
        if (this.offset === this.frame.length) {
          this.port.postMessage(this.frame);
          this.offset = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor('voice-capture', Capture);
