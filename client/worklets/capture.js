// Mic capture: AudioContext rate -> 16 kHz mono PCM16, in fixed chunks (512 samples = 32 ms,
// the chunk size Silero VAD wants). Also reports the input level for the meter.
//
// Resampling: an 8th-order Butterworth low-pass (anti-aliasing, cutoff 0.45 * target rate,
// four cascaded biquads) followed by linear interpolation at the step sampleRate / targetRate.

class Biquad {
  constructor(fc, fs, q = Math.SQRT1_2) {
    const w0 = (2 * Math.PI * fc) / fs;
    const cos = Math.cos(w0);
    const alpha = Math.sin(w0) / (2 * q);
    const a0 = 1 + alpha;
    this.b0 = (1 - cos) / 2 / a0;
    this.b1 = (1 - cos) / a0;
    this.b2 = (1 - cos) / 2 / a0;
    this.a1 = (-2 * cos) / a0;
    this.a2 = (1 - alpha) / a0;
    this.x1 = this.x2 = this.y1 = this.y2 = 0;
  }
  run(x) {
    const y = this.b0 * x + this.b1 * this.x1 + this.b2 * this.x2 - this.a1 * this.y1 - this.a2 * this.y2;
    this.x2 = this.x1; this.x1 = x;
    this.y2 = this.y1; this.y1 = y;
    return y;
  }
}

class CaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const o = (options && options.processorOptions) || {};
    this.targetRate = o.targetRate || 16000;
    this.chunkSamples = o.chunkSamples || 512;
    this.step = sampleRate / this.targetRate; // input samples per output sample
    // 8th-order Butterworth low-pass = 4 biquads with these Q values
    const BUTTERWORTH8_Q = [0.5098, 0.6013, 0.9000, 2.5629];
    this.filters = this.step > 1
      ? BUTTERWORTH8_Q.map((q) => new Biquad(0.45 * this.targetRate, sampleRate, q))
      : [];
    this.t = 0;          // next output position, in input samples relative to the current block
    this.prev = 0;       // last filtered sample of the previous block (position -1)
    this.filtered = new Float32Array(128);
    this.out = new Int16Array(this.chunkSamples);
    this.n = 0;
    this.sumSq = 0;
    this.peak = 0;
    this.levelCount = 0;
  }

  process(inputs) {
    const input = inputs[0];
    const ch = input && input[0];
    if (!ch || ch.length === 0) return true;
    const N = ch.length;
    if (this.filtered.length < N) this.filtered = new Float32Array(N);
    const x = this.filtered;

    for (let i = 0; i < N; i++) {
      const s = ch[i];
      this.sumSq += s * s;
      const a = s < 0 ? -s : s;
      if (a > this.peak) this.peak = a;
      let v = s;
      for (let k = 0; k < this.filters.length; k++) v = this.filters[k].run(v);
      x[i] = v;
    }
    this.levelCount += N;

    let t = this.t;
    while (t < N - 1) {
      const i = Math.floor(t);
      const f = t - i;
      const a = i < 0 ? this.prev : x[i];
      const b = x[i + 1];
      let v = a + (b - a) * f;
      v = v > 1 ? 1 : v < -1 ? -1 : v;
      this.out[this.n++] = v < 0 ? v * 0x8000 : v * 0x7fff;
      if (this.n === this.chunkSamples) {
        this.port.postMessage({ type: 'chunk', pcm: this.out.buffer, frame: currentFrame }, [this.out.buffer]);
        this.out = new Int16Array(this.chunkSamples);
        this.n = 0;
      }
      t += this.step;
    }
    this.t = t - N;
    this.prev = x[N - 1];

    // level report roughly every 50 ms
    if (this.levelCount >= sampleRate / 20) {
      const rms = Math.sqrt(this.sumSq / this.levelCount);
      this.port.postMessage({ type: 'level', rms, peak: this.peak });
      this.sumSq = 0; this.peak = 0; this.levelCount = 0;
    }
    return true;
  }
}

registerProcessor('capture', CaptureProcessor);
