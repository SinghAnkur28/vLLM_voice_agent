// Playback: a ring buffer of PCM16 chunks (inputRate, default 16 kHz) upsampled to the
// AudioContext rate by linear interpolation.
//
// Messages in:  {type:'push', pcm: ArrayBuffer(Int16)}   append audio
//               {type:'flush'}                           drop everything queued, now (barge-in)
//               {type:'config', prebufferMs, maxLatencyMs, inputRate}
//
// maxLatencyMs (0 = off) caps the queued audio for live loopback (echo): when more than
// that is queued, the oldest audio is skipped down to the prebuffer level, so delay from
// network bursts doesn't accumulate. Leave it off for TTS, which arrives faster than
// real time and must play in full.
// Messages out: {type:'started', time}   first sample of a burst reached the speakers' queue
//               {type:'drained', time}   buffer ran empty while playing
//               {type:'flushed', time, droppedMs}
//               {type:'stats', bufferedMs, drains, trimmedMs}

class PlaybackProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const o = (options && options.processorOptions) || {};
    this.inputRate = o.inputRate || 16000;
    this.step = this.inputRate / sampleRate; // input samples per output sample
    this.prebuffer = Math.round(((o.prebufferMs ?? 40) / 1000) * sampleRate);
    this.maxLatency = Math.round(((o.maxLatencyMs ?? 0) / 1000) * sampleRate);
    this.trimmed = 0;
    this.cap = Math.ceil(sampleRate * (o.maxSeconds || 60));
    this.buf = new Float32Array(this.cap);
    this.r = 0; this.w = 0; this.size = 0;
    this.t = 0; this.prev = 0;
    this.playing = false;
    this.drains = 0;
    this.lastStats = 0;
    this.port.onmessage = (e) => this.onMessage(e.data);
  }

  onMessage(m) {
    if (m.type === 'push') this.push(new Int16Array(m.pcm));
    else if (m.type === 'flush') this.flush();
    else if (m.type === 'config') {
      if (m.inputRate !== undefined && m.inputRate !== this.inputRate) {
        this.inputRate = m.inputRate;
        this.step = this.inputRate / sampleRate;
        this.t = 0; this.prev = 0;
      }
      if (m.prebufferMs !== undefined) this.prebuffer = Math.round((m.prebufferMs / 1000) * sampleRate);
      if (m.maxLatencyMs !== undefined) this.maxLatency = Math.round((m.maxLatencyMs / 1000) * sampleRate);
    }
  }

  flush() {
    const droppedMs = (this.size / sampleRate) * 1000;
    this.r = this.w = this.size = 0;
    this.t = 0; this.prev = 0;
    this.playing = false;
    this.port.postMessage({ type: 'flushed', time: currentTime, droppedMs });
  }

  write(v) {
    if (this.size === this.cap) { this.r = (this.r + 1) % this.cap; this.size--; } // overflow: drop oldest
    this.buf[this.w] = v;
    this.w = (this.w + 1) % this.cap;
    this.size++;
  }

  push(pcm) {
    const N = pcm.length;
    if (N === 0) return;
    let t = this.t;
    while (t < N - 1) {
      const i = Math.floor(t);
      const f = t - i;
      const a = i < 0 ? this.prev : pcm[i] / 32768;
      const b = pcm[i + 1] / 32768;
      this.write(a + (b - a) * f);
      t += this.step;
    }
    this.t = t - N;
    this.prev = pcm[N - 1] / 32768;
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    if (this.playing && this.maxLatency > 0 && this.size > this.maxLatency) {
      const skip = this.size - Math.max(this.prebuffer, out.length);
      this.r = (this.r + skip) % this.cap;
      this.size -= skip;
      this.trimmed += skip;
    }
    if (!this.playing && this.size > 0 && this.size >= this.prebuffer) {
      this.playing = true;
      this.port.postMessage({ type: 'started', time: currentTime });
    }
    for (let i = 0; i < out.length; i++) {
      if (this.playing && this.size > 0) {
        out[i] = this.buf[this.r];
        this.r = (this.r + 1) % this.cap;
        this.size--;
      } else {
        out[i] = 0;
      }
    }
    if (this.playing && this.size === 0) {
      this.playing = false;
      this.drains++;
      this.port.postMessage({ type: 'drained', time: currentTime });
    }
    if (currentTime - this.lastStats >= 0.25) {
      this.lastStats = currentTime;
      this.port.postMessage({ type: 'stats', bufferedMs: (this.size / sampleRate) * 1000, drains: this.drains,
        trimmedMs: (this.trimmed / sampleRate) * 1000 });
    }
    return true;
  }
}

registerProcessor('playback', PlaybackProcessor);
