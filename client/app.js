// Phase 1 client: mic + webcam capture, WebSocket transport with session resume,
// server VAD display, record mode, optional echo playback, live stats.
//
// Binary frames: [type u8][seq u32 LE][client_ts f64 LE, performance.now() ms][payload]
// (must match server/transport/protocol.py)
//
// Robustness:
// - every audio chunk goes into a resend ring (last ~10 s) before it is sent
// - if the socket closes, or nothing arrives from the server for STALL_MS, the client
//   reconnects with the same session id (backoff 0 / 250 / 500 ms ... 4 s)
// - the server's hello says the last audio seq it has; the client resends everything after
//   it, so short outages lose no audio (the server counts gaps if they happen anyway)
// - video is never buffered: frames are skipped while disconnected or backed up

const T_AUDIO_IN = 1, T_VIDEO_IN = 2, T_AUDIO_OUT = 3;
const HEADER = 13;
const TARGET_RATE = 16000;
const CHUNK_SAMPLES = 512;        // 32 ms at 16 kHz
const VIDEO_MAX_SIDE = 640;
const VIDEO_JPEG_QUALITY = 0.7;
const VIDEO_BACKPRESSURE_BYTES = 256 * 1024; // skip video frames while the socket is this backed up
const RESEND_MAX = 320;           // chunks kept for resend: 10.2 s
const STALL_MS = 3000;            // server sends stats every 1 s; 3 s of nothing = dead path
const BACKOFF_MS = [0, 250, 500, 1000, 2000, 4000];

const $ = (id) => document.getElementById(id);
const ui = {
  conn: $('conn'), start: $('start'), stop: $('stop'), echo: $('echo'), fps: $('fps'), prebuffer: $('prebuffer'),
  hangover: $('hangover'), record: $('record'), clipId: $('clip-id'), recStatus: $('rec-status'), drop: $('drop'),
  preview: $('preview'), fill: $('meter-fill'), peak: $('meter-peak'), db: $('meter-db'), log: $('log'),
  vadFill: $('vad-fill'), vadThr: $('vad-thr'), vadState: $('vad-state'),
  tokenRow: $('token-row'), token: $('token'), saveToken: $('save-token'),
};

// ------------------------------------------------------------------ token
const params = new URLSearchParams(location.search);
if (params.get('token')) {
  localStorage.setItem('va_token', params.get('token'));
  history.replaceState(null, '', location.pathname); // keep the token out of the address bar
}
let token = localStorage.getItem('va_token') || '';
ui.tokenRow.hidden = !!token;
ui.saveToken.onclick = () => {
  token = ui.token.value.trim();
  localStorage.setItem('va_token', token);
  ui.tokenRow.hidden = !!token;
};

// ------------------------------------------------------------------ state
let ctx, stream, captureNode, playbackNode, sinkGain, ws;
let pingTimer, videoTimer, uiTimer, dogTimer, reconnectTimer, clientStatsTimer;
let running = false, sessionId = null, attempt = 0, dropAt = 0, lastRx = 0;
let helloDone = false; // media frames wait until the hello (and any resend) has been handled
let audioSeq = 0, videoSeq = 0;
const ring = []; // [{seq, buf}] most recent audio chunks, for resend after reconnect
const st = {
  rtt: [], loop: [], audioSent: 0, audioBack: 0, videoSent: 0, videoSkipped: 0,
  bytesSent: 0, bytesMark: 0, markTime: 0, rate: 0, server: null, play: null,
  reconnects: 0, lastReconnectMs: NaN, resent: 0,
  segs: 0, lastSeg: null, vadLag: NaN, speaking: false, speechEndAt: 0,
  rec: null, recStart: 0,
  keyframes: [], selected: new Set(), lastSel: null,
  // replies
  turn: null,            // {id, pushedMs, rate, endTs, started, el}
  cancelled: new Set(),  // turn ids whose audio must be dropped (barge-in)
  outRate: 16000,
  lastTtfab: NaN, lastStages: null, barges: 0, lastStopMs: NaN,
};
const chunkTs = new Map(); // audio seq -> client_ts of its chunk (for the browser-side TTFAB)
const MAX_KEYFRAMES_SHOWN = 8;

function log(msg) {
  const line = `${new Date().toLocaleTimeString()}  ${msg}\n`;
  ui.log.textContent = (line + ui.log.textContent).slice(0, 6000);
}
function setConn(text, cls) { ui.conn.textContent = text; ui.conn.className = `pill ${cls}`; }
function pushWin(arr, v, n = 50) { arr.push(v); if (arr.length > n) arr.shift(); }
function median(arr) {
  if (!arr.length) return NaN;
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}
const f1 = (x) => (Number.isFinite(x) ? x.toFixed(1) : '–');
const f0 = (x) => (Number.isFinite(x) ? x.toFixed(0) : '–');
const isOpen = () => ws && ws.readyState === WebSocket.OPEN;
const canStream = () => isOpen() && helloDone;

function frame(type, seq, ts, payload) {
  const buf = new ArrayBuffer(HEADER + payload.byteLength);
  const dv = new DataView(buf);
  dv.setUint8(0, type);
  dv.setUint32(1, seq >>> 0, true);
  dv.setFloat64(5, ts, true);
  new Uint8Array(buf, HEADER).set(new Uint8Array(payload));
  return buf;
}

function sendRaw(buf) {
  if (!canStream()) return false;
  ws.send(buf);
  st.bytesSent += buf.byteLength;
  return true;
}
function sendJson(obj) { if (isOpen()) ws.send(JSON.stringify(obj)); }

// ------------------------------------------------------------------ start / stop
ui.start.onclick = async () => {
  if (!token) { ui.tokenRow.hidden = false; log('Enter the access token first.'); return; }
  ui.start.disabled = true;
  try {
    await startMedia();
    running = true;
    connect();
    ui.stop.disabled = false; ui.record.disabled = false; ui.drop.disabled = false;
  } catch (e) {
    log(`Could not start: ${e.name}: ${e.message}`);
    setConn('error', 'err');
    await stopAll();
  }
};
ui.stop.onclick = () => stopAll();

async function startMedia() {
  stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15 } },
  });
  ui.preview.srcObject = stream;

  ctx = new AudioContext({ latencyHint: 'interactive' });
  await ctx.audioWorklet.addModule('/static/worklets/capture.js');
  await ctx.audioWorklet.addModule('/static/worklets/playback.js');

  const src = ctx.createMediaStreamSource(new MediaStream(stream.getAudioTracks()));
  captureNode = new AudioWorkletNode(ctx, 'capture', {
    numberOfOutputs: 1, outputChannelCount: [1],
    processorOptions: { targetRate: TARGET_RATE, chunkSamples: CHUNK_SAMPLES },
  });
  // keep the capture node in the rendered graph without making it audible
  sinkGain = ctx.createGain();
  sinkGain.gain.value = 0;
  src.connect(captureNode).connect(sinkGain).connect(ctx.destination);
  captureNode.port.onmessage = onCaptureMessage;

  playbackNode = new AudioWorkletNode(ctx, 'playback', {
    numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [1],
    processorOptions: { inputRate: TARGET_RATE, prebufferMs: Number(ui.prebuffer.value), maxLatencyMs: echoCapMs() },
  });
  playbackNode.connect(ctx.destination);
  playbackNode.port.onmessage = (e) => onPlayback(e.data);
  await ctx.resume();
  log(`Media started: AudioContext ${ctx.sampleRate} Hz, base latency ${f1(ctx.baseLatency * 1000)} ms`);
  uiTimer = setInterval(renderStats, 250);
}

// echo is a live loopback: keep its delay bounded (TTS playback later must not be capped)
function echoCapMs() { return Number(ui.prebuffer.value) + 60; }

function onCaptureMessage(e) {
  const m = e.data;
  if (m.type === 'chunk') {
    const buf = frame(T_AUDIO_IN, audioSeq, performance.now(), m.pcm);
    ring.push({ seq: audioSeq, buf });
    if (ring.length > RESEND_MAX) ring.shift();
    chunkTs.set(audioSeq, performance.now());
    if (chunkTs.size > 4000) chunkTs.delete(audioSeq - 4000);
    audioSeq++;
    st.audioSent++;
    sendRaw(buf); // while disconnected the chunk waits in the ring
  } else if (m.type === 'level') {
    const db = 20 * Math.log10(Math.max(m.rms, 1e-6));
    const pk = 20 * Math.log10(Math.max(m.peak, 1e-6));
    const pct = (d) => Math.min(100, Math.max(0, ((d + 60) / 60) * 100));
    ui.fill.style.width = `${pct(db)}%`;
    ui.peak.style.left = `${pct(pk)}%`;
    ui.fill.style.background = pk > -1 ? 'var(--bad)' : db > -20 ? 'var(--warn)' : 'var(--ok)';
    ui.db.textContent = db < -59 ? '–∞ dB' : `${db.toFixed(0)} dB`;
  }
}

// ------------------------------------------------------------------ connection
function connect() {
  clearTimeout(reconnectTimer);
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const q = new URLSearchParams({ token });
  if (sessionId) q.set('session', sessionId);
  const sock = new WebSocket(`${proto}://${location.host}/ws?${q}`);
  sock.binaryType = 'arraybuffer';
  ws = sock;
  helloDone = false;
  let opened = false;
  setConn(attempt ? `reconnecting (${attempt})` : 'connecting', 'wait');

  sock.onopen = () => {
    opened = true;
    lastRx = performance.now();
    sendJson({ type: 'hello', ua: navigator.userAgent, sample_rate: ctx.sampleRate });
    sendJson({ type: 'config', echo: ui.echo.checked, vad: { min_silence_ms: Number(ui.hangover.value) } });
  };
  sock.onmessage = (e) => {
    if (sock !== ws) return;
    lastRx = performance.now();
    if (typeof e.data === 'string') onText(e.data); else onBinary(e.data);
  };
  sock.onclose = (e) => {
    if (sock !== ws) return; // an old socket we already gave up on
    stopTimers();
    ws = null;
    helloDone = false;
    if (!running) return;
    if (!opened && !sessionId && attempt === 0) {
      setConn('rejected', 'err');
      log('Could not connect: wrong token, or the server is not running. Open the URL the server printed.');
      localStorage.removeItem('va_token'); token = ''; ui.tokenRow.hidden = false;
      stopAll();
      return;
    }
    log(`Connection lost (code ${e.code}${e.reason ? ', ' + e.reason : ''})`);
    scheduleReconnect();
  };
}

function scheduleReconnect() {
  if (!dropAt) dropAt = performance.now();
  const delay = BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)] * (0.8 + 0.4 * Math.random());
  attempt++;
  setConn(`reconnecting (${attempt})`, 'wait');
  reconnectTimer = setTimeout(connect, delay);
}

// give up on the current socket without waiting for TCP to notice, and reconnect
function forceReconnect(why) {
  if (!ws) return;
  log(`Dropping the connection: ${why}`);
  const old = ws;
  ws = null;
  helloDone = false;
  stopTimers();
  old.onclose = old.onmessage = null;
  try { old.close(4000, why.slice(0, 100)); } catch { /* already closing */ }
  scheduleReconnect();
}

function startTimers() {
  stopTimers();
  pingTimer = setInterval(() => sendJson({ type: 'ping', t: performance.now() }), 1000);
  dogTimer = setInterval(() => { if (performance.now() - lastRx > STALL_MS) forceReconnect(`nothing from the server for ${STALL_MS / 1000} s`); }, 500);
  clientStatsTimer = setInterval(sendClientStats, 10000);
  scheduleVideo();
}
function stopTimers() {
  clearInterval(pingTimer); clearInterval(dogTimer); clearInterval(clientStatsTimer); clearTimeout(videoTimer);
}

function onHello(m) {
  const wasDown = dropAt > 0;
  const resumed = m.resumed && m.session === sessionId;
  // Send what the server has not seen, oldest first, before any new chunk: after a resume,
  // everything past its last_audio_seq; for a new session, the whole ring (the audio
  // captured since Start, or since the old session expired).
  const last = resumed ? (m.last_audio_seq ?? -1) : -1;
  helloDone = true;
  let n = 0;
  for (const c of ring) if (c.seq > last) { sendRaw(c.buf); n++; }
  if (resumed) {
    st.resent += n;
    if (wasDown) {
      const ms = performance.now() - dropAt;
      st.reconnects++; st.lastReconnectMs = ms;
      log(`Reconnected to session ${m.session} in ${f0(ms)} ms, resent ${n} audio chunks (${f0(n * 32)} ms)`);
      sendJson({ type: 'client_event', name: 'reconnected', reconnect_ms: ms, attempts: attempt, resent: n });
    }
  } else if (sessionId) {
    log(`Old session ${sessionId} expired; started new session ${m.session}`);
  } else {
    log(`Server session ${m.session}`);
  }
  sessionId = m.session;
  attempt = 0; dropAt = 0;
  setConn('connected', 'on');
  ui.vadThr.style.left = `${(m.vad?.threshold ?? 0.5) * 100}%`;
  startTimers();
}

function onText(text) {
  const m = JSON.parse(text);
  switch (m.type) {
    case 'hello': onHello(m); break;
    case 'pong': pushWin(st.rtt, performance.now() - m.t); break;
    case 'stats': st.server = m; break;
    case 'vadp': setVad(m.p, m.s); break;
    case 'vad': onVad(m); break;
    case 'record': onRecord(m); break;
    case 'keyframe': onKeyframe(m); break;
    case 'selection': onSelection(m); break;
    case 'turn': onTurn(m); break;
    case 'turn_metrics': onTurnMetrics(m); break;
    case 'flush': onFlush(m); break;
    case 'barge_in': break;
    case 'config': break;
  }
}

function onBinary(buf) {
  if (buf.byteLength < HEADER) return;
  const dv = new DataView(buf);
  if (dv.getUint8(0) === T_AUDIO_OUT) {
    const seq = dv.getUint32(1, true);
    const turnId = seq >>> 20;
    const pcm = buf.slice(HEADER); // copy: Int16Array needs an even byte offset
    if (turnId === 0) { // echo of our own audio
      pushWin(st.loop, performance.now() - dv.getFloat64(5, true));
      st.audioBack++;
      setOutRate(TARGET_RATE);
    } else {
      if (st.cancelled.has(turnId)) return; // in flight when we were interrupted
      if (st.turn && st.turn.id === turnId) st.turn.pushedMs += (pcm.byteLength / 2 / st.outRate) * 1000;
    }
    playbackNode?.port.postMessage({ type: 'push', pcm }, [pcm]);
  }
}

// ------------------------------------------------------------------ VAD
function setVad(p, speaking) {
  ui.vadFill.style.width = `${Math.round(p * 100)}%`;
  if (speaking !== st.speaking) {
    st.speaking = speaking;
    ui.vadState.textContent = speaking ? 'speech' : 'silent';
    ui.vadState.className = `pill small ${speaking ? 'speech' : 'off'}`;
  }
}

function onVad(m) {
  st.vadLag = m.lag_ms;
  if (m.event === 'start') {
    setVad(1, true);
  } else {
    setVad(0, false);
    st.segs++;
    const afterMs = ((m.detect_sample - m.end_sample) / TARGET_RATE) * 1000;
    st.lastSeg = { durMs: m.duration_ms, afterMs };
    log(`Speech segment ${(m.duration_ms / 1000).toFixed(2)} s; end detected ${f0(afterMs)} ms after speech stopped`);
  }
}

ui.hangover.onchange = () => sendJson({ type: 'config', vad: { min_silence_ms: Number(ui.hangover.value) } });

// ------------------------------------------------------------------ replies
// Replies (24 kHz) play with no prebuffer and no latency cap: they arrive faster than real time
// and must play in full. Echo (16 kHz) is a live loopback: small prebuffer, capped delay.
function setOutRate(rate) {
  if (rate === st.outRate) return;
  st.outRate = rate;
  const echo = rate === TARGET_RATE;
  playbackNode?.port.postMessage({
    type: 'config', inputRate: rate,
    prebufferMs: echo ? Number(ui.prebuffer.value) : 0, maxLatencyMs: echo ? echoCapMs() : 0,
  });
}

function addLine(cls, text) {
  const box = $('convo');
  if (box.querySelector('.hint')) box.replaceChildren();
  const el = document.createElement('p');
  el.className = cls;
  el.textContent = text;
  box.append(el);
  box.scrollTop = box.scrollHeight;
  return el;
}

function onTurn(m) {
  if (m.event === 'transcript') {
    addLine('you', `You: ${m.text}`);
  } else if (m.event === 'audio_start') {
    setOutRate(m.sample_rate);
    // the chunk holding the server's end-of-speech sample was captured at about this time
    const seq = Math.floor(m.speech_end_sample / CHUNK_SAMPLES);
    const ts = chunkTs.get(seq);
    const endTs = ts === undefined ? NaN : ts - (CHUNK_SAMPLES - (m.speech_end_sample % CHUNK_SAMPLES)) / TARGET_RATE * 1000;
    st.turn = { id: m.turn, pushedMs: 0, endTs, started: false, el: addLine('agent', 'Agent: ') };
  } else if (m.event === 'text') {
    if (st.turn && st.turn.id === m.turn) st.turn.el.textContent += (st.turn.el.textContent.endsWith(': ') ? '' : ' ') + m.text;
  } else if (m.event === 'error') {
    addLine('meta', `Reply failed: ${m.error}`);
  }
}

function onTurnMetrics(m) {
  st.lastStages = m;
  if (m.images !== undefined) st.lastSel = { frame_ids: new Array(m.images), image_tokens: m.image_tokens };
}

function onPlayback(e) {
  if (e.type === 'stats') { st.play = e; return; }
  const t = st.turn;
  if (e.type === 'started' && t && !t.started && st.outRate !== TARGET_RATE) {
    t.started = true;
    const outLat = (ctx?.outputLatency || 0) * 1000;
    st.lastTtfab = performance.now() + outLat - t.endTs;
    sendJson({ type: 'playback', event: 'started', turn: t.id, ttfab_client_ms: st.lastTtfab });
  } else if (e.type === 'flushed' && t && t.flushReq) {
    const played = Math.max(0, t.pushedMs - e.droppedMs);
    st.lastStopMs = performance.now() - t.flushReq;
    sendJson({ type: 'playback', event: 'flushed', turn: t.id, played_ms: played, stop_ms: st.lastStopMs });
    t.el.classList.add('cut');
    t.flushReq = null;
  }
}

function onFlush(m) {
  st.cancelled.add(m.turn);
  st.barges++;
  if (st.turn && st.turn.id === m.turn) {
    st.turn.flushReq = performance.now();
    playbackNode?.port.postMessage({ type: 'flush' });
  }
}

// ------------------------------------------------------------------ keyframes
function onKeyframe(m) {
  st.keyframes.push(m);
  if (st.keyframes.length > MAX_KEYFRAMES_SHOWN) st.keyframes.shift();
  renderKeyframes();
}

function onSelection(m) {
  st.selected = new Set(m.frame_ids);
  st.lastSel = m;
  const ages = m.ages_s.map((a) => (a < 0.25 ? 'now' : `-${a.toFixed(0)} s`)).join(', ');
  log(`Turn ended: ${m.frame_ids.length} image(s) for the model (${ages}), ~${m.image_tokens} image tokens, of ${m.frames_seen} frames seen`);
  renderKeyframes();
}

function renderKeyframes() {
  const box = $('keyframes');
  const now = performance.now();
  box.replaceChildren(...st.keyframes.map((k) => {
    const fig = document.createElement('figure');
    if (st.selected.has(k.frame_id)) fig.className = 'sel';
    const img = document.createElement('img');
    img.src = `data:image/jpeg;base64,${k.thumb}`;
    img.alt = `keyframe ${k.frame_id}`;
    const cap = document.createElement('figcaption');
    cap.textContent = `${k.reason} · ${((now - k.client_ts) / 1000).toFixed(0)} s ago`;
    fig.append(img, cap);
    return fig;
  }));
}

// ------------------------------------------------------------------ recording
ui.record.onclick = () => {
  if (st.rec?.active) sendJson({ type: 'record', action: 'stop' });
  else sendJson({ type: 'record', action: 'start', clip_id: ui.clipId.value.trim() });
};

function onRecord(m) {
  st.rec = m;
  if (m.error) {
    log(`Recording: ${m.error}`);
    ui.recStatus.textContent = m.error;
  } else if (m.active) {
    st.recStart = performance.now();
    log(`Recording ${m.clip_id} -> ${m.path}`);
  } else {
    ui.recStatus.textContent = `saved ${m.path}: ${m.duration_s} s, ${m.frames} frames, ${m.turns} speech turns`;
    log(`Saved ${m.path} (${m.duration_s} s, ${m.frames} frames, ${m.turns} turns)`);
    ui.clipId.value = '';
  }
  ui.record.textContent = m.active ? '■ Stop recording' : '● Record';
  ui.record.classList.toggle('rec-on', !!m.active);
}

// ------------------------------------------------------------------ video
const canvas = document.createElement('canvas');
const c2d = canvas.getContext('2d');
let videoBusy = false;

function scheduleVideo() {
  clearTimeout(videoTimer);
  const fps = Number(ui.fps.value);
  if (!fps || !canStream()) return;
  videoTimer = setTimeout(() => { captureFrame(); scheduleVideo(); }, 1000 / fps);
}

function captureFrame() {
  const v = ui.preview;
  if (!canStream() || !v.videoWidth || videoBusy) return;
  if (ws.bufferedAmount > VIDEO_BACKPRESSURE_BYTES) { st.videoSkipped++; return; } // never delay audio
  const scale = Math.min(1, VIDEO_MAX_SIDE / Math.max(v.videoWidth, v.videoHeight));
  canvas.width = Math.round(v.videoWidth * scale);
  canvas.height = Math.round(v.videoHeight * scale);
  c2d.drawImage(v, 0, 0, canvas.width, canvas.height);
  const ts = performance.now();
  videoBusy = true;
  canvas.toBlob(async (blob) => {
    videoBusy = false;
    if (!blob) return;
    const buf = frame(T_VIDEO_IN, videoSeq, ts, await blob.arrayBuffer());
    if (sendRaw(buf)) { videoSeq++; st.videoSent++; }
  }, 'image/jpeg', VIDEO_JPEG_QUALITY);
}

// ------------------------------------------------------------------ controls
ui.echo.onchange = () => {
  sendJson({ type: 'config', echo: ui.echo.checked });
  if (!ui.echo.checked) playbackNode?.port.postMessage({ type: 'flush' });
};
ui.fps.onchange = () => scheduleVideo();
ui.prebuffer.onchange = () => {
  if (st.outRate === TARGET_RATE) playbackNode?.port.postMessage({ type: 'config', prebufferMs: Number(ui.prebuffer.value), maxLatencyMs: echoCapMs() });
};
ui.drop.onclick = () => forceReconnect('simulated drop (button)');
// closing the tab ends the session at once (the server would otherwise keep it for resume)
window.addEventListener('pagehide', () => { if (running) sendJson({ type: 'bye' }); });

async function stopAll() {
  running = false;
  clearTimeout(reconnectTimer); clearInterval(uiTimer);
  stopTimers();
  if (ws) {
    const old = ws; ws = null;
    old.onclose = old.onmessage = null;
    try { if (old.readyState === WebSocket.OPEN) old.send(JSON.stringify({ type: 'bye' })); old.close(1000); } catch { /* ignore */ }
  }
  if (stream) stream.getTracks().forEach((t) => t.stop());
  if (ctx) await ctx.close();
  ctx = stream = captureNode = playbackNode = null;
  sessionId = null; attempt = 0; dropAt = 0; ring.length = 0;
  st.keyframes = []; st.selected = new Set(); st.lastSel = null; renderKeyframes();
  ui.preview.srcObject = null;
  ui.start.disabled = false; ui.stop.disabled = true; ui.record.disabled = true; ui.drop.disabled = true;
  ui.record.textContent = '● Record'; ui.record.classList.remove('rec-on');
  setVad(0, false);
  setConn('disconnected', 'off');
}

// ------------------------------------------------------------------ stats
function sendClientStats() {
  sendJson({
    type: 'client_stats', rtt_median_ms: median(st.rtt), rtt_last_ms: st.rtt[st.rtt.length - 1],
    upload_kbps: st.rate, buffered_bytes: ws ? ws.bufferedAmount : null, chunks_captured: st.audioSent,
    reconnects: st.reconnects, resent: st.resent, video_skipped: st.videoSkipped,
  });
}

function renderStats() {
  const now = performance.now();
  if (now - st.markTime >= 1000) {
    st.rate = ((st.bytesSent - st.bytesMark) * 8) / (now - st.markTime); // kbit/s
    st.bytesMark = st.bytesSent; st.markTime = now;
  }
  const s = st.server;
  const last = st.rtt.length ? st.rtt[st.rtt.length - 1] : NaN;
  $('s-rtt').textContent = `${f1(last)} / ${f1(median(st.rtt))} ms (n=${st.rtt.length})`;
  $('s-reconn').textContent = `${st.reconnects} / ${Number.isFinite(st.lastReconnectMs) ? f0(st.lastReconnectMs) + ' ms' : '–'}`;
  $('s-resent').textContent = `${st.resent}`;
  $('s-segs').textContent = s ? `${s.vad_segments}` : `${st.segs}`;
  $('s-lastseg').textContent = st.lastSeg ? `${(st.lastSeg.durMs / 1000).toFixed(2)} s / ${f0(st.lastSeg.afterMs)} ms` : '–';
  $('s-vadlag').textContent = `${f1(st.vadLag)} ms`;
  $('s-audio').textContent = `${st.audioSent} / ${s ? s.audio_frames : '–'}`;
  $('s-gaps').textContent = s ? `${s.audio_seq_gaps} / ${s.filled_chunks} / ${s.dup_chunks}` : '–';
  $('s-echo').textContent = `${s ? s.echoed : '–'} / ${st.audioBack} / ${f1(median(st.loop))} ms`;
  $('s-play').textContent = st.play ? `${f0(st.play.bufferedMs)} ms / ${st.play.drains} / ${f0(st.play.trimmedMs)} ms` : '–';
  $('s-video').textContent = `${st.videoSent} / ${s ? s.video_frames : '–'} / ${st.videoSkipped}`;
  const v = s?.visual;
  $('s-kf').textContent = v ? `${v.frames_in} / ${v.keyframes} (${v.kept_pct} %)` : '–';
  $('s-sel').textContent = st.lastSel ? `${st.lastSel.frame_ids.length} / ${st.lastSel.image_tokens}` : '–';
  $('s-ttfab').textContent = Number.isFinite(st.lastTtfab) ? `${f0(st.lastTtfab)} ms` : '–';
  const g = st.lastStages;
  $('s-stages').textContent = g ? `${f0(g.asr_ms)} / ${f0(g.vlm_ttft_ms)} / ${f0(g.first_clause_ms)} / ${f0(g.tts_first_ms)}` : '–';
  $('s-barge').textContent = `${st.barges} / ${Number.isFinite(st.lastStopMs) ? f1(st.lastStopMs) + ' ms' : '–'}`;
  if (st.keyframes.length && Math.floor(now / 1000) !== Math.floor((now - 250) / 1000)) renderKeyframes(); // refresh ages
  $('s-rate').textContent = `${st.rate.toFixed(0)} kbit/s`;
  if (st.rec?.active) ui.recStatus.textContent = `recording ${st.rec.clip_id}: ${((now - st.recStart) / 1000).toFixed(0)} s`;
}
