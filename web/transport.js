// All audio traffic runs directly between the render thread and this worker.
// Two credits for playback, returned only as the worklet actually plays audio.
let ws,
  audio,
  stopping = false,
  finished = false;
let sent = 0,
  ack = 0,
  received = 0,
  stopped = false,
  flushed = false;
const frames = [];
function fail(reason) {
  if (stopped) return;
  stopped = true;
  self.postMessage({ error: reason });
  ws?.close();
}
function drain() {
  if (stopped || ws.readyState !== 1) return;
  while (frames.length && sent - ack < 4 && ws.bufferedAmount < 4 * 30744) {
    const data = frames.shift();
    const packet = new ArrayBuffer(30744);
    new Uint32Array(packet, 0, 6).set([
      sent++,
      data.played,
      data.buffered,
      frames.length,
      data.samples,
      data.restarts,
    ]);
    new Float32Array(packet, 24).set(data.frame);
    ws.send(packet);
  }
  if (finished && !flushed && !frames.length && sent === ack) {
    flushed = true;
    ws.send("finish");
  }
}
function capture({ data }) {
  if (stopped) return;
  if (data === "finished") {
    finished = true;
    return drain();
  }
  if (data === "protocol-error" || data.played > received)
    return fail("Playback protocol error");
  // A wedged device cannot be buffered indefinitely. Never silently drop input.
  if (frames.length >= 150) return fail("Speech engine stalled for 12 seconds");
  frames.push(data);
  if (sent % 2 === 0 && frames.length === 1) {
    const peaks = [];
    for (let i = 0; i < 25; i++) {
      let peak = 0;
      for (let j = i * 150; j < (i + 1) * 150; j++)
        peak = Math.max(peak, Math.abs(data.frame[j]));
      peaks.push(peak);
    }
    self.postMessage({ peaks });
  }
  drain();
}
self.onmessage = ({ data }) => {
  if (data === "stop") {
    if (!stopping) {
      stopping = true;
      audio.postMessage("finish");
      setTimeout(() => fail("Call shutdown timed out"), 15000);
    }
    return;
  }
  audio = data.port;
  audio.onmessage = capture;
  ws = new WebSocket(data.url);
  ws.binaryType = "arraybuffer";
  ws.onclose = () => fail("Connection ended");
  ws.onmessage = ({ data }) => {
    if (stopped) return;
    if (data instanceof ArrayBuffer) {
      received++;
      if (!stopping) audio.postMessage(new Float32Array(data), [data]);
      return;
    }
    const msg = JSON.parse(data);
    if (msg.cancel) {
      if (!stopping) audio.postMessage("cancel");
      return;
    }
    if (msg.ended) {
      stopped = true;
      ws.close();
    }
    if (msg.seq !== undefined) {
      if (msg.seq !== ack || ack >= sent)
        return fail("Microphone protocol error");
      ack++;
      msg.lag = frames.length;
      drain();
    }
    self.postMessage(msg);
  };
  // bufferedAmount can fall without a message arriving.
  setInterval(drain, 40);
};
