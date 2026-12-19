// All audio traffic runs directly between the render thread and this worker.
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
const captions = [];
let started = 0;
function showPlayed() {
  while (captions.length && captions[0].packet <= started) {
    self.postMessage({ caption: captions.shift().caption });
  }
}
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
  // A partially consumed packet has started playing, even though its
  // credit is still outstanding. Discarded packets have no caption.
  started = data.played + Number(data.buffered % 7680 !== 0);
  showPlayed();
  let power = 0;
  for (let i = 0; i < data.samples; i++) power += data.frame[i] ** 2;
  self.postMessage({ rms: Math.sqrt(power / data.samples) });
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
    if (msg.bufferPackets) audio.postMessage({ bufferPackets: msg.bufferPackets });
    if (msg.cancel) {
      captions.length = 0;
      self.postMessage({ cancel: true });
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
      if (msg.caption) {
        if (msg.caption.final || msg.caption.turn < 0) audio.postMessage("play");
        captions.push({ packet: received, caption: msg.caption });
        showPlayed();
      }
      drain();
      return;
    }
    self.postMessage(msg);
  };
  // bufferedAmount can fall without a message arriving.
  setInterval(drain, 40);
};
