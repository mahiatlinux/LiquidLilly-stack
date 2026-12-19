const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
let Processor;
const frames = [];
const context = {
  AudioWorkletProcessor: class {
    constructor() {
      this.port = { postMessage: (x) => frames.push(x) };
    }
  },
  registerProcessor: (name, cls) => {
    assert.equal(name, "liquidlilly-io");
    Processor = cls;
  },
  Float32Array,
};
vm.runInNewContext(fs.readFileSync("web/audio.js", "utf8"), context);
const io = new Processor();
const patch = new Float32Array(7680).map((_, i) => i / 8192);
const tapered = patch.slice();
for (let i = 0; i < 144; i++) {
  tapered[i] *= i / 143;
  tapered[7679 - i] *= i / 143;
}
const mic = new Float32Array(128).fill(-0.125);
let outputs = [];
for (let step = 0; step < 120; step++) {
  if (step === 15) io.port.onmessage({ data: patch });
  let block = new Float32Array(128);
  assert.equal(io.process([[mic]], [[block]]), true);
  outputs.push(...block);
}
assert.equal(frames.length, 4);
assert.deepEqual(outputs, [
  ...Array(3840).fill(0),
  ...tapered,
  ...Array(3840).fill(0),
]);
for (const [i, { frame, played, buffered, samples }] of frames.entries()) {
  assert.equal(samples, 3840);
  assert.ok(buffered <= 15360);
  assert.equal(played, i >= 2 ? 1 : 0);
  assert.equal(frame.length, 7680);
  assert(frame.slice(0, 3840).every((v) => v === -0.125));
  assert.deepEqual(
    Array.from(frame.slice(3840)),
    outputs.slice(3840 * i, 3840 * (i + 1)),
  );
}
for (let i = 0; i < 3; i++) io.port.onmessage({ data: patch });
assert.equal(frames.pop(), "protocol-error");

const jitter = new Processor();
let played = [];
for (let step = 0; step < 152; step++) {
  if (step === 0 || step === 74) jitter.port.onmessage({ data: patch });
  const block = new Float32Array(128);
  jitter.process([[mic]], [[block]]);
  played.push(...block);
}
assert.deepEqual(played, [
  ...Array(3840).fill(0),
  ...tapered.slice(0, 144),
  ...patch.slice(144),
  ...patch.slice(0, 7536),
  ...tapered.slice(7536),
  ...Array(256).fill(0),
]);

// Test every possible arrival quantum, including the old credit race at
// the 160 ms boundary. Completed audio must be acknowledged in that frame.
for (let phase = 0; phase < 30; phase++) {
  const p = new Processor();
  const before = frames.length;
  for (let tick = 0; tick < 120; tick++) {
    if (tick === phase) p.port.onmessage({ data: patch });
    p.process([[mic]], [[new Float32Array(128)]]);
    if (p.played > 0) {
      assert.equal((tick + 1) % 30, 0);
      assert.equal(frames.at(-1).played, 1);
      assert.ok(frames.length > before);
      const wait = (tick + 1 - phase) * 128 - 7680;
      assert.ok(wait >= 1920 && wait < 5760);
      break;
    }
  }
  assert.equal(p.played, 1);
}

// A barge-in cancels a queued patch, fades the active one over twenty ms,
// then reports both credits while returning exactly the audible waveform.
const cut = new Processor();
const loud = new Float32Array(7680).fill(0.5);
{
  const buffered = new Processor();
  const send = (data) => buffered.port.onmessage({ data });
  const render = () => {
    const block = new Float32Array(128);
    buffered.process([[mic]], [[block]]);
    return block;
  };
  send({ bufferPackets: 16 });
  for (let i = 0; i < 7; i++) send(loud);
  for (let i = 0; i < 90; i++) assert.ok(render().every((v) => v === 0));
  assert.equal(frames.at(-1).buffered, 7 * 7680);
  assert.equal(frames.at(-1).played, 0);
  send("cancel");
  assert.equal(buffered.played, 7);
  send(loud);
  send("play");
  for (let i = 0; i < 32; i++) render();
  assert.equal(render()[0], 0.5);
  for (let i = 0; i < 60; i++) render();
  assert.equal(buffered.played, 8);
  for (let i = 0; i < 8; i++) send(loud);
  for (let i = 0; i < 32; i++) render();
  assert.equal(render()[0], 0.5);
  send("cancel");
  for (let i = 0; i < 8; i++) render();
  assert.equal(buffered.played, 16);
}
cut.port.onmessage({ data: loud });
cut.port.onmessage({ data: loud });
let heard = [];
for (let i = 0; i < 90; i++) {
  if (i === 40) cut.port.onmessage({ data: "cancel" });
  const block = new Float32Array(128);
  cut.process([[mic]], [[block]]);
  heard.push(...block);
}
assert.equal(cut.played, 2);
assert.equal(heard[5119], 0.5);
assert.ok(heard[5120] < 0.5 && heard[5120] > 0.49);
assert.ok(heard.slice(6079).every((v) => v === 0));
assert.deepEqual(
  frames.slice(-3).flatMap((f) => Array.from(f.frame.slice(3840))),
  heard,
);

// The short startup path must tolerate a late second packet while keeping
// the microphone return bit-identical across the unaligned credit boundary.
for (let phase = 0; phase < 30; phase++) {
  const p = new Processor({ processorOptions: { fastStart: true } });
  const start = frames.length;
  const output = [];
  for (let step = 0; step < 180; step++) {
    if (step === phase || step === phase + 67) p.port.onmessage({ data: loud });
    const block = new Float32Array(128);
    p.process([[mic]], [[block]]);
    output.push(...block);
  }
  const onset = (phase + 9) * 128;
  assert.equal(
    output.findIndex((v) => v !== 0),
    onset + 1,
  );
  assert.ok(
    output.slice(onset + 144, onset + 15360 - 144).every((v) => v === 0.5),
  );
  assert.equal(p.played, 2);
  assert.deepEqual(
    frames.slice(start).flatMap((f) => Array.from(f.frame.slice(3840))),
    output,
  );
}

// The worker releases captions on actual playback and drops queued text
// when interrupted. The level meter must never include the speaker return.
{
  const events = [];
  const commands = [];
  const port = {
    postMessage(data) {
      commands.push(data);
    },
  };
  const self = { postMessage: (event) => events.push(event) };
  let socket;
  class WebSocket {
    constructor() {
      socket = this;
      this.readyState = 1;
      this.bufferedAmount = 0;
    }
    send() {}
  }
  vm.runInNewContext(fs.readFileSync("web/transport.js", "utf8"), {
    self,
    WebSocket,
    ArrayBuffer,
    setInterval() {},
  });
  self.onmessage({ data: { port } });
  socket.onmessage({ data: JSON.stringify({ mode: "duplex", bufferPackets: 16 }) });
  assert.equal(commands[0].bufferPackets, 16);
  const capture = (played, buffered) => {
    const frame = new Float32Array(7680);
    frame.fill(0.5, 3840);
    port.onmessage({ data: { played, buffered, samples: 3840, frame } });
  };
  const reply = (seq, text) => {
    socket.onmessage({ data: new ArrayBuffer(30720) });
    socket.onmessage({ data: JSON.stringify({ seq, caption: { text } }) });
  };
  const shown = () =>
    events.filter((e) => e.caption).map((e) => e.caption.text);
  capture(0, 0);
  reply(0, "first");
  capture(0, 7680);
  assert.deepEqual(shown(), []);
  capture(0, 3840);
  assert.deepEqual(shown(), ["first"]);
  reply(1, "queued");
  socket.onmessage({ data: JSON.stringify({ cancel: true }) });
  capture(2, 0);
  assert.deepEqual(shown(), ["first"]);
  socket.onmessage({ data: new ArrayBuffer(30720) });
  socket.onmessage({ data: JSON.stringify({ seq: 2, caption: { turn: 2, final: true } }) });
  assert.equal(commands.at(-1), "play");
  assert.ok(events.filter((e) => "rms" in e).every((e) => e.rms === 0));
}
