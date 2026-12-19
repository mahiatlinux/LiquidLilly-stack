const el = (id) => document.getElementById(id);
const main = document.querySelector("main");
const label = el("toggle").querySelector("span");
const lines = el("lines");
new ResizeObserver(() => {
  lines.scrollTop = lines.scrollHeight;
}).observe(lines);
let current;
el("theme").onclick = () => {
  const dark = document.documentElement.classList.toggle("dark");
  el("theme").setAttribute("aria-pressed", dark);
};
el("mute").onclick = () => {
  if (!current?.started) return;
  const track = current.mic.getAudioTracks()[0];
  track.enabled = !track.enabled;
  el("mute").setAttribute("aria-pressed", !track.enabled);
  el("state").textContent = track.enabled ? "" : "Muted";
};

function caption(session, { turn, text, final }) {
  if (session.turn !== turn) {
    session.turn = turn;
    session.packets = session.shown = 0;
    lines.append(document.createElement("p"));
    if (lines.children.length > 6) lines.firstChild.remove();
  }
  // Caramel streams 160 ms packets without phoneme timestamps. Pace the
  // reveal against playback and finish the line on the last audible packet.
  const words = text.split(/\s+/);
  const count = final
    ? words.length
    : Math.min(words.length, Math.ceil(++session.packets / 2));
  const line = lines.lastChild;
  // A later packet may supply punctuation for an already visible word.
  if (session.shown && words.length >= session.shown) {
    const i = session.shown - 1;
    const last = (i ? " " : "") + words[i];
    if (line.lastChild.textContent !== last) line.lastChild.textContent = last;
  }
  const previous = session.shown;
  while (session.shown < count) {
    const word = document.createElement("span");
    word.textContent = (session.shown ? " " : "") + words[session.shown++];
    line.appendChild(word);
  }
  if (session.shown !== previous) lines.scrollTop = lines.scrollHeight;
  main.classList.add("speaking");
  clearTimeout(session.fade);
  if (final)
    session.fade = setTimeout(() => main.classList.remove("speaking"), 200);
}
function closeCall(session, text = "") {
  if (current !== session) return;
  current = null;
  session.mic?.getTracks().forEach((track) => track.stop());
  session.worker?.terminate();
  session.context?.close();
  clearTimeout(session.fade);
  wave.setLive(false);
  main.classList.remove("live", "speaking");
  lines.replaceChildren();
  el("state").textContent = text;
  el("mute").setAttribute("aria-pressed", false);
  label.textContent = "Start call";
  el("toggle").disabled = false;
}
function stopCall(session, reason = "") {
  if (session !== current || session.ending) return;
  session.ending = true;
  session.reason = reason;
  session.mic?.getTracks().forEach((track) => track.stop());
  if (!session.started) return closeCall(session, reason);
  el("toggle").disabled = true;
  el("state").textContent = "Ending call…";
  session.worker.postMessage("stop");
}
el("toggle").onclick = async () => {
  if (current) return stopCall(current);
  const session = (current = {});
  el("toggle").disabled = true;
  el("state").textContent = "";
  label.textContent = "Connecting…";
  try {
    const ctx = (session.context = new AudioContext({
      sampleRate: 48000,
      latencyHint: "interactive",
    }));
    if (ctx.sampleRate !== 48000)
      return closeCall(session, "48 kHz audio unavailable");
    await ctx.resume();
    await ctx.audioWorklet.addModule("/audio.js");
    const mic = (session.mic = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: false,
        autoGainControl: false,
      },
    }));
    if (current !== session) {
      mic.getTracks().forEach((t) => t.stop());
      return;
    }
    mic.getAudioTracks()[0].onended = () =>
      stopCall(session, "Microphone disconnected");
    const io = new AudioWorkletNode(ctx, "liquidlilly-io", {
      outputChannelCount: [1],
      processorOptions: {
        fastStart: document.documentElement.dataset.fastStart === "true",
      },
    });
    io.onprocessorerror = () => closeCall(session, "Audio processor stopped");
    const worker = (session.worker = new Worker("/transport.js"));
    worker.onerror = () => closeCall(session, "Audio transport stopped");
    worker.onmessage = ({ data: msg }) => {
      if (current !== session) return;
      if (msg.error) return closeCall(session, msg.error);
      if (msg.ended) {
        return closeCall(session, session.reason);
      }
      if (session.ending) return;
      if (msg.rms !== undefined) wave.level(msg.rms);
      else if (msg.cancel) main.classList.remove("speaking");
      else if (msg.caption) caption(session, msg.caption);
      else if (msg.mode) {
        main.classList.add("live");
        wave.setLive(true);
        el("toggle").disabled = false;
        label.textContent = "End call";
        session.started = true;
        ctx.createMediaStreamSource(mic).connect(io).connect(ctx.destination);
      }
    };
    const url = "ws://" + location.host + "/stream";
    worker.postMessage({ port: io.port, url }, [io.port]);
  } catch (error) {
    closeCall(
      session,
      error.name === "NotAllowedError"
        ? "Microphone permission needed"
        : "Audio unavailable",
    );
  }
};
window.addEventListener("pagehide", () => {
  if (current) stopCall(current);
});
