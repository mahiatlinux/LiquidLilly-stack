const el = (id) => document.getElementById(id);
const bars = Array.from({ length: 25 }, () =>
  document.querySelector(".mark").appendChild(document.createElement("i")),
);
const note = el("note").textContent;
let current;
function closeCall(session, text = "Disconnected") {
  if (current !== session) return;
  current = null;
  session.mic?.getTracks().forEach((track) => track.stop());
  session.worker?.terminate();
  session.context?.close();
  el("latency").textContent = "—";
  el("state").textContent = text;
  el("note").textContent = note;
  el("toggle").textContent = "Connect microphone";
  el("toggle").className = "";
  el("toggle").disabled = false;
  document.querySelector("meter").value = 0;
  bars.forEach((bar) => (bar.style.height = "14px"));
}
function stopCall(session, reason = "Disconnected") {
  if (session !== current || session.ending) return;
  session.ending = reason;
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
  el("state").textContent = "Connecting…";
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
        return closeCall(session, session.ending);
      }
      if (msg.peaks) {
        bars.forEach(
          (bar, i) =>
            (bar.style.height = 14 + Math.min(105, msg.peaks[i] * 360) + "px"),
        );
      } else if (msg.mode) {
        el("state").textContent = "Connected";
        el("toggle").disabled = false;
        el("toggle").textContent = "End call";
        el("toggle").className = "active";
        session.started = true;
        ctx.createMediaStreamSource(mic).connect(io).connect(ctx.destination);
      } else if (msg.seq !== undefined) {
        document.querySelector("meter").value = Number(msg.active);
        el("latency").textContent = msg.lag
          ? "Catching up · " + msg.lag * 80 + " ms"
          : msg.ms + " ms inference";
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
