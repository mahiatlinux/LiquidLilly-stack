class DuplexIO extends AudioWorkletProcessor {
  constructor(options = {}) {
    super();
    this.fastStart = options.processorOptions?.fastStart === true;
    this.frame = new Float32Array(7680);
    this.i = this.pos = this.played = this.restarts = 0;
    this.pending = [];
    this.edgeIn = this.edgeOut = false;
    this.finished = false;
    this.port.onmessage = ({ data }) => {
      if (this.finished) return;
      if (data === "cancel") {
        // Return credits for discarded patches. Only audible samples enter the return channel.
        if (!this.pending.length) return;
        this.played += this.pending.length - 1;
        this.pending.length = 1;
        if (this.pos <= 0) {
          this.pending.length = this.pos = 0;
          this.played++;
        } else {
          this.fade = Math.min(960, 7680 - this.pos);
          this.fadeEnd = this.pos + this.fade;
        }
      } else if (data === "finish") {
        this.finished = true;
        if (this.i) this.emit();
        this.port.postMessage("finished");
      } else if (this.pending.length >= 2 || data.length !== 7680) {
        this.port.postMessage("protocol-error");
      } else {
        if (!this.pending.length) {
          // End every patch on a capture boundary. A completion one quantum
          // after the playhead report would waste most of a playback credit.
          let wait = 3840 - this.i;
          if (wait < 1920) wait += 3840;
          // The server produces at most one patch every other capture tick.
          // Keep nine render quanta of jitter protection on a fresh burst.
          this.pos = -(this.fastStart ? 1152 : wait);
          this.edgeIn = true;
          if (this.played) this.restarts++;
        }
        this.pending.push(data);
      }
    };
  }
  emit() {
    const frame = this.frame;
    this.port.postMessage(
      {
        frame,
        samples: this.i,
        played: this.played,
        restarts: this.restarts,
        buffered: 7680 * this.pending.length - Math.max(0, this.pos),
      },
      [frame.buffer],
    );
    this.frame = new Float32Array(7680);
    this.i = 0;
  }
  process(inputs, outputs) {
    if (this.finished) return false;
    const mic = inputs[0]?.[0];
    const out = outputs[0][0];
    for (let j = 0; j < out.length; j++) {
      if (this.pos < 0) {
        this.pos++;
        out[j] = 0;
      } else {
        if (!this.pending.length) {
          out[j] = 0;
        } else {
          // No extra buffering. Join continuous patches at unity gain. If the
          // next patch arrives during a fade, ramp its leading edge as well.
          if (this.pos === 7536) this.edgeOut = this.pending.length === 1;
          let sample = this.pending[0][this.pos];
          if (this.edgeIn && this.pos < 144) sample *= this.pos / 143;
          if (this.edgeOut && this.pos >= 7536)
            sample *= (7679 - this.pos) / 143;
          if (this.fade) {
            sample *= (this.fadeEnd - this.pos - 1) / this.fade;
            if (this.pos + 1 === this.fadeEnd) {
              this.pos = 7679;
              this.edgeOut = true;
              this.fade = 0;
            }
          }
          this.pos++;
          out[j] = sample;
        }
      }
      if (this.pos === 7680) {
        this.pending.shift();
        this.edgeIn = this.edgeOut;
        this.edgeOut = false;
        this.pos = 0;
        this.played++;
      }
      this.frame[this.i] = mic?.[j] ?? 0;
      this.frame[3840 + this.i++] = out[j];
      if (this.i === 3840) this.emit();
    }
    return true;
  }
}
registerProcessor("liquidlilly-io", DuplexIO);
