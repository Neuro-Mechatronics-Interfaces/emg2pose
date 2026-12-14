"use strict";

// Keep acquisition samples in the local file picker. One linked channel is
// decoded on demand and reduced to pixel extrema only when drawing.
const StudioSignals = (() => {
  const node = id => document.getElementById(id);
  const finite = Number.isFinite;

  async function link(files, spec) {
    const parts = [];
    for (const chunk of spec.chunks) {
      const file = files.find(f => f.name === chunk.file);
      if (!file || file.size > 512 * 1024 * 1024) throw Error("Select the original chunks including " + chunk.file);
      const buffer = await file.arrayBuffer();
      const hash = await crypto.subtle.digest("SHA-256", buffer);
      const hex = Array.from(new Uint8Array(hash), x => x.toString(16).padStart(2, "0")).join("");
      if (hex !== chunk.sha256) throw Error("Recording mismatch for " + file.name);
      const {header, block, samples, first, blocks} = chunk;
      if (header + block * blocks !== file.size) throw Error("Incorrect recording extent.");
      const view = new DataView(buffer);
      for (let k = 0; k < blocks; k++) {
        const offset = header + k * block;
        for (let i = 0; i < samples; i++) {
          if (view.getInt32(offset + 4 * i, true) !== first + k * samples + i)
            throw Error("Native sample counter discontinuity.");
        }
      }
      parts.push({view, chunk});
    }
    return channel => {
      const start = spec.chunks[0].first;
      const values = new Float32Array(spec.chunks.reduce((n, part) => n + part.blocks * part.samples, 0));
      for (const {view, chunk} of parts) {
        const {header, block, samples, first, blocks} = chunk;
        for (let k = 0; k < blocks; k++) {
          const offset = header + k * block + samples * (4 + 2 * spec.columns[channel]);
          for (let i = 0; i < samples; i++) {
            const sample = view.getUint16(offset + 2 * i, true);
            values[first - start + k * samples + i] = sample === 0 || sample === 65535 ? NaN : (sample - 32768) * spec.gainUv;
          }
        }
      }
      return {values, start:spec.offset + start * spec.step, step:spec.step, interval:spec.interval};
    };
  }

  function validateNative(spec, count) {
    if (!spec) return;
    const positive = n => Number.isSafeInteger(n) && n > 0;
    if (!finite(spec.rateHz) || spec.rateHz <= 0 || !finite(spec.offset) || !finite(spec.step) || spec.step <= 0 || !finite(spec.gainUv) || spec.gainUv <= 0 ||
        !Array.isArray(spec.columns) || spec.columns.length !== count || new Set(spec.columns).size !== count ||
        !spec.columns.every(i => Number.isSafeInteger(i) && i >= 0) ||
        !Array.isArray(spec.interval) || spec.interval.length !== 2 || !spec.interval.every(finite) ||
        spec.interval[1] <= spec.interval[0] || !Array.isArray(spec.chunks) || !spec.chunks.length)
      throw Error("Invalid native EMG metadata.");
    let previous, bytes = 0;
    for (const part of spec.chunks) {
      if (!positive(part.header) || !positive(part.samples) || !positive(part.blocks) || !positive(part.block) ||
          !Number.isSafeInteger(part.first) || (previous !== undefined && previous !== part.first) ||
          !spec.columns.every(i => (6 + 2 * i) * part.samples <= part.block) ||
          !/^[a-f0-9]{64}$/.test(part.sha256) || typeof part.file !== "string")
        throw Error("Invalid native EMG chunk.");
      previous = part.first + part.blocks * part.samples;
      bytes += part.header + part.blocks * part.block;
    }
    if (bytes > 512 * 1024 * 1024) throw Error("Native recording exceeds 512 MiB.");
  }

  function setup(canvas) {
    const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(devicePixelRatio, 2);
    if (canvas.width !== Math.round(w*dpr) || canvas.height !== Math.round(h*dpr)) {
      canvas.width = Math.round(w*dpr);
      canvas.height = Math.round(h*dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return {ctx, w, h};
  }

  function series(label, values, units, color, extra = {}) {
    let low = 0, high = 0;
    for (const v of values) {
      if (!finite(v)) continue;
      low = Math.min(low, v);
      high = Math.max(high, v);
    }
    if (high === low) high++;
    const title = document.createElement("div");
    title.style.color = color;
    title.title = label + " · " + low.toFixed(1) + " to " + high.toFixed(1) + " " + units;
    const output = document.createElement("output");
    title.append(label, output);
    return {values, low, high, title, output, color, units, ...extra};
  }

  function traces(seek) {
    const canvas = node("chart"), range = node("signalRange");
    let times, lanes, start = 0, end = 0, cursor = 0;
    function windowAt(t) {
      const width = Math.min(+range.value || times.at(-1), times.at(-1));
      start = Math.max(0, Math.min(t - width/2, times.at(-1) - width));
      end = start + width;
    }
    function reset(clock, rows) {
      times = clock;
      lanes = rows;
      node("signalLabels").replaceChildren(...rows.map(row => row.title));
      windowAt(cursor);
    }
    function draw(time, frame) {
      cursor = time;
      if (time < start || time > end) windowAt(time);
      const {ctx, w, h} = setup(canvas);
      const width = Math.max(1, w - 34), duration = end - start || 1;
      const x = t => 12 + (t-start) * width / duration;
      const lane = (h - 24) / lanes.length;
      ctx.fillStyle = "#a4b5c8";
      ctx.font = "11px Segoe UI";
      ctx.textAlign = "center";
      const ticks = Math.max(2, Math.floor(width/90));
      for (let i = 0; i <= ticks; i++) {
        const stamp = start + duration*i/ticks;
        ctx.fillRect(x(stamp), 4, .22, h-24);
        ctx.fillText(stamp.toFixed(duration < 2 ? 2 : 1)+"s", Math.max(24, Math.min(w-24,x(stamp))), h-5);
      }
      lanes.forEach((row, j) => {
        const {values, estimated, color, units, output, native} = row;
        let {low, high} = row;
        if (native) {
          const first = Math.max(0,Math.ceil((Math.max(native.interval[0],start)-native.start)/native.step));
          const last = Math.min(values.length-1,Math.floor((Math.min(native.interval[1],end)-native.start)/native.step));
          let peak = 1;
          for (let i=first; i<=last; i++) if (finite(values[i])) peak = Math.max(peak,Math.abs(values[i]));
          high = peak;
          low = -peak;
          row.title.title = "Visible window ±"+peak.toFixed(1)+" µV";
        }
        const y = v => 4 + lane*(j+1) - 4 - (v-low)/(high-low)*(lane-8);
        ctx.fillStyle = "#344253";
        ctx.fillRect(0, 4 + lane*(j+1), w, 1);
        ctx.strokeStyle = ctx.fillStyle = color;
        ctx.lineWidth = 1.25;
        const index = frame[2] < .5 ? frame[0] : frame[1];
        let value = row.current ? row.current(frame) : values[index];
        if (native) {
          const sample = t => (t-native.start)/native.step;
          const [a,b] = native.interval;
          value = time >= a && time <= b ? values[Math.round(sample(time))] : null;
          ctx.beginPath();
          let contiguous = false;
          const first = Math.max(0, Math.ceil(sample(Math.max(start,a))));
          const last = Math.min(values.length, Math.floor(sample(Math.min(end,b)))+1);
          for (let i=first; i<last;) {
            if (!finite(values[i])) { contiguous = false; i++; continue; }
            const px = x(native.start+i*native.step);
            let min = values[i], max = min;
            if (contiguous) ctx.lineTo(px,y(values[i]));
            else ctx.moveTo(px,y(values[i]));
            contiguous = true;
            i++;
            while (i<last && finite(values[i]) && x(native.start+i*native.step) < px+1) {
              min = Math.min(min,values[i]);
              max = Math.max(max,values[i++]);
            }
            ctx.lineTo(px,y(min));
            ctx.lineTo(px,y(max));
            ctx.lineTo(px,y(values[i-1]));
          }
          ctx.stroke();
        } else {
          const first = ReplayScene.bracket(times,start)[0], last = ReplayScene.bracket(times,end)[1];
          for (const dotted of estimated ? [false,true] : [false]) {
            ctx.setLineDash(dotted ? [2,3] : []);
            ctx.beginPath();
            let connected = false;
            for (let i=first; i<=last; i++) {
              if (!finite(values[i])) { connected = false; continue; }
              const px = x(times[i]), py = y(values[i]);
              if (connected && (!estimated || (estimated[i] || estimated[i-1]) === dotted)) ctx.lineTo(px,py);
              else ctx.moveTo(px,py);
              if (!connected && !finite(values[i+1])) ctx.fillRect(px-1,py-1,2,2);
              connected = true;
            }
            ctx.stroke();
          }
          ctx.setLineDash([]);
        }
        output.textContent = finite(value) ? value.toFixed(1)+" "+units+(estimated?.[index] ? " *" : "") : "Missing";
        if (finite(value)) {
          ctx.beginPath();
          ctx.arc(x(time),y(value),2.8,0,Math.PI*2);
          ctx.fill();
        }
      });
      ctx.fillStyle = "#fff";
      ctx.fillRect(x(time),3,1.3,h-22);
    }
    function scrub(event) {
      const fraction = (event.offsetX - 12) / Math.max(1,canvas.clientWidth - 34);
      seek(start + Math.min(1, Math.max(0, fraction))*(end-start));
    }
    range.onchange = () => { windowAt(cursor); draw(cursor,ReplayScene.bracket(times,cursor)); };
    canvas.onpointerdown = event => { canvas.setPointerCapture(event.pointerId); scrub(event); };
    canvas.onpointermove = event => { if (canvas.hasPointerCapture(event.pointerId)) scrub(event); };
    return {reset, draw};
  }
  return {traces, link, series, setup, validateNative};
})();
