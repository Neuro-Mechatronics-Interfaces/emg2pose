"use strict";

const StudioInspection = (() => {
  const node = id => document.getElementById(id);
  const text = value => typeof value === "string" && value.trim().length > 0;
  const pair = p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite);
  const dot = (a,b) => a.reduce((sum,v,i) => sum+v*b[i],0);
  const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const unit = v => v.map(x => x/Math.hypot(...v));

  function validate(data = {}, times, sleeve) {
    const aligned = a => Array.isArray(a) && a.length === times.length && a.every(v => v === null || Number.isFinite(v));
    if ((data.gapMm && !aligned(data.gapMm)) ||
        (data.estimated && (!Array.isArray(data.estimated) || data.estimated.length !== times.length ||
          !data.estimated.every(x => typeof x === "boolean"))) ||
        (data.frameIds && (!aligned(data.frameIds) || !data.frameIds.every((v,i) =>
          Number.isSafeInteger(v) && (!i || v > data.frameIds[i-1])))))
      throw Error("Optical measurements must match the scene frames.");
    if (!["tracks","events","cameras"].every(key => data[key] === undefined || Array.isArray(data[key])))
      throw Error("Expected arrays for signal tracks, trials and camera observations.");
    for (const row of data.tracks ?? []) {
      if (!text(row.name) || !text(row.units) || !aligned(row.values) ||
          (row.prediction && (!aligned(row.prediction) || !text(row.model))))
        throw Error("Invalid signal or model comparison.");
    }
    for (const event of data.events ?? []) {
      if (!text(event.label) || !Number.isFinite(event.time) || event.time < 0 || event.time > times.at(-1))
        throw Error("Invalid trial marker.");
    }
    for (const view of data.cameras ?? []) {
      if ((view.pixelScale !== undefined && (!Number.isFinite(view.pixelScale) || view.pixelScale <= 0)) ||
          !Number.isInteger(view.index) || times[view.index] === undefined || !text(view.label) ||
          !text(view.jpeg) || !Array.isArray(view.points) || !view.points.length ||
          !view.points.every(p => pair(p.observed) && pair(p.projected) && text(p.name)))
        throw Error("Invalid camera registration record.");
    }
    StudioSignals.validateNative(data.native, sleeve.channels.length);
  }

  function create(canvas, redraw, seek) {
    const main = document.querySelector("main");
    const map = node("contacts"), channel = node("channel"), compare = node("compare");
    const signals = StudioSignals.traces(seek);
    const hits = [], pads = [];
    let sleeve, times, data, median, raw, selected, cursor, startPointer;
    let revision = 0, photoRevision = 0;
    const series = StudioSignals.series;

    function configure() {
      selected = +channel.value;
      const n = sleeve.channels.length;
      const values = times.map((_,i) => sleeve.valid[i*n+selected] ? sleeve.rms[i*n+selected] : null);
      const rows = [series(sleeve.channels[selected]+" RMS", values, "µV", "#75e4cf",
        {current:frame => AnatomyGeometry.amplitude(sleeve,selected,frame)})];
      const track = data.tracks?.[+compare.value];
      node("trackNote").textContent = track?.prediction ? "Matched frames · shared angle scale" :
        track ? "" : data.estimated ? "Dotted gap trace and * indicate reconstructed tips." : "";
      const observed = times.map((_,i) => i).filter(i => values[i] !== null &&
        (!track || (track.values[i] !== null && (!track.prediction || track.prediction[i] !== null))));
      const jump = node("jumpSignal");
      jump.disabled = !observed.length;
      jump.textContent = track?.prediction ? "Next matched interval" : "Next valid signal";
      jump.onclick = () => {
        const next = observed.find((i,k) => times[i] > cursor && (!k || i > observed[k-1]+1));
        seek(times[next ?? observed[0]]);
      };
      if (raw) {
        const native = raw(selected);
        rows.push(series("Native EMG",native.values,"µV","#8abaff",{native}));
      } else if (!track?.prediction) rows.push(series("Sleeve median",median,"µV","#8abaff"));
      if (track) {
        rows.push(series(track.name,track.values,track.units,"#ffc680"));
        if (track.prediction) {
          const reference = rows.at(-1);
          const prediction = series(track.model,track.prediction,track.units,"#9ec0ff");
          reference.low = prediction.low = Math.min(reference.low,prediction.low);
          reference.high = prediction.high = Math.max(reference.high,prediction.high);
          rows.push(prediction);
          const error = track.values.map((v,i) => v == null || track.prediction[i] == null ?
            null : Math.abs(v-track.prediction[i]));
          rows.push(series("Absolute error",error,track.units,"#ff9d9d"));
        }
      } else if (data.gapMm) rows.push(series("Thumb–index gap",data.gapMm,"mm","#ffc680",{estimated:data.estimated}));
      node("pad").textContent = (sleeve.bindingVerified === true ? "Pad " : "Nominal pad ") +
        sleeve.electrodes[selected]+" · "+sleeve.regions[sleeve.groups[selected]]+" strip";
      signals.reset(times,rows);
      redraw();
    }

    function install(next, clock, inspection = {}) {
      revision++;
      sleeve = next;
      data = inspection;
      times = clock;
      cursor = 0;
      hits.length = pads.length = 0;
      raw = null;
      main.classList.toggle("review",!!sleeve);
      main.classList.remove("controlsOpen");
      for (const id of ["signals","inspector","drawer"]) node(id).hidden = !sleeve;
      node("registration").close();
      node("trialLabel").hidden = !sleeve || !data.events?.length;
      node(sleeve ? "transportDock" : "transportHome").prepend(node("transport"));
      node("frameEvidence").textContent = "";
      if (!sleeve) {
        node("jumpSignal").onclick = null;
        signals.reset([0],[]);
        return;
      }
      const {channels, scale, cadMm} = sleeve;
      node("mapTitle").textContent = cadMm ? "Flat sleeve · CAD" : "Recorded channel order";
      node("bindingState").textContent = sleeve.bindingVerified === true ? "Pad order verified by source" : "Pad order provisional";
      node("scaleLow").textContent = Math.round(scale[0])+" µV";
      node("scaleHigh").textContent = Math.round(scale[1])+" µV";
      node("clockEvidence").textContent = data.timing || "Timing evidence unavailable in this scene.";
      channel.replaceChildren(...channels.map((name,i) => new Option(name,i)));
      compare.replaceChildren();
      if (data.gapMm) compare.add(new Option("Thumb–index gap","-1"));
      for (const [i,row] of (data.tracks || []).entries())
        compare.add(new Option(row.name+(row.model ? " · "+row.model : ""),i));
      node("compareLabel").hidden = !compare.length;
      node("trial").replaceChildren(new Option("Go to trial…",""),
        ...(data.events || []).map(row => new Option(row.label,row.time)));
      node("capture").replaceChildren(...(data.cameras || []).map((view,i) => new Option(view.label,i)));
      node("checkFit").hidden = !data.cameras?.length;
      node("linkRaw").hidden = !data.native;
      node("rawResult").textContent = "";
      node("linkRaw").disabled = false;
      node("linkRaw").textContent = "Link native EMG";
      median = times.map((_,i) => {
        const valid = channels.map((_,k) => AnatomyGeometry.amplitude(sleeve,k,[i,i,0]))
          .filter(Number.isFinite).sort((a,b) => a-b);
        if (!valid.length) return null;
        return (valid[Math.floor((valid.length-1)/2)] + valid[Math.floor(valid.length/2)])/2;
      });
      configure();
    }

    function camera(poses, fallback) {
      const wrist = poses.get("skin/lunate_r")?.slice(12,15);
      const elbow = poses.get("skin/ulna_r")?.slice(12,15);
      if (!wrist || !elbow) return fallback;
      const vector = wrist.map((x,i) => x-elbow[i]);
      const length = Math.hypot(...vector);
      if (length < 1) return fallback;
      const axis = unit(vector);
      const up = unit(cross(axis, Math.abs(axis[2]) < .98 ? [0,0,-1] : [0,-1,0]));
      const vertical = cross(axis,up);
      const rows = [axis,vertical,cross(axis,vertical)];
      rows.focus = elbow.map((x,i) => x + .81*vector[i]);
      rows.radius = Math.max(.63*length,1.05*length*Math.min(1,canvas.clientHeight/canvas.clientWidth));
      return rows;
    }

    function project(vertices, rows, center, pan, extent) {
      hits.length = 0;
      const width = canvas.clientWidth, height = canvas.clientHeight;
      const factor = Math.min(width,height)/(2*extent);
      const seen = new Set();
      for (let i=0; i<sleeve.contacts.length; i++) {
        const id = sleeve.contacts[i], start = i*9;
        if (id < 0) continue;
        if (id === selected) vertices.set([1,1,1],start+6);
        if (seen.has(id)) continue;
        seen.add(id);
        if (dot(vertices.subarray(start+3,start+6),rows[2]) <= 0) continue;
        const relative = center.map((v,k) => vertices[start+k]-v);
        hits.push([width/2 + (dot(relative,rows[0])-pan[0])*factor,
          height/2 - (dot(relative,rows[1])-pan[1])*factor,id]);
      }
    }

    function flatMap(frame) {
      const {ctx,w,h} = StudioSignals.setup(map);
      const xy = sleeve.cadMm;
      const columns = Math.ceil(Math.sqrt(sleeve.channels.length*w/Math.max(h,1)));
      const locations = xy || sleeve.channels.map((_,i) => [i%columns, -Math.floor(i/columns)]);
      const x = locations.map(p => p[0]), y = locations.map(p => p[1]);
      const left = Math.min(...x), right = Math.max(...x), top = Math.max(...y), bottom = Math.min(...y);
      const scale = Math.min((w-18)/Math.max(right-left,1),(h-32)/Math.max(top-bottom,1));
      const radius = Math.max(1.5,Math.min(5,scale*(xy ? 4.6 : .34)));
      pads.length = 0;
      if (xy) {
        ctx.fillStyle = "#c2cfdc";
        ctx.font = "11px Segoe UI";
        ctx.fillText("Elbow end",1,11);
        ctx.fillText("Wrist end",1,h-1);
      }
      locations.forEach(([a,b],i) => {
        const px = w/2 + (a-(left+right)/2)*scale, py = h/2 - (b-(top+bottom)/2)*scale;
        pads.push([px,py,i]);
        ctx.fillStyle = "rgb("+AnatomyGeometry.electrodeColor(sleeve,i,frame,"rms").map(v => Math.round(255*v)).join(",")+")";
        ctx.beginPath();
        ctx.arc(px,py,radius,0,2*Math.PI);
        ctx.fill();
        if (selected===i) {
          ctx.strokeStyle = "white";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(px,py,radius+2,0,2*Math.PI);
          ctx.stroke();
        }
      });
    }

    function draw(frame,time) {
      cursor = time;
      const key = frame[2] < .5 ? frame[0] : frame[1];
      const value = AnatomyGeometry.amplitude(sleeve,selected,frame);
      node("amplitude").textContent = value == null ? "Missing EMG" : value.toFixed(1)+" µV";
      node("frameEvidence").textContent = (data.frameIds ? "SDK "+data.frameIds[key] : "Frame "+(key+1)) +
        (frame[2] > 0 && frame[2] < 1 ? " · Interpolated RMS" : " · Sampled RMS");
      flatMap(frame);
      signals.draw(time,frame);
    }

    function pick(e,points,limit) {
      let best = limit, choice;
      for (const [x,y,id] of points) {
        const distance = Math.hypot(x-e.offsetX,y-e.offsetY);
        if (distance < best) { best = distance; choice = id; }
      }
      if (choice !== undefined) { channel.value = choice; configure(); }
    }
    canvas.addEventListener("pointerdown",e => { startPointer = e.button === 0 ? [e.clientX,e.clientY] : null; });
    canvas.addEventListener("pointerup",e => {
      if (sleeve && node("sleeveMode").value !== "none" && startPointer &&
          Math.hypot(e.clientX-startPointer[0],e.clientY-startPointer[1])<4) pick(e,hits,9);
      startPointer = null;
    });
    map.onclick = e => pick(e,pads,10);
    channel.onchange = compare.onchange = configure;
    node("drawer").onclick = () => main.classList.toggle("controlsOpen");
    node("followArm").onchange = redraw;
    node("trial").onchange = e => {
      if (e.target.value) seek(+e.target.value);
      e.target.value = "";
    };
    function step(delta) {
      const [a,b,fraction] = ReplayScene.bracket(times,cursor);
      const i = (fraction < .5 ? a : b) + delta;
      cursor = times[Math.min(times.length-1,Math.max(0,i))];
      seek(cursor);
    }
    node("previousFrame").onclick = () => step(-1);
    node("nextFrame").onclick = () => step(1);

    node("linkRaw").onclick = () => {
      if (!raw) return node("rawFiles").click();
      raw = null;
      node("linkRaw").textContent = "Link native EMG";
      node("rawResult").textContent = "";
      configure();
    };
    node("rawFiles").onchange = async e => {
      const ticket = revision;
      const files = [...e.target.files];
      e.target.value = "";
      node("linkRaw").disabled = true;
      node("rawResult").textContent = "Checking recording hashes and sample counters…";
      try {
        const read = await StudioSignals.link(files,data.native);
        if (ticket !== revision) return;
        raw = read;
        node("linkRaw").textContent = "Unlink native EMG";
        node("rawResult").textContent = "Native EMG · "+data.native.rateHz+" Hz · Window autoscale";
        configure();
      } catch (error) {
        if (ticket === revision) node("rawResult").textContent = error.message;
      } finally {
        if (ticket === revision) node("linkRaw").disabled = false;
      }
    };

    async function photo() {
      const ticket = ++photoRevision;
      const view = data.cameras[node("capture").selectedIndex];
      const target = node("photo"), ctx = target.getContext("2d");
      ctx.clearRect(0,0,target.width,target.height);
      node("residual").textContent = "";
      try {
        const bytes = Uint8Array.from(atob(view.jpeg), c => c.charCodeAt(0));
        const image = await createImageBitmap(new Blob([bytes],{type:"image/jpeg"}));
        if (ticket !== photoRevision || !node("registration").open) { image.close(); return; }
        target.width = image.width;
        target.height = image.height;
        ctx.drawImage(image,0,0);
        image.close();
        const notes = [];
        for (const {observed,projected,name} of view.points) {
          ctx.save();
          ctx.scale(view.pixelScale || 1,view.pixelScale || 1);
          ctx.lineWidth = 1.5;
          ctx.strokeStyle = "#00ffdb";
          ctx.beginPath();
          ctx.arc(...observed,7,0,2*Math.PI);
          ctx.stroke();
          ctx.fillStyle = "#ff902d";
          ctx.fillRect(projected[0]-2,projected[1]-2,5,5);
          ctx.beginPath();
          ctx.moveTo(...observed);
          ctx.lineTo(...projected);
          ctx.stroke();
          ctx.restore();
          notes.push(name+" "+Math.hypot(observed[0]-projected[0],observed[1]-projected[1]).toFixed(2)+" px");
        }
        node("residual").textContent = "Ring = observed · Orange = reprojection · "+notes.join(" · ");
      } catch {
        if (ticket === photoRevision) node("residual").textContent = "Camera image unavailable.";
      }
    }
    node("capture").onchange = photo;
    node("checkFit").onclick = () => {
      node("fitNote").textContent = data.fitNote || sleeve.placement;
      node("registration").showModal();
      photo();
    };
    node("jumpCapture").onclick = () => {
      seek(times[data.cameras[node("capture").selectedIndex].index]);
      node("registration").close();
    };
    return {install,draw,project,camera};
  }
  return {create,validate};
})();
