"use strict";

const get = (id) => document.getElementById(id);
const controls = get("jointControls");
const poses = {};
const clips = new Map();
let configuration;
let mode = "playback";
let generation = 0;
let ready = false;
let sending = false;
let dirty = false;
let display = "skin";

function showRegions() {
  const boxes = [...get("regions").querySelectorAll("input")];
  window.poseRenderer.regions(boxes.map(box => box.checked));
}

function chooseDisplay(preset) {
  display = preset;
  for (const button of get("displays").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.display === preset));
  }
  if (preset) window.poseRenderer.display(preset);
  if (mode === "pose") queuePose();
}

async function json(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const detail = await response.json().catch(() => null);
    throw new Error(detail?.error || `Pose Studio request failed (${response.status}).`);
  }
  return response.json();
}

function status(message, error = false) {
  get("status").textContent = message;
  get("status").dataset.error = String(error);
}

function clip(name) {
  if (!clips.has(name)) {
    clips.set(name, json(`/api/${name}`).catch((error) => {
      clips.delete(name);
      throw error;
    }));
  }
  return clips.get(name);
}

async function show(next, force = false) {
  if (!force && ready && next === mode && next !== "playback") return;
  const selected = ++generation;
  mode = next;
  ready = false;
  window.poseRenderer.pause();
  get("playbackPanel").hidden = mode !== "playback";
  get("posePanel").hidden = mode !== "pose";
  get("neutral").hidden = mode !== "stream";
  get("streamMode").setAttribute("aria-pressed", String(mode === "stream"));
  get("playbackMode").setAttribute("aria-pressed", String(mode === "playback"));
  get("poseMode").setAttribute("aria-pressed", String(mode === "pose"));
  status("Loading motion");
  try {
    const scene = await clip(mode === "playback" ? get("clip").value : "body");
    if (generation !== selected) return;
    const recordedArm = mode === "playback" && ["arm", "arm-raw", "full"].includes(get("clip").value);
    // Pre-baked replays can also carry the retired head and neck binding.
    const upper = mode !== "playback" || get("clip").value === "body" || scene.jointClip;
    activeBodyScene = upper ? scene : null;
    const surface = upper ? selectedSurface(scene) : null;
    nameSurface(surface);
    const retired = !scene.skin?.sleeve && scene.skin?.profile !== "makehuman-male-v1" &&
      scene.skin?.tracks.some(track => ["skin/neck", "skin/head"].includes(track));
    let installed = scene;
    if (scene.skin?.sleeve) {
      const skin = AnatomyGeometry.replaySkin(scene.skin, scene.tracks, scene.times.length);
      StudioInspection.validate(scene.inspection, scene.times, skin.sleeve);
      installed = {...scene, skin};
    } else if (surface || retired) installed = {...scene, skin:surface};
    window.poseRenderer.install(installed, recordedArm);
    get("displayGroup").hidden = !upper && !scene.skin?.sleeve;
    if (scene.skin?.sleeve) {
      get("maleSkin").hidden = get("alignment").hidden = false;
      get("maleSkin").textContent = "Arm skin";
      get("maleSkin").title = "Skin registered to this sleeve";
      for (const button of get("displays").querySelectorAll("button"))
        button.setAttribute("aria-pressed", String(button.dataset.display === "skin"));
    }
    get("source").textContent = mode === "stream" ? "Streamed · UDP " + configuration.streamPort :
      mode === "pose" ? "Manual pose" : get("clip").selectedOptions[0].textContent;
    get("displays").hidden = get("displayGroup").hidden;
    if (upper) chooseDisplay(!surface && ["skin", "alignment"].includes(display) ? "muscles" : display);
    get("regions").hidden = !upper || scene.model !== "myofullbody";
    if (!get("regions").hidden) showRegions();
    ready = true;
    if (mode === "stream") {
      get("view").value = "dorsal";
      get("view").dispatchEvent(new Event("change"));
      get("description").textContent = `UDP ${configuration.streamPort} · Send calibrated body and hand landmarks. Face forward with shoulders and hips or ears visible, then set neutral.`;
      followStream(selected);
    } else if (mode === "pose") {
      get("description").textContent = "Live MyoSim joint poses. Edit either arm using angles in degrees.";
      queuePose();
    } else if (recordedArm) {
      window.poseRenderer.play();
    }
  } catch (error) {
    if (generation === selected) status(error.message, true);
  }
}

let resetNeutral = false;
async function followStream(selected) {
  let revision, previousLayers;
  while (selected === generation) {
    const start = performance.now();
    const reset = resetNeutral;
    resetNeutral = false;
    try {
      const layers = window.poseRenderer.visibleAnatomy();
      const key = JSON.stringify(layers);
      const since = key === previousLayers && !reset ? revision : undefined;
      const frame = await json("/api/pose", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({stream: true, reset, layers, since}),
      });
      if (selected !== generation) return;
      if (frame.streamPort !== configuration.streamPort) {
        connectionState(frame.streamPort);
        get("source").textContent = "Streamed · UDP " + frame.streamPort;
        get("description").textContent = "Match the sender’s UDP port and set neutral while facing forward.";
      }
      if (frame.poses) {
        window.poseRenderer.pose(frame);
        revision = frame.revision;
        previousLayers = key;
      }
      if (get("status").textContent !== frame.status) status(frame.status);
      const interval = /^(Waiting|Stream paused)/.test(frame.status) ? 150 : 33;
      await new Promise(resolve => setTimeout(resolve, Math.max(0, interval - (performance.now() - start))));
    } catch (error) {
      if (selected === generation && error.message.startsWith("Stream disconnected")) {
        connectionState(null);
        await show("pose");
        return;
      }
      if (selected === generation) status(error.message, true);
      await new Promise(resolve => setTimeout(resolve, 1000));
    }
  }
}

async function queuePose() {
  dirty = true;
  if (!ready || mode !== "pose" || sending) return;
  sending = true;
  try {
    while (dirty && ready && mode === "pose") {
      const selected = generation;
      dirty = false;
      const frame = await json("/api/pose", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({angles: poses, layers: window.poseRenderer.visibleAnatomy()}),
      });
      if (generation === selected) {
        window.poseRenderer.pose(frame);
        status("Live · MyoSim kinematics");
      }
    }
  } catch (error) {
    status(error.message, true);
  } finally {
    sending = false;
  }
}

function populateControls() {
  controls.replaceChildren();
  for (const [index, group] of configuration.sides[get("side").value].entries()) {
    const panel = document.createElement("details");
    panel.open = index < 3;
    const summary = document.createElement("summary");
    summary.textContent = group.label;
    panel.append(summary);
    for (const joint of group.joints) {
      const label = document.createElement("label");
      const output = document.createElement("output");
      const input = document.createElement("input");
      input.type = "range";
      input.min = joint.min;
      input.max = joint.max;
      input.step = 0.1;
      input.value = poses[joint.name];
      input.id = joint.name;
      input.setAttribute("aria-label", `${group.label}: ${joint.label}`);
      output.htmlFor = joint.name;
      output.textContent = `${Number(poses[joint.name]).toFixed(1)}°`;
      input.addEventListener("input", () => {
        poses[joint.name] = input.valueAsNumber;
        output.textContent = `${input.valueAsNumber.toFixed(1)}°`;
        queuePose();
      });
      label.append(joint.label, output, input);
      panel.append(label);
    }
    controls.append(panel);
  }
}

function resetPose() {
  for (const side of Object.values(configuration.sides)) {
    for (const group of side) {
      for (const joint of group.joints) poses[joint.name] = joint.rest;
    }
  }
  populateControls();
  if (mode === "pose") queuePose();
}

async function initialize() {
  if (!window.poseRenderer) return;
  configuration = await json("/api/controls");
  get("avatarProfile").value = configuration.avatar || "male";
  if (configuration.hand) {
    get("clip").querySelector('[value="hand"]').hidden = false;
    get("clip").value = "hand";
  }
  if (configuration.arm) {
    for (const name of ["arm", "arm-raw"]) get("clip").querySelector(`[value="${name}"]`).hidden = false;
    get("clip").value = "arm";
    document.title = "Arm replay · MyoSim Pose Studio";
  }
  if (configuration.full) {
    get("clip").querySelector('[value="full"]').hidden = false;
    get("clip").value = "full";
    document.title = "Full replay · MyoSim Pose Studio";
  }
  resetPose();
  setupSettings();
  await setupAvatars();
  get("playbackMode").onclick = () => show("playback");
  get("poseMode").onclick = () => show("pose");
  get("clip").onchange = () => show("playback");
  get("side").onchange = populateControls;
  get("resetPose").onclick = resetPose;
  for (const button of get("displays").querySelectorAll("button")) {
    button.onclick = () => chooseDisplay(button.dataset.display);
  }
  get("layers").addEventListener("change", () => {
    if (!get("displays").hidden) chooseDisplay(null);
  });
  get("skinControls").addEventListener("change", () => { if (mode === "pose") queuePose(); });
  get("streamMode").hidden = !configuration.streamPort;
  get("streamMode").onclick = () => show("stream");
  get("neutral").onclick = () => { resetNeutral = true; };
  get("regions").onchange = showRegions;
  await show(configuration.streamPort && !configuration.full && !configuration.arm && !configuration.hand ? "stream" : "playback");
  if (configuration.connectionError || configuration.library.error) dashboardPage(true);
  if (get("rigResult").dataset.error === "true") {
    dashboardPage(true);
    get("rigChoice").closest("details").open = true;
  }
}

initialize().catch((error) => status(error.message, true));
