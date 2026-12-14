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

async function json(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(`Pose Studio request failed (${response.status}).`);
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

async function show(next) {
  const selected = ++generation;
  mode = next;
  ready = false;
  window.poseRenderer.pause();
  get("playbackPanel").hidden = mode !== "playback";
  get("posePanel").hidden = mode !== "pose";
  get("playbackMode").setAttribute("aria-pressed", String(mode === "playback"));
  get("poseMode").setAttribute("aria-pressed", String(mode === "pose"));
  status("Loading motion");
  try {
    const scene = await clip(mode === "pose" ? "body" : get("clip").value);
    if (generation !== selected) return;
    const recordedArm = mode === "playback" && ["arm", "arm-raw", "full"].includes(get("clip").value);
    window.poseRenderer.install(scene, recordedArm);
    ready = true;
    if (mode === "pose") {
      get("description").textContent = "Live MyoSim joint poses. Edit either arm using angles in degrees.";
      queuePose();
    } else if (recordedArm) {
      window.poseRenderer.play();
    }
  } catch (error) {
    if (generation === selected) status(error.message, true);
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
  get("playbackMode").onclick = () => show("playback");
  get("poseMode").onclick = () => show("pose");
  get("clip").onchange = () => show("playback");
  get("side").onchange = populateControls;
  get("resetPose").onclick = resetPose;
  get("layers").addEventListener("change", () => { if (mode === "pose") queuePose(); });
  get("skinControls").addEventListener("change", () => { if (mode === "pose") queuePose(); });
  await show("playback");
}

initialize().catch((error) => status(error.message, true));
