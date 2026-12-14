"use strict";

window.addEventListener("error", event => {
  const message = document.getElementById("status");
  if (message && event.message) {
    message.dataset.error = "true";
    message.textContent = event.message + " (" + event.filename.split("/").pop() + " line " + event.lineno + ")";
  }
});

function dashboardPage(settings) {
  get("settingsTab").setAttribute("aria-pressed", String(settings));
  get("liveTab").setAttribute("aria-pressed", String(!settings));
  get("settingsPage").hidden = !settings;
  get("livePage").hidden = settings;
}

function feedback(id, message, error = false) {
  get(id).textContent = message;
  get(id).dataset.error = String(error);
}

function connectionState(port) {
  configuration.streamPort = port;
  get("endpoint").textContent = port ? "Listening on 127.0.0.1 · UDP " + port : "UDP listener off";
  if (port) get("port").value = port;
  get("disconnect").disabled = !port;
  get("applyPort").textContent = port ? "Apply port" : "Connect";
  get("streamMode").hidden = !port;
}

async function changeConnection(port) {
  get("applyPort").disabled = get("disconnect").disabled = true;
  try {
    const result = await json("/api/connection", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({streamPort: port}),
    });
    connectionState(result.streamPort);
    feedback("connectionResult", port ? "Listener ready. Select Streamed to follow incoming landmarks." : "Disconnected.");
    if (mode === "stream") {
      if (!port) await show("pose");
      else {
        get("source").textContent = "Streamed · UDP " + port;
        get("description").textContent = "Send calibrated body and hand landmarks, then set neutral.";
      }
    } else if (port) await show("stream");
  } catch (error) {
    feedback("connectionResult", error.message, true);
  } finally {
    get("applyPort").disabled = false;
    get("disconnect").disabled = !configuration.streamPort;
  }
}

async function readScene(file) {
  const limit = 128 * 1024 * 1024;
  if (file.size > limit) throw Error("Scene exceeds 128 MiB.");
  let stream = file.stream();
  if (/\.json\.gz$/i.test(file.name)) stream = stream.pipeThrough(new DecompressionStream("gzip"));
  const reader = stream.getReader(), chunks = [];
  let size = 0;
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    if ((size += value.byteLength) > limit) {
      await reader.cancel();
      throw Error("Expanded scene exceeds 128 MiB.");
    }
    chunks.push(value);
  }
  const raw = JSON.parse(await new Blob(chunks).text());
  // Only load declarative replay data. Never execute an exported script.
  raw.paths ??= [];
  if (!Array.isArray(raw.paths) || raw.paths.length > 4096 || raw.parts?.length > 4096)
    throw Error("Invalid or oversized scene.");
  ReplayScene.decode(raw);
  delete raw.jointClip;
  if (raw.skin?.sleeve) {
    AnatomyGeometry.replaySkin(raw.skin, raw.tracks, raw.times.length);
    StudioInspection.validate(raw.inspection, raw.times, raw.skin.sleeve);
    delete raw.skin.alternate;
  } else if (raw.skin?.profile !== "makehuman-male-v1") {
    delete raw.skin;
  } else {
    const skin = AnatomyGeometry.decodeSkin(raw.skin);
    if (!skin.tracks.every(name => Object.hasOwn(raw.tracks, name)) ||
        skin.material?.length !== skin.positions.length || skin.regions?.length !== skin.positions.length / 3)
      throw Error("Missing avatar tracks or surface data.");
    delete raw.skin.alternate;
  }
  for (const path of raw.paths) {
    if (path.muscle && (!Array.isArray(path.profile) || path.profile.length !== 5 ||
        !path.profile.every(Number.isFinite))) throw Error("Invalid muscle profile.");
    if (!["humerus_r", "humerus_l", "waist"].includes(path.contour)) delete path.contour;
  }
  return raw;
}

async function importClip(model, example = false, session = false) {
  const input = get(session ? "sessionFile" : model ? "stl" : "movement");
  const result = session ? "sessionResult" : model ? "modelResult" : "movementResult";
  const file = example ? {name:"Example elbow bends.csv"} : input.files[0];
  if (!file) return feedback(result, "Choose a file first.", true);
  get("openSession").disabled = get("standalone").disabled = get("importMovement").disabled = get("tryExample").disabled = true;
  feedback(result, "Preparing " + file.name + "…");
  try {
    let scene;
    if (model) {
      if (file.size > 32 * 1024 * 1024) throw Error("STL limit is 32 MiB.");
      const vertices = ReplayScene.stl(await file.arrayBuffer(), Number(get("units").value));
      scene = {version: 1, times: [0], vertices: Array.from(vertices), paths: [], tracks: {},
        description: "Static mesh · " + file.name,
        parts: [{id:"mesh", layer:"Custom model", start:0, count:vertices.length / 6, color:[.68,.78,.88]}]};
    } else if (/\.csv$/i.test(file.name)) {
      if (file.size > 262144) throw Error("CSV limit is 256 KiB.");
      const body = example ? await (await fetch("/example.csv")).text() : await file.text();
      scene = await json("/api/movement", {method:"POST", body});
      scene.jointClip = true;
    } else if (/\.json(\.gz)?$/i.test(file.name)) {
      scene = await readScene(file);
    } else throw Error("Select a .csv, .json or .json.gz file.");

    const key = model ? "local-model" : session ? "local-session" : "local-motion";
    const select = get("clip");
    let option = select.querySelector('[value="' + key + '"]');
    if (!option) {
      option = new Option(file.name, key);
      select.add(option);
    }
    option.textContent = file.name;
    clips.set(key, Promise.resolve(scene));
    select.value = key;
    await show("playback");
    if (!ready) throw Error(get("status").textContent);
    input.value = "";
    feedback(result, "Loaded " + file.name);
    dashboardPage(false);
    get("livePage").scrollTop = 0;
  } catch (error) {
    input.value = "";
    feedback(result, ["NotFoundError", "NotReadableError"].includes(error.name)
      ? "Cannot read the file. Choose a local copy and try again." : error.message, true);
  } finally {
    get("openSession").disabled = get("standalone").disabled = get("importMovement").disabled = get("tryExample").disabled = false;
  }
}

function setupSettings() {
  get("openSession").onclick = () => get("sessionFile").click();
  get("sessionFile").onchange = () => importClip(false, false, true);
  get("settingsTab").onclick = () => dashboardPage(true);
  get("liveTab").onclick = () => dashboardPage(false);
  get("port").value = configuration.lastPort;
  connectionState(configuration.streamPort);
  const problem = configuration.connectionError || configuration.library.error;
  if (problem) feedback("connectionResult", problem, true);
  get("connection").onsubmit = event => {
    event.preventDefault();
    changeConnection(get("port").valueAsNumber);
  };
  get("disconnect").onclick = () => changeConnection(null);
  get("standalone").onclick = () => importClip(true);
  get("importMovement").onclick = () => importClip(false);
  get("tryExample").onclick = () => importClip(false, true);
  get("clearStl").addEventListener("click", () => feedback("modelResult", "Attachments cleared."));
  get("jointList").textContent = Object.values(configuration.sides).flatMap(groups =>
    groups.flatMap(group => group.joints.map(joint =>
      joint.name + "  (" + Math.ceil(joint.min) + "° to " + Math.floor(joint.max) + "°)"))).join("\n");
}
