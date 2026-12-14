"use strict";

// Cache decoded skins in this window. Only load the selected library entry.
const avatarLibrary = new Map();
let activeBodyScene = null;

async function buildAtlas(raw) {
  const tiles = Math.ceil(Math.sqrt(raw.materials.length));
  const size = Object.keys(raw.images).length ? Math.floor(2048 / tiles) : 8;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size * tiles;
  const ctx = canvas.getContext("2d");
  for (const [i, material] of raw.materials.entries()) {
    const x = (i % tiles) * size, y = Math.floor(i / tiles) * size;
    const rgb = material.color.slice(0, 3).map(c => Math.round(255 * c ** (1 / 2.2)));
    ctx.fillStyle = "rgb(" + rgb.join(",") + ")";
    ctx.fillRect(x, y, size, size);
    if (material.image == null) continue;
    const bytes = Uint8Array.from(atob(raw.images[material.image]), c => c.charCodeAt(0));
    const image = await createImageBitmap(new Blob([bytes]), {resizeWidth:size, resizeHeight:size});
    ctx.globalCompositeOperation = "multiply";
    ctx.drawImage(image, x, y, size, size);
    ctx.globalCompositeOperation = "destination-in";
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, size, size);
    ctx.clip();
    ctx.drawImage(image, x, y, size, size);
    ctx.restore();
    ctx.globalCompositeOperation = "source-over";
    image.close();
  }
  delete raw.images;
  return {tiles, canvas};
}

function selectedSurface(scene) {
  const custom = avatarLibrary.get(get("rigChoice").value);
  if (custom && (mode !== "playback" || custom.tracks.every(name => Object.hasOwn(scene.tracks, name))))
    return custom;
  return scene.skin?.profile === "makehuman-male-v1" ? scene.skin : null;
}

function nameSurface(surface) {
  get("maleSkin").textContent = surface?.atlas ? "Skin · Imported" : "Skin · Male";
  get("maleSkin").title = surface?.atlas ? get("rigChoice").selectedOptions[0].textContent : "Studio male";
  get("maleSkin").hidden = get("alignment").hidden = !surface;
}

async function selectRig() {
  const select = get("rigChoice");
  const custom = avatarLibrary.get(select.value);
  get("removeRig").disabled = !custom;
  const scene = ready && activeBodyScene;
  const skin = scene && selectedSurface(scene);
  if (scene && skin && !get("skinControls").hidden && (!custom || skin === custom)) {
    window.poseRenderer.switchSkin(skin);
    nameSurface(skin);
    chooseDisplay(display === "alignment" ? "alignment" : "skin");
  } else {
    display = "skin";
    await show(configuration.streamPort ? "stream" : "pose", true);
  }
  if (!ready) throw Error(get("status").textContent);
  feedback("rigResult", custom ? "Active · " + select.selectedOptions[0].textContent +
    " · Full body, head, wrists and 10 fingers" : "Studio default restored.");
}

function libraryAction(action, id) {
  return json("/api/library", {method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify({action, id})});
}

async function prepareRig(key, raw) {
  raw.atlas = await buildAtlas(raw);
  AnatomyGeometry.decodeSkin(raw);
  avatarLibrary.set(key, raw);
}

async function setupAvatars() {
  const select = get("rigChoice"), file = get("rigFile"), button = get("importRig");
  const remove = get("removeRig");
  const saved = configuration.library;
  let current = "default";
  const error = e => feedback("rigResult", e.message, true);
  function busy(value) {
    button.disabled = select.disabled = file.disabled = value;
    remove.disabled = value || select.value === "default";
  }
  function addEntry({id, name}) {
    if ([...select.options].some(option => option.value === id)) return;
    const duplicate = [...select.options].some(option => option.textContent === name);
    select.add(new Option(duplicate ? name + " · " + id.slice(0, 6) : name, id));
  }
  async function activate(key, startup = false) {
    busy(true);
    select.value = key;
    try {
      if (key !== "default" && !avatarLibrary.has(key)) {
        feedback("rigResult", "Loading " + select.selectedOptions[0].textContent + "…");
        await prepareRig(key, await libraryAction("load", key));
      }
      if (!startup) {
        await selectRig();
        await libraryAction("select", key);
      } else if (key !== "default") {
        feedback("rigResult", "Restored " + select.selectedOptions[0].textContent);
      }
      current = key;
    } catch (e) {
      select.value = current;
      if (ready && !startup) await selectRig().catch(error);
      error(e);
    } finally {
      busy(false);
    }
  }
  saved.avatars.forEach(addEntry);
  select.onchange = () => activate(select.value);
  remove.onclick = async () => {
    busy(true);
    try {
      await libraryAction("remove", current);
      avatarLibrary.delete(current);
      select.selectedOptions[0].remove();
      select.value = current = "default";
      await selectRig();
    } catch (e) {
      error(e);
    } finally {
      busy(false);
    }
  };
  button.onclick = async () => {
    const source = file.files[0];
    if (!source) return feedback("rigResult", "Choose a rigged GLB or VRM first.", true);
    if (source.size > 64 * 1024 * 1024) return feedback("rigResult", "Avatar limit is 64 MiB.", true);
    busy(true);
    feedback("rigResult", "Checking joints and fitting " + source.name + "…");
    try {
      const raw = await json("/api/avatar", {method:"POST", body:await source.arrayBuffer(),
        headers:{"X-Avatar-Name":encodeURIComponent(source.name)}});
      await prepareRig(raw.entry.id, raw);
      addEntry(raw.entry);
      file.value = "";
      await activate(raw.entry.id);
    } catch (e) {
      error(e);
    } finally {
      busy(false);
    }
  };
  await activate(saved.selected, true);
}
