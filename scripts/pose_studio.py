"""Serve the MyoSim replay and interactive upper-body poses on loopback."""

import argparse
import base64
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from threading import Lock

import mujoco as mj
import myo_sim
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from anatomy_scene import POSE_DURATION_S, SAMPLE_STEP_S, VIEWER, capture_scene, encode_scene, load_exo_helpers
from anatomy_skin import DEFAULT_AVATAR
from anatomy_viewer import MODELS, apply_joint_couplings, demo_pose
from emg2hand.hand_geometry import estimate_segment_lengths
from emg2hand.live_pose_models import palm_frame
from emg2hand.optical_arm import torso_alignment
from live_myohand import HAND_EDGES, Tracking


UI = Path(__file__).with_name("pose_studio_ui")
CAMERA = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
JOINT_GROUPS = (
    ("Shoulder", (("elv_angle", "Elevation plane"), ("shoulder_elv", "Elevation"),
                  ("shoulder_rot", "Axial rotation"))),
    ("Elbow and forearm", (("elbow_flexion", "Elbow bend"), ("pro_sup", "Forearm rotation"))),
    ("Wrist", (("flexion", "Flexion and extension"), ("deviation", "Radial and ulnar deviation"))),
    ("Thumb", (("cmc_flexion", "CMC flexion"), ("cmc_abduction", "CMC abduction"),
               ("mp_flexion", "MCP flexion"), ("ip_flexion", "IP flexion"))),
    *((digit, ((f"mcp{i}_flexion", "MCP flexion"), (f"mcp{i}_abduction", "MCP abduction"),
               (f"pm{i}_flexion", "PIP flexion"), (f"md{i}_flexion", "DIP flexion")))
      for i, digit in enumerate(("Index", "Middle", "Ring", "Pinky"), 2)),
)


def load_upper_replay(path):
    match = re.fullmatch(r'const myoHandDemo = "([A-Za-z0-9+/=]+)";\s*', path.read_text(encoding="utf-8"))
    if match is None:
        raise ValueError("Expected a generated upper-body replay payload")
    packed = base64.b64decode(match[1], validate=True)
    return packed, json.loads(gzip.decompress(packed))


def upper_body_scene(skin_path, avatar_profile="male"):
    model, data = myo_sim.load(MODELS["upper"])
    times = np.linspace(0., POSE_DURATION_S, round(POSE_DURATION_S / SAMPLE_STEP_S) + 1)
    return capture_scene(
        model, data, times, lambda _i, t: demo_pose(model, data, t),
        description="Simulated upper-body motion with MyoSim joint angles.",
        camera=CAMERA, studio_layers=True, skin_path=skin_path, avatar_profile=avatar_profile,
    )


def recorded_hand(path, trial, skin_path=None):
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["trial_id"].astype(str)
        keep = ids == trial
        calibration = ((archive["gesture"] == "hand_open") & (archive["orientation"] == "neutral")
                       & ~keep & archive["landmark_valid"].all(axis=1))
        recorded = archive["landmarks"][keep]
        times = archive["time"][keep]
        valid = archive["landmark_valid"][keep]
        neutral = archive["landmarks"][calibration]
        if len(times) < 20 or not valid.all() or not np.isfinite(recorded).all():
            raise ValueError("Choose a recorded hand trial with complete 3D landmarks")
        gesture = str(archive["gesture"][keep][0]).replace("_", " ")
    times = times - times[0]
    step = np.median(np.diff(times))
    if (not np.isfinite(times).all() or step <= 0 or 4 >= .5 / step
            or np.any(np.abs(np.diff(times) - step) > 2e-5)):
        raise ValueError("Hand playback needs a uniformly spaced recording for its low-pass filter")
    filtered = sosfiltfilt(butter(2, 4, fs=1 / step, output="sos"), recorded, axis=0)
    tracker = Tracking(None, palm_orientation=True, finger_segment_lengths_m=estimate_segment_lengths(neutral))
    tracker.update(None, neutral[len(neutral) // 2], None)
    tracker.reset_landmark_fit()
    poses, overlays = [], []
    for raw, smooth in zip(recorded, filtered, strict=True):
        tracker.update(None, smooth, None)
        tracker.advance()
        poses.append(tracker.data.qpos.copy())
        overlays.append(tracker.comparison_hand(raw))
    overlays = np.array(overlays)
    paths = {f"Observed {a}-{b}": overlays[:, [a, b]] for a, b in HAND_EDGES}
    model, data = tracker.model, tracker.data
    arm = model.body("humerus_r").id
    arm_bodies = {arm}
    for i in range(arm + 1, model.nbody):
        if model.body_parentid[i] in arm_bodies:
            arm_bodies.add(i)

    def apply_frame(i, _time):
        data.qpos[:] = poses[i]
        mj.mj_forward(model, data)

    return encode_scene(capture_scene(
        model, data, times, apply_frame,
        description=f"Recorded {gesture}, trial {trial}. Calibrated right hand, 4 Hz offline low-pass, measured overlay.",
        camera=CAMERA, studio_layers=True, skin_path=skin_path,
        overlay=paths, include_mesh=lambda geom: model.geom_bodyid[geom] in arm_bodies,
    ))


def load_arm_recording(path):
    """Read one uninterrupted clip in calibrated rig metres and capture seconds."""
    with np.load(path, allow_pickle=False) as archive:
        times = archive["time_s"].astype(float)
        body = archive["body_landmarks_m"].astype(float)
        hand = archive["hand_landmarks_m"].astype(float)
        label = str(archive["label"].item())
    if (times.ndim != 1 or len(times) < 20 or body.shape != (len(times), 33, 3)
            or hand.shape != (len(times), 21, 3) or not np.isfinite(times).all()
            or not np.isfinite(hand).all() or not np.isfinite(body[:, [11, 12, 14]]).all()):
        raise ValueError("Arm playback needs synchronized 3D shoulders, right elbow, wrist, and fingers")
    # Use the hand reconstruction's wrist for the shared forearm/hand endpoint.
    body[:, 16] = hand[:, 0]
    # Use the same torso anchors on every frame. A changing set can snap the torso basis.
    available_hips = np.isfinite(body[:, 23:25]).all(axis=(0, 2))
    if not available_hips.any():
        raise ValueError("Arm playback needs at least one continuously observed hip for torso alignment")
    body[:, np.arange(23, 25)[~available_hips]] = np.nan
    times -= times[0]
    intervals = np.diff(times)
    if (intervals <= 0).any() or not np.allclose(intervals, np.median(intervals), rtol=.05, atol=1e-5):
        raise ValueError("Arm playback needs evenly spaced source frames with no dropped intervals")
    return times, body, hand, label


def recorded_arm(recording, cutoff_hz=None, skin_path=None, sleeve=None, avatar_profile="male"):
    times, body, hand, label = recording
    raw_body, raw_hand = body, hand
    if cutoff_hz is not None:
        step = np.median(np.diff(times))
        if not 0 < cutoff_hz < .5 / step:
            raise ValueError("Arm filter cutoff must be below the capture Nyquist frequency")
        sos = butter(2, cutoff_hz, fs=1 / step, output="sos")
        body = sosfiltfilt(sos, body, axis=0)
        hand = sosfiltfilt(sos, hand, axis=0)

    tracker = Tracking(None, "myoarm")
    model, data = tracker.model, tracker.data
    # The model's palm and wrist share one anatomical frame. Fit the observed
    # orientation in that frame without assuming frame zero has a neutral wrist.
    wrist_in_palm = Rotation.from_matrix(tracker.model_palm.T) * tracker.reference_wrist
    solved, shoulders, arms, fingers = [], [], [], []
    counts = dict(shoulder_elbow=0, palm=0, five_digits=0)
    for body_frame, hand_frame, raw_arm, raw_digits in zip(body, hand, raw_body, raw_hand, strict=True):
        alignment = torso_alignment(body_frame)
        if alignment is None:
            raise ValueError("Arm playback cannot determine the torso frame")
        origin = body_frame[12]
        # Express both streams in the same torso-relative frame. No separate
        # translation or rotation is applied to the wrist and finger landmarks.
        local_body = (body_frame - origin) @ alignment.T
        local_hand = (hand_frame - origin) @ alignment.T
        status = tracker.update(None, local_hand, None, local_body)
        _, measured_palm = palm_frame(local_hand)
        wrist = tracker.fit_wrist_orientation(Rotation.from_matrix(measured_palm) * wrist_in_palm)
        tracker.pose_model.apply_couplings(tracker.target)
        tracker.advance()
        counts["shoulder_elbow"] += "shoulder + elbow" in status
        counts["palm"] += "wrist estimate" in wrist
        counts["five_digits"] += "landmark digits 5/5" in status
        solved.append(data.qpos.copy())
        anchor = data.xanchor[tracker.arm.anchors[0]].copy()
        raw_alignment = torso_alignment(raw_arm)
        if raw_alignment is None:
            raise ValueError("Tracked overlay cannot determine the torso frame")
        shoulders.append((raw_arm[[11, 12]] - raw_arm[12]) @ raw_alignment.T + anchor)
        arms.append((raw_arm[[12, 14, 16]] - raw_arm[12]) @ raw_alignment.T + anchor)
        fingers.append((raw_digits - raw_arm[12]) @ raw_alignment.T + anchor)

    if not counts["shoulder_elbow"] or not counts["five_digits"] or not counts["palm"]:
        raise ValueError("The recorded clip could not drive the full arm and hand")
    print(f"{label} | cutoff={cutoff_hz} | {len(times)} frames | fits {counts}", flush=True)
    shoulders, arms, fingers = map(np.asarray, (shoulders, arms, fingers))
    overlay = {"Observed shoulders": shoulders, "Observed arm": arms}
    overlay.update({f"Observed {a}-{b}": fingers[:, [a, b]] for a, b in HAND_EDGES})
    processing = (f"{cutoff_hz:g} Hz zero-phase low-pass"
                  if cutoff_hz is not None else "Raw optical input, no added temporal filter")

    def apply_frame(frame, _time):
        data.qpos[:] = solved[frame]
        mj.mj_forward(model, data)

    return encode_scene(capture_scene(
        model, data, times, apply_frame, description=(
            f"{label} · {processing}. Cyan shows the raw landmarks aligned at the right shoulder."),
        camera=CAMERA, studio_layers=True, skin_path=skin_path, overlay=overlay, sleeve=sleeve,
        avatar_profile=avatar_profile,
    ))


class LiveUpperBody:
    def __init__(self, scene):
        self.model, self.data = myo_sim.load(MODELS["upper"])
        self.exo = load_exo_helpers()
        self.lock = Lock()
        demo_pose(self.model, self.data, 0.)
        self.rest = self.data.qpos.copy()
        self.geoms = {part["track"]: self.model.geom(part["id"]).id for part in scene["parts"]}
        self.skin = {track: self.model.body(track.split("/", 1)[1]).id
                     for track in scene.get("skin", {}).get("tracks", ())}
        self.tendons = {path["id"]: (self.model.tendon(path["id"]).id, path["count"],
                                     {path["layer"], path.get("muscle")})
                        for path in scene["paths"]}
        self.addresses = {}
        self.controls = self._controls()

    def _controls(self):
        result = {}
        model = self.model
        for side in ("r", "l"):
            groups = []
            for group, joints in JOINT_GROUPS:
                values = []
                for base, label in joints:
                    name = f"{base}_{side}"
                    joint = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)
                    if joint < 0 and side == "r":
                        name = base
                        joint = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)
                    if joint < 0 or not model.jnt_limited[joint] or model.jnt_type[joint] != mj.mjtJoint.mjJNT_HINGE:
                        raise ValueError(f"MyoSim is missing bounded hinge joint {name}")
                    address = model.jnt_qposadr[joint]
                    lo, hi = model.jnt_range[joint]
                    self.addresses[name] = (address, lo, hi)
                    values.append(dict(name=name, label=label, min=float(np.rad2deg(lo)),
                                       max=float(np.rad2deg(hi)), rest=float(np.rad2deg(self.rest[address]))))
                groups.append(dict(label=group, joints=values))
            result[side] = groups
        return result

    def pose(self, angles, visible_layers):
        if not isinstance(angles, dict) or not isinstance(visible_layers, list):
            raise ValueError("Expected a named angle map and a list of visible tendon layers")
        if any(not isinstance(layer, str) for layer in visible_layers):
            raise ValueError("Anatomy layers must be names")
        visible_layers = set(visible_layers)
        with self.lock:
            qpos = self.data.qpos
            qpos[:] = self.rest
            for name, value in angles.items():
                if name not in self.addresses or type(value) not in (int, float) or not np.isfinite(value):
                    raise ValueError(f"Invalid angle for joint {name}")
                address, lo, hi = self.addresses[name]
                qpos[address] = np.clip(np.deg2rad(value), lo, hi)
            apply_joint_couplings(self.model, qpos)
            mj.mj_forward(self.model, self.data)
            transforms = {name: self.exo.pose(self.data.geom_xpos[i] * 1000, self.data.geom_xmat[i]).tolist()
                          for name, i in self.geoms.items()}
            if "Avatar skin" in visible_layers:
                transforms.update({name: self.exo.pose(self.data.xpos[i] * 1000, self.data.xmat[i]).tolist()
                                   for name, i in self.skin.items()})
            paths = {name: self.exo.line_points(self.data, i, count).ravel().tolist()
                     for name, (i, count, layers) in self.tendons.items()
                     if layers & visible_layers and self.data.ten_wrapnum[i] >= 2}
        return dict(poses=transforms, paths=paths)


def renderer_with_studio_hooks():
    renderer = (VIEWER / "viewer.js").read_text(encoding="utf-8")
    edits = (
        ('    uniform mat4 pose;', '    layout(location=2) in vec3 surfaceColor;\n'
         '    out vec3 electrodeColor;\n    uniform mat4 pose;'),
        ('      n = camera * mat3(pose) * normal;', '      n = camera * mat3(pose) * normal;\n'
         '      electrodeColor = surfaceColor;'),
        ('    uniform vec3 color;', '    uniform vec3 color;\n    uniform bool colored;\n    in vec3 electrodeColor;'),
        ('      pixel = vec4(color * light, opacity);', '      pixel = vec4((colored ? electrodeColor : color) * light, opacity);'),
        ('"opacity", "lines"]', '"opacity", "lines", "colored"]'),
        ('const poses = new Map();', 'if (livePose) return livePose.poses;\n    const poses = new Map();'),
        ('checkbox.checked = !hiddenByDefault.has(name);',
         'checkbox.checked = !hiddenByDefault.has(name) && !isOptionalAnatomy(name);'),
        ('for (const part of [...scene.parts, ...added]) {\n      const opacity = opacityOf(part.layer);',
         'for (const part of [...scene.parts, ...added, ...anatomyParts(frame, poses)]) {\n'
         '      if (part.skin) { skinPass = part; continue; }\n'
         '      const opacity = opacityOf(part.layer);'),
        ('    if (Number.isFinite(lo[0])) {',
         '    for (const part of anatomyParts(bracket(scene.times, time), poses)) {\n'
         '      for (const corner of part.bounds) include(corner);\n    }\n'
         '    if (Number.isFinite(lo[0])) {'),
        ('    const opaque = [], transparent = [];', '    const opaque = [], transparent = [];\n    let skinPass;'),
        ('    if (playing) requestDraw();', '    if (skinPass) drawSkinOverlay(skinPass);\n'
         '    if (sleeveVisible()) drawSleeve(frame);\n    motionStatus(frame);\n    if (playing) requestDraw();'),
        ('const [lo, hi, t] = frame;',
         'const points = AnatomyGeometry.pathPoints(path, frame, livePose);\n      if (!points) continue;'),
        ('const a = path.values[(lo * path.count + i) * 3 + k];',
         'pathVertices[i * 6 + k] = points[i * 3 + k];'),
        ('const b = path.values[(hi * path.count + i) * 3 + k];',
         ''),
        ('        pathVertices[i * 6 + k] = a + t * (b - a);', ''),
    )
    for before, after in edits:
        if renderer.count(before) != 1:
            raise ValueError("The sibling Exo viewer changed its renderer interface")
        renderer = renderer.replace(before, after)
    marker = '  async function openDemo() {'
    if renderer.count(marker) != 1:
        raise ValueError("Could not find the Exo viewer startup")
    return renderer[:renderer.index(marker)] + """
  let livePose = null;
  let skin = null;
  let avatarForms = new Map();
  let sleeve = null;
  let quality = null;
  let muscleGroups = new Map();
  const sleeveBuffer = gl.createBuffer();
  const anatomyBuffers = new Map();
  const layerPreferences = new Map();
  const isOptionalAnatomy = name => name === AnatomyGeometry.skinLayer ||
    name.endsWith("muscle volumes") || name.endsWith("tendon paths");

  function anatomyPart(name, color, vertices, used, key = name) {
    if (!used) return null;
    if (!anatomyBuffers.has(key)) anatomyBuffers.set(key, gl.createBuffer());
    const target = anatomyBuffers.get(key);
    gl.bindBuffer(gl.ARRAY_BUFFER, target);
    gl.bufferData(gl.ARRAY_BUFFER, vertices.subarray(0, used), gl.DYNAMIC_DRAW);
    return {layer: name, buffer: target, start: 0, count: used / 6, color,
      skin: name === AnatomyGeometry.skinLayer,
      bounds: bounds(vertices, 0, used / 6)};
  }

  function drawSkinOverlay(part) {
    // Blend exactly the front skin surface over the internal layers. A skin-only
    // depth pass prevents overlapping parts of the avatar from doubling the alpha.
    bind(part.buffer);
    gl.enable(gl.CULL_FACE);
    gl.uniform1i(uniforms.lines, 0);
    gl.uniformMatrix4fv(uniforms.pose, false, identity);
    gl.uniform3fv(uniforms.color, part.color);
    const opacity = opacityOf(part.layer);
    const inspectDepth = $("skinDepth").checked;
    gl.uniform1f(uniforms.opacity, opacity);
    if (inspectDepth && opacity) {
      gl.depthMask(false);
      gl.drawArrays(gl.TRIANGLES, 0, part.count);
      gl.depthMask(true);
    }
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.colorMask(false, false, false, false);
    gl.drawArrays(gl.TRIANGLES, 0, part.count);
    gl.colorMask(true, true, true, true);
    if (opacity && !inspectDepth) {
      gl.depthMask(false);
      gl.depthFunc(gl.EQUAL);
      gl.drawArrays(gl.TRIANGLES, 0, part.count);
      gl.depthFunc(gl.LESS);
      gl.depthMask(true);
    }
    gl.disable(gl.CULL_FACE);
  }

  const sleeveVisible = () => sleeve && $("sleeveMode").value !== "none";

  function motionStatus(frame) {
    if (!quality) return;
    const [lo, hi, mix] = frame;
    const flags = quality[mix < .5 ? lo : hi];
    const missing = ["shoulder", "elbow", "wrist", "fingers"].filter((_, index) => !(flags & (1 << index)));
    const notes = [];
    if (missing.length) notes.push("Holding " + missing.join(", "));
    if ((flags & 8) && !(flags & 16)) notes.push("Partial fingers");
    if ((flags & 1) && !(flags & 32)) notes.push("Torso reference");
    if ((flags & 8) && (flags & 64)) notes.push("Some reconstructed hand points");
    const text = notes.join(" · ") || "Shoulder, elbow, wrist and fingers tracked";
    if ($("motionStatus").textContent !== text) $("motionStatus").textContent = text;
  }

  function drawSleeve(frame) {
    const vertices = AnatomyGeometry.sleeveVertices(sleeve, skin, frame, $("sleeveMode").value);
    gl.bindBuffer(gl.ARRAY_BUFFER, sleeveBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.DYNAMIC_DRAW);
    for (let i = 0; i < 3; i++) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 36, 12 * i);
    }
    gl.uniformMatrix4fv(uniforms.pose, false, identity);
    gl.uniform1i(uniforms.lines, 0);
    gl.uniform1i(uniforms.colored, 1);
    gl.uniform1f(uniforms.opacity, 1);
    gl.drawArrays(gl.TRIANGLES, 0, vertices.length / 9);
    gl.uniform1i(uniforms.colored, 0);
    gl.disableVertexAttribArray(2);
  }

  function anatomyParts(frame, poses) {
    const parts = [];
    const wantsSkin = skin && (opacityOf(AnatomyGeometry.skinLayer) || sleeveVisible());
    let armEnvelope = null;
    for (const [name, group] of muscleGroups) {
      const visible = opacityOf(name);
      const fitArm = wantsSkin && name === "Arm muscle volumes";
      if (!visible && !fitArm) continue;
      const used = {belly: 0, tendons: 0};
      for (const path of group.paths) {
        AnatomyGeometry.appendMuscle(group.vertices, group.tendons, used, path,
          AnatomyGeometry.pathPoints(path, frame, livePose));
      }
      if (fitArm) armEnvelope = group.vertices.subarray(0, used.belly);
      if (visible && used.belly) parts.push(anatomyPart(name, [.74, .265, .235], group.vertices, used.belly));
      if (visible && used.tendons) {
        parts.push(anatomyPart(name, [.87, .77, .64], group.tendons, used.tendons, name + "/attachments"));
      }
    }
    if (wantsSkin) {
      const surface = AnatomyGeometry.skinVertices(skin, poses, armEnvelope);
      if (surface) parts.push(anatomyPart(AnatomyGeometry.skinLayer, [.84, .62, .50], surface, surface.length));
    }
    return parts;
  }

  function updateSleeveControls() {
    $("sleeveControls").hidden = !sleeve;
    $("sleeveLegend").hidden = !sleeve || $("sleeveMode").value !== "rms";
    if (!sleeve) return;
    $("sleeveExtent").textContent = (sleeve.cameraFit ? "Camera-fitted backing: " : "Nominal fit: ") +
      sleeve.offsetMm + " mm from model wrist · " + sleeve.spanMm + " mm along the model forearm";
    $("sleeveLow").textContent = Math.round(sleeve.scale[0]) + " µV";
    $("sleeveHigh").textContent = Math.round(sleeve.scale[1]) + " µV";
    $("sleeveBinding").textContent = sleeve.binding;
    $("sleevePlacement").textContent = sleeve.placement;
    $("sleevePlacement").hidden = !sleeve.placement;
    const items = sleeve.regions.map((name, group) => {
      const channels = sleeve.channels.filter((_, index) => sleeve.groups[index] === group);
      const entry = document.createElement("li");
      entry.textContent = name + " · " + channels[0] + "–" + channels.at(-1);
      return entry;
    });
    $("sleeveStrips").replaceChildren(...items);
  }

  $("sleeveMode").onchange = () => { updateSleeveControls(); requestDraw(); };
  $("skinDepth").onchange = requestDraw;
  $("avatarProfile").onchange = () => {
    const form = avatarForms.get($("avatarProfile").value);
    if (form && skin) {
      skin.local = form.local;
      skin.rest = form.rest;
      requestDraw();
    }
  };
  $("focusSleeve").onclick = () => {
    if (!sleeve) return;
    const frame = bracket(scene.times, time);
    if (!AnatomyGeometry.skinVertices(skin, poseAt(frame))) return;
    const vertices = AnatomyGeometry.sleeveVertices(sleeve, skin, frame, "placement");
    const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < vertices.length; i += 9) for (let axis = 0; axis < 3; axis++) {
      low[axis] = Math.min(low[axis], vertices[i + axis]);
      high[axis] = Math.max(high[axis], vertices[i + axis]);
    }
    center = low.map((value, i) => (value + high[i]) / 2);
    radius = Math.hypot(...low.map((value, i) => (high[i] - value) / 2)) * 1.3;
    zoom = 1;
    pan = [0, 0];
    requestDraw();
  };

  function installAnatomy(raw, layered = false) {
    for (const [name, {checkbox, opacity}] of layers) {
      layerPreferences.set(name, [checkbox.checked, opacity.value]);
    }
    for (const target of anatomyBuffers.values()) gl.deleteBuffer(target);
    anatomyBuffers.clear();
    livePose = skin = sleeve = null;
    avatarForms = new Map();
    muscleGroups = new Map();
    install(raw);
    skin = raw.skin ? AnatomyGeometry.decodeSkin(raw.skin) : null;
    quality = raw.motionQuality || null;
    $("motionStatus").hidden = !quality;
    $("motionStatus").textContent = "";
    $("avatarControls").hidden = !raw.skin?.alternate;
    if (skin && raw.skin.alternate) {
      const alternate = AnatomyGeometry.decodeSkin({...raw.skin, ...raw.skin.alternate});
      avatarForms.set(raw.skin.profile, {local: skin.local, rest: skin.rest});
      avatarForms.set(raw.skin.alternate.profile, {local: alternate.local, rest: alternate.rest});
      const selection = $("avatarProfile").value;
      const selected = avatarForms.get(selection);
      if (selected) {
        skin.local = selected.local;
        skin.rest = selected.rest;
      }
    }
    if (skin && raw.skin.sleeve) {
      sleeve = AnatomyGeometry.decodeSleeve(raw.skin.sleeve, skin.positions.length / 3, scene.times.length);
    }
    updateSleeveControls();
    const skinControls = $("skinControls");
    skinControls.hidden = !skin;
    if (skin) {
      layer(AnatomyGeometry.skinLayer);
      const {label, checkbox, opacity} = layers.get(AnatomyGeometry.skinLayer);
      const percentage = document.createElement("output");
      const readOpacity = () => { percentage.textContent = Math.round(Number(opacity.value) * 100) + "%"; };
      opacity.addEventListener("input", readOpacity);
      checkbox.addEventListener("change", readOpacity);
      label.insertBefore(percentage, opacity);
      skinControls.append(label);
      if (layered && !layerPreferences.has(AnatomyGeometry.skinLayer)) {
        checkbox.checked = true;
        opacity.value = sleeve ? .62 : .32;
      }
    }
    const muscleById = new Map(raw.paths.filter(path => path.muscle).map(path => [path.id, path]));
    for (const path of scene.paths) {
      const muscle = muscleById.get(path.id);
      if (!muscle) continue;
      const name = muscle.muscle;
      path.muscle = name;
      path.profile = muscle.profile;
      path.neutralLengthMm = muscle.neutralLengthMm;
      if (!muscleGroups.has(name)) muscleGroups.set(name, {paths: []});
      muscleGroups.get(name).paths.push(path);
    }
    for (const [name, group] of muscleGroups) {
      layer(name);
      group.vertices = new Float32Array(group.paths.length * AnatomyGeometry.tubeVertices * 6);
      group.tendons = new Float32Array(group.paths.length * AnatomyGeometry.tendonVertices * 6);
      if (layered && !layerPreferences.has(name)) layers.get(name).checkbox.checked = true;
    }
    if (layered && !layerPreferences.has("Tracked landmarks") && layers.has("Tracked landmarks")) {
      layers.get("Tracked landmarks").checkbox.checked = false;
    }
    for (const [name, {checkbox, opacity}] of layers) {
      const prior = layerPreferences.get(name);
      if (prior) [checkbox.checked, opacity.value] = prior;
    }
    if (skin) layers.get(AnatomyGeometry.skinLayer).opacity.dispatchEvent(new Event("input"));
    $("surfaceNote").hidden = !skin && !muscleGroups.size;
    fit();
  }

  window.poseRenderer = {
    install: installAnatomy,
    play() { setPlaying(true); },
    pose(frame) {
      livePose = {...frame, poses: new Map(Object.entries(frame.poses).map(([id, p]) => [id, fromPose(...p)]))};
      requestDraw();
    },
    pause() { setPlaying(false); },
    visibleAnatomy() { return [...layers.keys()].filter(name => isOptionalAnatomy(name) && opacityOf(name)); },
  };
})();
"""


def serve(port, body_replay, hand_clip, arm_clips=None, skin_path=None, avatar_profile="male"):
    if body_replay is None:
        scene = upper_body_scene(skin_path, avatar_profile)
        upper = encode_scene(scene)
    else:
        upper, scene = load_upper_replay(body_replay)
    live = LiveUpperBody(scene)
    pages = {
        "/": ("text/html; charset=utf-8", (UI / "index.html").read_bytes(), None),
        "/studio.css": ("text/css", (UI / "studio.css").read_bytes(), None),
        "/studio.js": ("text/javascript", (UI / "studio.js").read_bytes(), None),
        "/viewer.css": ("text/css", (VIEWER / "viewer.css").read_bytes(), None),
        "/scene.js": ("text/javascript", (VIEWER / "scene.js").read_bytes(), None),
        "/anatomy.js": ("text/javascript", (UI / "anatomy.js").read_bytes(), None),
        "/renderer.js": ("text/javascript", renderer_with_studio_hooks().encode(), None),
        "/api/body": ("application/json", upper, "gzip"),
        "/api/controls": ("application/json", json.dumps(
            dict(sides=live.controls, hand=hand_clip is not None, arm="arm" in (arm_clips or {}),
                 full="full" in (arm_clips or {}), avatar=avatar_profile)).encode(), None),
    }
    if hand_clip is not None:
        pages["/api/hand"] = ("application/json", hand_clip, "gzip")
    for name, clip in (arm_clips or {}).items():
        pages[f"/api/{name}"] = ("application/json", clip, "gzip")

    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_bytes(self, mime, data, encoding=None, status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'")
            if encoding is not None:
                self.send_header("Content-Encoding", encoding)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.headers.get("Host") not in hosts or self.path not in pages:
                self.send_error(404)
                return
            self.send_bytes(*pages[self.path])

        def do_POST(self):
            host = self.headers.get("Host")
            if (host not in hosts or self.path != "/api/pose"
                    or self.headers.get("Origin") not in (None, f"http://{host}")):
                self.send_error(403)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384:
                    raise ValueError("Invalid request length")
                body = json.loads(self.rfile.read(size))
                frame = live.pose(body["angles"], body.get("layers", []))
                result = json.dumps(frame, separators=(",", ":"), allow_nan=False).encode()
            except (ValueError, TypeError, KeyError, AttributeError) as error:
                self.send_bytes("application/json", json.dumps({"error": str(error)}).encode(), status=400)
                return
            self.send_bytes("application/json", result)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Pose Studio is ready at http://127.0.0.1:{port}/", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body-replay", type=Path, help="Optional previously exported upper-body replay")
    parser.add_argument("--skin-avatar", type=Path, help="Path to the local rigged MyoVerse avatar GLB")
    parser.add_argument("--avatar-profile", choices=("male", "female"), default="male")
    parser.add_argument("--recording", type=Path, help="Optional landmark orientation NPZ for recorded hand playback")
    parser.add_argument("--arm-recording", type=Path, help="Optional synchronized arm and hand landmark clip NPZ")
    parser.add_argument("--full-recording", type=Path, help="Optional full take with tracking gaps marked")
    parser.add_argument("--full-scene", type=Path, help="Optional previously baked full-take scene JSON.gz")
    parser.add_argument("--full-sleeve-recording", type=Path, help="Optional full-take sleeve RMS")
    parser.add_argument("--full-sleeve-placement", type=Path, help="Optional camera-derived placement for the full take")
    parser.add_argument("--sleeve-recording", type=Path, help="Optional sleeve geometry and synchronized RMS NPZ")
    parser.add_argument("--sleeve-placement", type=Path, help="Optional camera-fitted sleeve registration JSON")
    parser.add_argument("--sleeve-wrist-offset-mm", type=float, help="Distal-most contact distance from the wrist")
    parser.add_argument("--sleeve-roll-deg", type=float, help="Override rotation from the brachioradialis strip anchor")
    parser.add_argument("--trial", default="114", help="Recorded hand trial ID")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Use a loopback port between 1024 and 65535")
    skin = args.skin_avatar or (DEFAULT_AVATAR if DEFAULT_AVATAR.is_file() else None)
    if args.skin_avatar and not skin.is_file():
        parser.error("The skin avatar GLB does not exist")
    sleeve = None
    if args.sleeve_placement and not args.sleeve_recording:
        parser.error("A placement file needs a sleeve recording")
    if args.sleeve_recording:
        if not (skin and args.arm_recording):
            parser.error("Sleeve playback requires an arm recording and the skin avatar")
        from anatomy_sleeve import load_placement, load_sleeve

        sleeve = load_sleeve(args.sleeve_recording, args.arm_recording)
        if ((args.sleeve_roll_deg is not None and not np.isfinite(args.sleeve_roll_deg))
                or (args.sleeve_wrist_offset_mm is not None and not np.isfinite(args.sleeve_wrist_offset_mm))):
            parser.error("Sleeve placement offsets must be finite")
        if args.sleeve_placement:
            sleeve.update(load_placement(args.sleeve_placement, args.arm_recording))
        if args.sleeve_roll_deg is not None:
            sleeve["roll_deg"] = args.sleeve_roll_deg
        sleeve["wrist_offset_mm"] = args.sleeve_wrist_offset_mm
    hand = recorded_hand(args.recording, args.trial, skin) if args.recording else None
    arm = {}
    if args.arm_recording:
        recording = load_arm_recording(args.arm_recording)
        arm = {name: recorded_arm(recording, cutoff, skin, sleeve, args.avatar_profile)
               for name, cutoff in (("arm", 4), ("arm-raw", None))}
    if args.full_sleeve_recording and not (args.full_recording and skin):
        parser.error("Full sleeve playback requires a full arm recording and skin avatar")
    if args.full_sleeve_placement and not args.full_sleeve_recording:
        parser.error("Full sleeve placement requires full sleeve RMS")
    if args.full_scene and args.full_recording:
        parser.error("Choose the full recording or a baked full-take scene")
    if args.full_recording:
        from anatomy_timeline import load_timeline, recorded_timeline

        full_sleeve = None
        if args.full_sleeve_recording:
            from anatomy_sleeve import load_placement, load_sleeve

            full_sleeve = load_sleeve(args.full_sleeve_recording, args.full_recording)
            if args.full_sleeve_placement:
                full_sleeve.update(load_placement(args.full_sleeve_placement, args.full_recording))
        arm["full"] = recorded_timeline(load_timeline(args.full_recording), CAMERA, skin, full_sleeve,
                                        args.avatar_profile)
    if args.full_scene:
        arm["full"] = args.full_scene.read_bytes()
    serve(args.port, args.body_replay, hand, arm, skin, args.avatar_profile)


if __name__ == "__main__":
    main()
