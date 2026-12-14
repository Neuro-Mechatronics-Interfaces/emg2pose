"""Bake MyoSim poses into the NML Exo viewer's local scene format."""

import gzip
import importlib.util
import json
import os
from pathlib import Path
from shutil import copyfile

import mujoco as mj
import numpy as np


VIEWER = Path(os.environ.get("EMG2POSE_EXO_VIEWER",
                            Path(__file__).resolve().parents[2] / "NML_Hand_Exo" / "viewer")).expanduser()
SAMPLE_STEP_S = .04
POSE_DURATION_S = 6.


def mesh_layer(model, geom):
    name = model.geom(geom).name
    body = model.body(model.geom_bodyid[geom]).name
    if any(text in name for text in ("hat_skull", "hat_jaw", "hat_cervical")):
        return "Head and neck", [.90, .85, .73]
    if any(text in body for text in ("femur", "tibia", "talus", "calcn", "calcaneus", "toes", "patella", "pelvis")):
        return "Legs", [.77, .83, .88]
    if body.endswith("_r"):
        return "Right arm and hand", [.66, .82, .92]
    if body.endswith("_l"):
        return "Left arm and hand", [.75, .86, .78]
    return "Torso", [.88, .82, .71]


def load_exo_helpers():
    helper = VIEWER / "demo" / "export_myohand.py"
    if not helper.is_file():
        raise FileNotFoundError(f"Missing {helper}. Set EMG2POSE_EXO_VIEWER to the NML_Hand_Exo viewer folder.")
    spec = importlib.util.spec_from_file_location("exo_scene_helpers", helper)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the Exo scene export helpers")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tendon_regions(model, tendon):
    start, count = model.tendon_adr[tendon], model.tendon_num[tendon]
    wraps = slice(start, start + count)
    sites = model.wrap_objid[wraps][model.wrap_type[wraps] == mj.mjtWrap.mjWRAP_SITE]
    bodies = model.site_bodyid[sites]
    for body in bodies[::-1]:
        while body:
            name = model.body(body).name
            if name in ("humerus_r", "humerus_l", "clavicle_r", "clavicle_l"):
                return "Arm"
            if name.startswith(("femur", "tibia", "talus")):
                return "Leg"
            body = model.body_parentid[body]
    return "Torso"


def capture_scene(model, data, times, apply_frame, *, description, camera, include_tendons=True,
                  overlay=None, include_mesh=None, studio_layers=False, skin_path=None, sleeve=None,
                  avatar_profile="male", path_samples=None, male_root=None):
    exo = load_exo_helpers()
    apply_frame(0, times[0])
    vertices, parts, mesh_ids, mesh_tracks = [], [], [], []
    offset = 0
    mesh_geoms = np.flatnonzero((model.geom_group == 0) & (model.geom_type == mj.mjtGeom.mjGEOM_MESH))
    for geom in mesh_geoms:
        if include_mesh is not None and not include_mesh(geom):
            continue
        triangles = exo.mesh_triangles(model, geom)
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        norm = np.linalg.norm(normals, axis=1)
        keep = norm > 1e-8
        if not keep.any():
            continue
        normals = np.repeat((normals[keep] / norm[keep, None])[:, None], 3, axis=1)
        packed = np.concatenate((triangles[keep], normals), axis=2).reshape(-1, 6)
        part = model.geom(geom).name or f"Mesh {geom}"
        layer, color = mesh_layer(model, geom)
        parts.append(dict(id=part, layer=layer, start=offset, count=len(packed), color=color, track=part))
        vertices.append(packed)
        mesh_ids.append(geom)
        mesh_tracks.append([])
        offset += len(packed)

    tendon_ids = np.flatnonzero(data.ten_wrapnum >= 2) if include_tendons else ()
    if studio_layers:
        from anatomy_muscles import muscle_profile, surface_contour

        neutral = mj.MjData(model)
        mj.mj_forward(model, neutral)
        regions = {int(i): tendon_regions(model, i) for i in tendon_ids}
        if include_mesh is not None:
            tendon_ids = [i for i in tendon_ids if regions[i] == "Arm"]
        muscle_tendons = set(model.actuator_trnid[
            (model.actuator_trntype == mj.mjtTrn.mjTRN_TENDON)
            & (model.actuator_gaintype == mj.mjtGain.mjGAIN_MUSCLE), 0])
    skin = None
    body_tracks = {}
    # The shared MyoVerse neck binding is defective in both avatar profiles.
    # Keep only the arm geometry required for hand clips and sleeve projection.
    if male_root is not None:
        from male_surface import fit_male

        skin, bindings = fit_male(model, male_root, exo.pack)
    elif skin_path is not None and (include_mesh is not None or sleeve is not None):
        from anatomy_skin import fit_skin

        skin, bindings = fit_skin(model, skin_path, exo.pack, arms_only=True, sleeve=sleeve)
        skin["profile"] = "standard"
    if skin is not None:
        body_tracks = {name: (body, []) for name, body in bindings.items()}
    paths = {int(i): [] for i in tendon_ids}
    sample_count = path_samples or (24 if studio_layers else 16)
    for frame, t in enumerate(times):
        if frame:
            apply_frame(frame, t)
        if not np.isfinite(data.qpos).all() or np.any(data.warning.number):
            raise RuntimeError(f"Invalid MyoSim state at {t:.2f} s")
        for geom, track in zip(mesh_ids, mesh_tracks, strict=True):
            track.append(exo.pose(data.geom_xpos[geom] * 1000, data.geom_xmat[geom]))
        for body, track in body_tracks.values():
            track.append(exo.pose(data.xpos[body] * 1000, data.xmat[body]))
        for i, track in paths.items():
            if data.ten_wrapnum[i] >= 2 and len(track) == frame:
                track.append(exo.line_points(data, i, sample_count))

    tendon_paths = []
    for i, track in paths.items():
        if len(track) != len(times):
            continue
        name = model.tendon(i).name or f"Tendon {i}"
        layer = "Arm tendon paths" if name.endswith(("_r", "_l")) else "Other tendon paths"
        path = dict(id=name, layer=layer, count=sample_count, color=[.72, .28, .43], values=exo.pack(track))
        if studio_layers:
            path["region"] = regions[i]
            path["layer"] = f"{regions[i]} musculotendon paths" if i in muscle_tendons else "Passive tendon paths"
            path["color"] = [.90, .65, .49] if i in muscle_tendons else [.73, .76, .92]
            if i in muscle_tendons:
                path["muscle"] = f"{regions[i]} muscle volumes"
                neutral_length = float(neutral.ten_length[i])
                path["profile"] = muscle_profile(name, regions[i], neutral_length)
                contour = surface_contour(name, regions[i])
                if male_root is not None and contour:
                    path["contour"] = contour
                path["neutralLengthMm"] = neutral_length * 1000
        tendon_paths.append(path)
    for name, path in (overlay or {}).items():
        tendon_paths.append(dict(id=name, layer="Tracked landmarks", count=path.shape[1],
                                 color=[.28, .92, .95], values=exo.pack(path * 1000)))
    tracks = {part["id"]: exo.pack(track) for part, track in zip(parts, mesh_tracks, strict=True)}
    tracks.update({name: exo.pack(track) for name, (_, track) in body_tracks.items()})
    scene = dict(version=1, description=description, times=times.round(6).tolist(), camera=camera,
                 vertices=exo.pack(np.concatenate(vertices)), parts=parts, tracks=tracks, paths=tendon_paths)
    if skin is not None:
        scene["skin"] = skin
    return scene


def encode_scene(scene):
    return gzip.compress(json.dumps(scene, separators=(",", ":"), allow_nan=False).encode("utf-8"),
                         compresslevel=5, mtime=0)


def bake(model, data, output, model_choice, physics, demo_pose, advance_physics):
    from base64 import b64encode

    target = mj.MjData(model)
    error = np.empty(model.nv)
    if physics:
        model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_ACTUATION
    times = np.linspace(0., POSE_DURATION_S, round(POSE_DURATION_S / SAMPLE_STEP_S) + 1)
    steps = round(SAMPLE_STEP_S / model.opt.timestep)
    if not np.isclose(steps * model.opt.timestep, SAMPLE_STEP_S):
        raise ValueError("Replay frame interval must be a multiple of the MuJoCo step")

    def apply_frame(frame, time):
        if physics and frame:
            advance_physics(model, data, target, error, time, steps)
            mj.mj_forward(model, data)
        else:
            demo_pose(model, data, time)

    title = "MyoSim full body" if model_choice == "full" else "MyoSim upper body"
    motion = "MuJoCo physics with virtual pose control" if physics else "Prescribed anatomical motion"
    scene = capture_scene(model, data, times, apply_frame,
                          description=f"{motion}. Skull and cervical spine use a rigid chain.",
                          camera=[[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    encoded = encode_scene(scene)

    output.mkdir(parents=True, exist_ok=False)
    (output / "demo").mkdir()
    for name in ("scene.js", "viewer.css"):
        copyfile(VIEWER / name, output / name)
    copyfile(VIEWER.parent / "LICENSE", output / "Viewer-LICENSE.txt")
    copyfile(VIEWER / "demo" / "MyoSim-LICENSE.txt", output / "MyoSim-LICENSE.txt")
    html = (VIEWER / "index.html").read_text(encoding="utf-8").replace("Hand &amp; arm replay", title)
    html = html.replace(">Dorsal<", ">Front<").replace(">Palmar<", ">Back<")
    (output / "index.html").write_text(html, encoding="utf-8")
    js = (VIEWER / "viewer.js").read_text(encoding="utf-8")
    js = js.replace('checkbox.checked = !hiddenByDefault.has(name);',
                    'checkbox.checked = !hiddenByDefault.has(name) && !name.endsWith("tendon paths");')
    (output / "viewer.js").write_text(js, encoding="utf-8")
    (output / "demo" / "myohand.js").write_text(
        f'const myoHandDemo = "{b64encode(encoded).decode("ascii")}";\n', encoding="utf-8")
    print(f"Exported {len(scene['parts'])} mesh parts and {len(scene['paths'])} tendon paths across {len(times)} frames")
    print(output / "index.html")
