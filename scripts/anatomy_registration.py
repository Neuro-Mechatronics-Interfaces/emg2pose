"""Register the continuous MakeHuman surface to the visible MyoSim meshes in metres."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from anatomy_skin import bone_cloud


def ramp(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0., 1.)
    return t * t * (3 - 2 * t)


def bounds(points):
    lo, hi = points.min(axis=0), points.max(axis=0)
    return (lo + hi) / 2, hi - lo


def clear_bone_edges(points, faces, samples):
    """Pad shallow intersections along surface normals, smoothing on the mesh
    so a correction on one finger cannot propagate across air to another."""
    a, b, c = points[faces].transpose(1, 0, 2)
    normal = np.zeros_like(points)
    area = np.cross(b - a, c - a)
    for index in faces.T:
        np.add.at(normal, index, area)
    normal /= np.maximum(1e-12, np.linalg.norm(normal, axis=1, keepdims=True))
    distance, index = cKDTree(points).query(samples, k=4, distance_upper_bound=.015)
    row, col = np.nonzero(np.isfinite(distance))
    vertex = index[row, col]
    gap = np.sum((samples[row] - points[vertex]) * normal[vertex], axis=1)
    required = np.zeros(len(points))
    np.maximum.at(required, vertex, np.minimum(gap + .002, .011))
    edges = csr_matrix((np.ones(faces.size), (faces.ravel(), np.roll(faces, 1, axis=1).ravel())),
                       shape=(len(points), len(points)))
    edges = edges + edges.T
    degree = np.maximum(1, np.asarray(edges.sum(axis=1)).ravel())
    padding = required.copy()
    for _ in range(10):
        padding = np.maximum(required, .88 * (edges @ padding) / degree)
    return points + normal * padding[:, None]


def align_surface(model, rest, points, weights, ids, faces):
    """Keep the bone transforms unchanged and adjust only the common bind pose."""
    names = {model.body(i).name: k for k, i in enumerate(ids)}
    meshes = {}
    for i in np.flatnonzero(model.geom_group == 0):
        meshes.setdefault(model.body(model.geom_bodyid[i]).name, []).append(model.geom(i).name)

    def bones(*parts):
        return bone_cloud(model, rest, [g for part in parts for g in meshes[part]])

    def share(*parts):
        return weights[:, [names[key] for key in parts]].sum(1)

    # Use a shared sagittal plane, not the world origin (the free root is offset).
    center = rest.body("sacrum").xpos
    x, y, z = (points - center).T
    fitted = points.copy()
    skull, extent = bounds(bones("head"))
    scalp, size = bounds(points[share("head") > .5])
    # Keep facial proportions, with scalp clearance above the crown and jaw.
    scale = np.maximum(1., (extent + [.018, .014, .012]) / size)
    scale[2] = (extent[2] + .020) / size[2]
    adjusted = skull + (points - scalp) * scale
    # Widen the temples above the ears without moving the facial midline.
    temple = ramp(adjusted[:, 2] - skull[2], -.015, .03)
    adjusted[:, 0] += .006 * temple * np.sign(x) * ramp(abs(x), .035, .061)
    neck = ramp(z, .465, .588) * (1 - ramp(abs(x), .085, .152))
    fitted += neck[:, None] * (adjusted - points)
    shoulder = ramp(abs(x), .065, .14) * (1 - ramp(abs(x), .20, .30))
    fitted[:, 2] -= .014 * shoulder * ramp(z, .41, .56)

    # The lower ribs flare below the pectorals. Preserve the waist and blend
    # the correction out before the upper arm and neck.
    ribs = bones("torso")
    chest, span = bounds(ribs)
    trunk = (1 - ramp(abs(x), .152, .22)) * ramp(z, .075, .23) * (1 - ramp(z, .29, .445))
    fitted[:, 0] += trunk * x * ((span[0] / 2 + .022) / .133 - 1)
    fitted[:, 1] += trunk * (points[:, 1] - chest[1]) * .24
    fitted[:, 1] -= .010 * trunk * (1 - ramp(y, .01, .065))
    if "calcn_r" in names:
        hip = ramp(z, -.27, -.09) * (1 - ramp(z, .03, .19)) * (1 - ramp(abs(x), .17, .25))
        fitted[:, 0] += hip * x * .22
        fitted[:, 1] -= .035 * hip * (1 - ramp(abs(x), .01, .105)) * (1 - ramp(y, .04, .09))

    # Taper between the iliac crest and the lower ribs. Preserve the anterior
    # wall over the abdominal routes and take a little depth off the back.
    waist = ramp(z, -.025, .105) * (1 - ramp(z, .125, .245)) * (1 - ramp(abs(x), .17, .22))
    fitted[:, 0] -= .075 * waist * (fitted[:, 0] - center[0])
    fitted[:, 1] -= .045 * waist * np.maximum(0., fitted[:, 1] - chest[1])

    for side in ("r", "l"):
        def part(name):
            return name + "_" + side

        if part("calcn") in names:
            # The calcaneus origin is the heel, not the source ankle. Register
            # both ends of the complete foot, including the moving toes.
            foot = part("calcn")
            bcenter, bsize = bounds(bones(foot, part("talus"), part("toes")))
            origin, size = bounds(points[share(foot) > .5])
            ankle = rest.body(part("talus")).xpos
            factor = (bsize + [.024, .038, .029]) / size
            factor[2] = 1.
            target = bcenter + (points - origin) * factor
            target[:, 2] = points[:, 2] + bcenter[2] - bsize[2]/2 - .014 - (origin[2] - size[2]/2)
            target[:, 2] += .009 * (1 - ramp(target[:, 1] - bcenter[1], -.103, -.02)) * ramp(
                points[:, 2] - origin[2] + size[2]/2, .005, .032)
            lower = share(foot, part("tibia"))
            blend = lower * (1 - ramp(points[:, 2] - ankle[2], -.018, .12))
            # Keep the Achilles contour over the heel as the toes move forward.
            target[:, 1] += .019 * ramp(points[:, 2] - ankle[2], -.060, .040)
            fitted += blend[:, None] * (target - points)
            # Shift the shin and kneecap forward into the surface midline.
            leg = share(part("femur"), part("tibia"))
            fitted[:, 1] -= .018 * leg * ramp(z, -.90, -.77) * (1 - ramp(z, -.47, -.33))

        # Center the knuckle row along the back-of-hand normal. Mirror the
        # cross product so the correction is dorsal on both hands.
        wrist = rest.body(part("lunate")).xpos
        # Restore upper-arm volume around the shoulder-elbow axis after
        # lengthening. Fade into the deltoid and leave the elbow crease free.
        shoulder = rest.body(part("humerus")).xpos
        axis = rest.body(part("ulna")).xpos - shoulder
        along = (points - shoulder) @ axis / (axis @ axis)
        radial = points - shoulder - np.outer(along, axis)
        belly = ramp(along, -.25, .18) * (1 - ramp(along, .58, .98))
        fitted += radial * (.23 * belly * share(part("humerus")))[:, None]

        index = rest.body(part("2proxph")).xpos - wrist
        little = rest.body(part("5proxph")).xpos - wrist
        dorsal = np.cross(index, little)
        dorsal *= (-1 if side == "r" else 1) / np.linalg.norm(dorsal)
        distance = np.linalg.norm(points - wrist, axis=1)
        knuckles = ramp(distance, .024, .070) * (1 - ramp(distance, .09, .165))
        thumb = share(part("firstmc"), part("proximal_thumb"), part("distal_thumb"))
        fitted += (.005 * knuckles * (1 - thumb))[:, None] * dorsal

        # Each distal phalanx has its own axis. The source mesh fingers have
        # different resting bends, so translation alone leaves the tips offset.
        for finger, site in enumerate(("TH", "IF", "MF", "RF", "LF"), 1):
            distal = part("distal_thumb" if finger == 1 else f"distph{finger}")
            tip = rest.site(part(site + "tip")).xpos
            start = rest.body(distal).xpos
            direction = tip - start
            direction /= np.linalg.norm(direction)
            influence = share(distal)
            mask = influence > .65
            local = points[mask] - start
            depth = local @ direction
            end = local[depth >= np.quantile(depth, .92)].mean(0)
            offset = tip + .002 * direction - start - end
            fitted[mask] += (ramp(depth, 0., depth.max()) * influence[mask])[:, None] * offset
    # Avoid adjacent digits, internal facial surfaces and the inner thigh
    # seam where the closest vertex can belong to a different surface.
    exposed = [key for key in meshes if key == "torso" or key.startswith(
        ("clavicle_", "humerus_", "radius_", "ulna_", "tibia_", "calcn_", "talus_"))]
    return clear_bone_edges(fitted, faces, bones(*exposed))
