"""Named joint and landmark bindings for the desktop MuJoCo viewer."""
from importlib.metadata import version

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


MODEL_NAMES = {"myohand": "myohand_r", "myoarm": "myoarm_r"}
WRIST = ("pro_sup_r", "deviation_r", "flexion_r")
ARM = ("shoulder_elv_r", "elv_angle_r", "shoulder_rot_r", "elbow_flexion_r")
SHOULDER_GIRDLE_BODIES = ("clavicle_r", "clavphant_r", "scapula_r", "scapphant_r")
PALM_ANCHORS = (0, 5, 9, 13, 17)
DIGITS = (
    ("cmc_flexion_r", "cmc_abduction_r", "mp_flexion_r", "ip_flexion_r"),
    *((f"mcp{i}_flexion_r", f"mcp{i}_abduction_r", f"pm{i}_flexion_r", f"md{i}_flexion_r") for i in range(2, 6)),
)
TIPS = ("THtip_r", "IFtip_r", "MFtip_r", "RFtip_r", "LFtip_r")
ARM_ALIASES = {name: name.removesuffix("_r") for name in
               ("cmc_flexion_r", "cmc_abduction_r", "md3_flexion_r", "pm4_flexion_r")}


def palm_frame(points):
    origin = points[0]
    length = points[9] - origin
    width = points[5] - points[17]
    length_norm = np.linalg.norm(length)
    normal = np.cross(length, width)
    normal_norm = np.linalg.norm(normal)
    if not (length_norm > 1e-6 and normal_norm > 1e-8):
        raise ValueError("Degenerate or missing palm anchors")
    primary, normal = length / length_norm, normal / normal_norm
    return origin, np.column_stack((primary, np.cross(normal, primary), normal))


def palm_motion(reference, current):
    """Find the rigid rotation using shared, noncollinear palm landmarks."""
    old_valid = np.isfinite(reference).all(axis=1)
    new_valid = np.isfinite(current).all(axis=1)
    shared = old_valid & new_valid
    if shared.sum() < 3:
        return None
    old_center, new_center = reference[shared].mean(axis=0), current[shared].mean(axis=0)
    source = reference[shared] - old_center
    target = current[shared] - new_center
    left, singular, right = np.linalg.svd(target.T @ source)
    if singular[1] < max(1e-6, .025 * singular[0]):
        return None
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    rotation = Rotation.from_matrix(left @ right)
    # Extend a partially visible neutral pose as more anchors become available.
    added = new_valid & ~old_valid
    if added.any():
        reference[added] = rotation.inv().apply(current[added] - new_center) + old_center
    return rotation


class PoseModel:
    def __init__(self, name, *, support_wrist=False, finger_segment_lengths_m=None):
        import myo_sim

        if version("myo-sim") != "0.2.5":
            raise ValueError("Desktop model bindings require myo-sim 0.2.5")
        if support_wrist and name != "myohand":
            raise ValueError("Neutral wrist support is available for MyoHand only")
        if finger_segment_lengths_m is not None and (name != "myohand" or support_wrist):
            raise ValueError("Finger geometry calibration requires a kinematic MyoHand")
        supports = set()
        if name == "myoarm":
            spec = myo_sim.load_spec(MODEL_NAMES[name])
            # Keep the collarbone, scapula and their compensating frames at rest.
            # The glenohumeral joints below these frames still move the humerus.
            fixed_joints = [joint for body in SHOULDER_GIRDLE_BODIES for joint in spec.body(body).joints]
            fixed_names = {joint.name for joint in fixed_joints}
            for equality in spec.equalities:
                if equality.name1 in fixed_names or equality.name2 in fixed_names:
                    spec.delete(equality)
            for joint in fixed_joints:
                spec.delete(joint)
            self.model = spec.compile()
            self.data = mj.MjData(self.model)
        elif support_wrist:
            spec = myo_sim.load_spec(MODEL_NAMES[name])
            for joint in WRIST:
                support = f"neutral_support_{joint}"
                spec.add_equality(name=support, type=mj.mjtEq.mjEQ_JOINT,
                                  objtype=mj.mjtObj.mjOBJ_JOINT, name1=joint,
                                  data=[0.] * 12, solref=[.01, 1.])
                supports.add(support)
            self.model = spec.compile()
            self.data = mj.MjData(self.model)
        else:
            self.model, self.data = myo_sim.load(MODEL_NAMES[name])
        model = self.model
        self.fit = mj.MjData(model)
        self.base = model.qpos0.copy()
        self.lo, self.hi = model.jnt_range.T.copy()
        if not (model.nq == model.nv == model.njnt
                and np.all(model.jnt_type == mj.mjtJoint.mjJNT_HINGE) and np.all(model.jnt_limited)
                and np.array_equal(model.jnt_qposadr, np.arange(model.nq))
                and np.array_equal(model.jnt_dofadr, np.arange(model.nv))):
            raise ValueError("Expected named, bounded, scalar hinge joints")

        aliases = ARM_ALIASES if name == "myoarm" else {}
        names = WRIST + tuple(joint for digit in DIGITS for joint in digit)
        self.common = {key: model.joint(aliases.get(key, key)).id for key in names}
        self.indices = self.common | ({key: model.joint(key).id for key in ARM} if name == "myoarm" else {})
        self.wrist = np.array([self.common[key] for key in WRIST])
        self.groups = [np.array([self.common[key] for key in digit]) for digit in DIGITS]
        self.tips = [model.site(key).id for key in TIPS]
        self.wrist_body = model.body("lunate_r").id
        self.digit_anchors = [group[[0, 2, 3]] for group in self.groups]
        self.digit_bodies = [
            (*model.jnt_bodyid[anchors], model.site_bodyid[tip])
            for anchors, tip in zip(self.digit_anchors, self.tips)
        ]
        if finger_segment_lengths_m is not None:
            from .hand_geometry import rescale_finger_segments

            rescale_finger_segments(model, self.data, self.digit_anchors, self.tips, finger_segment_lengths_m)
        mj.mj_kinematics(model, self.fit)
        self.digit_origin, self.digit_basis = palm_frame(self.world_points(self.fit))
        self.point_jacobian = np.empty((3, model.nv))
        # The compiled joint polynomials use displacements from qpos0.
        self.couplings = []
        for i in range(model.neq):
            if model.equality(i).name in supports:
                continue
            dependent, driver = model.eq_obj1id[i], model.eq_obj2id[i]
            if (not model.eq_active0[i] or model.eq_type[i] != mj.mjtEq.mjEQ_JOINT
                    or dependent < 0 or driver not in self.indices.values()
                    or dependent in self.indices.values()):
                raise ValueError("Unexpected joint coupling in desktop model")
            self.couplings.append((dependent, driver, model.eq_data[i, :5].copy()))

    def apply_couplings(self, q):
        for dependent, driver, coefficients in self.couplings:
            displacement = q[driver] - self.base[driver]
            q[dependent] = self.base[dependent] + np.polynomial.polynomial.polyval(displacement, coefficients)

    def world_points(self, data):
        points = [data.xanchor[self.wrist[-1]]]
        for anchors, tip in zip(self.digit_anchors, self.tips):
            points.extend(data.xanchor[anchors])
            points.append(data.site_xpos[tip])
        return np.stack(points)

    def _digit_points(self, q, digit):
        self.fit.qpos[:] = self.base
        self.fit.qpos[self.groups[digit]] = q
        mj.mj_kinematics(self.model, self.fit)
        return np.vstack((self.fit.xanchor[self.digit_anchors[digit]], self.fit.site_xpos[self.tips[digit]]))

    def digit(self, q, digit):
        # The palm basis uses proximal anchors, which stay fixed during each digit fit.
        return (self._digit_points(q, digit) - self.digit_origin) @ self.digit_basis

    def digit_directions(self, q, digit, *, jacobian=False):
        points = self._digit_points(q, digit)
        segments = np.diff(points, axis=0) @ self.digit_basis
        lengths = np.linalg.norm(segments, axis=1, keepdims=True)
        directions = segments / lengths
        if not jacobian:
            return directions

        mj.mj_comPos(self.model, self.fit)
        indices = self.groups[digit]
        point_derivatives = np.empty((4, 3, len(indices)))
        for i, (point, body) in enumerate(zip(points, self.digit_bodies[digit])):
            mj.mj_jac(self.model, self.fit, self.point_jacobian, None, point, int(body))
            point_derivatives[i] = self.point_jacobian[:, indices]
        local_derivatives = self.digit_basis.T @ np.diff(point_derivatives, axis=0)
        # Differentiate the unit segment direction by removing the radial component.
        radial = directions[:, None, :] @ local_derivatives
        normalized = (local_derivatives - directions[:, :, None] * radial) / lengths[:, :, None]
        return normalized.reshape(-1, len(indices))
