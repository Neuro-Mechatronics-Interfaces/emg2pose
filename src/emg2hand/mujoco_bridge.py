"""Compatibility alias for pose_studio.mujoco_bridge."""
import sys
from pose_studio import mujoco_bridge as _implementation

sys.modules[__name__] = _implementation
