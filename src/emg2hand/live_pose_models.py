"""Compatibility alias for pose_studio.live_pose_models."""
import sys
from pose_studio import live_pose_models as _implementation

sys.modules[__name__] = _implementation
