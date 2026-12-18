"""Compatibility alias for pose_studio.replay_calibration."""
import sys
from pose_studio import replay_calibration as _implementation

sys.modules[__name__] = _implementation
