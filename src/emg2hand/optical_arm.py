"""Compatibility alias for pose_studio.optical_arm."""
import sys
from pose_studio import optical_arm as _implementation

sys.modules[__name__] = _implementation
