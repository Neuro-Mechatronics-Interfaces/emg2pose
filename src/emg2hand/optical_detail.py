"""Compatibility alias for pose_studio.optical_detail."""
import sys
from pose_studio import optical_detail as _implementation

sys.modules[__name__] = _implementation
