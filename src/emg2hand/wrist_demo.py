"""Compatibility alias for pose_studio.wrist_demo."""
import sys
from pose_studio import wrist_demo as _implementation

sys.modules[__name__] = _implementation
