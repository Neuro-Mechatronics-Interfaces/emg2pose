"""Compatibility alias for pose_studio.muscle_hand."""
import sys
from pose_studio import muscle_hand as _implementation

sys.modules[__name__] = _implementation
