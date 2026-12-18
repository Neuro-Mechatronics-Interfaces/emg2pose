"""Compatibility alias for pose_studio.live_muscle_heat."""
import sys
from pose_studio import live_muscle_heat as _implementation

sys.modules[__name__] = _implementation
