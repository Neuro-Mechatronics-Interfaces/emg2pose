"""Compatibility alias for pose_studio.myohand_trajectory."""
import sys
from pose_studio import myohand_trajectory as _implementation

sys.modules[__name__] = _implementation
