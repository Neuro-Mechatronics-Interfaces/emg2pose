"""Compatibility alias for pose_studio.dataset."""
import sys
from pose_studio import dataset as _implementation

sys.modules[__name__] = _implementation
