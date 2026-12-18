"""Compatibility alias for pose_studio.studio_gui."""
import sys
from pose_studio import studio_gui as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
