"""Compatibility alias for pose_studio.cli."""
import sys
from pose_studio import cli as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
