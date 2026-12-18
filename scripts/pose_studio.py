"""Preserve the original python scripts/pose_studio.py command."""

if __name__ == "__main__":
    from studio_server import main
    main()
else:
    # Python puts scripts/ first for every standalone script. In that case
    # this file shadows the package. Expose its real modules without loading
    # the optional desktop stack or creating a second copy of the classes.
    from pkgutil import extend_path

    __path__ = extend_path([], __name__)
    __package__ = __name__
    from pose_studio._api import __getattr__ as __getattr__, __version__ as __version__
