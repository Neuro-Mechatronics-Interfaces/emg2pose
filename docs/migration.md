# Moving from emg2pose to Pose Studio

The GitHub repository is [Neuro-Mechatronics-Interfaces/pose-studio](https://github.com/Neuro-Mechatronics-Interfaces/pose-studio).
The distribution is `pose-studio` and the Python namespace is `pose_studio`.
The version remains 0.4.0. Install from a checkout or a built wheel.

## Update an existing checkout

Keep the checkout directory as it is if tools depend on its path. Update its remote with

```sh
git remote set-url origin https://github.com/Neuro-Mechatronics-Interfaces/pose-studio.git
```

Use a fresh virtual environment for this project. The old 0.4.0 distribution and
Pose Studio install some of the same files. When reusing an environment, first check
`python -m pip show emg2hand` and make sure it is this project's previous distribution.
Remove that old distribution before installing Pose Studio. Keep unrelated projects
named `emg2hand` in separate environments.

```sh
python -m pip install -e ".[dev,viz,xdf,studio]"
python -m pip check
emg2hand --help
pose-studio --help
```

The `studio` extra includes `desktop`. The base install still works without
the 3D stack. Existing scripts can continue using `from emg2hand.io import discover`.
New code can use `from pose_studio.io import discover`. Both imports return the same
function. The EMG2Hand CLI and `share/emg2hand` resource paths stay available.
No changes to recording filenames, environment overrides or dataset keys are needed.

## Dependencies that require the old distribution

If another project's dependency metadata requires `emg2hand`, install the optional
metadata package together with the main project from the checkout root.

```sh
python -m pip install -e ".[studio]" ./compat/emg2hand
python -m pip check
```

This provides `emg2hand==0.4.0` metadata and forwards the six legacy extras.
Only Pose Studio owns the importable modules and console scripts.
Update any direct Git dependency URLs to use the new distribution and repository
names together. For a local wheelhouse, build both directories with
`python -m pip wheel --no-deps -w dist . ./compat/emg2hand`.
The compatibility package is optional for scripts that only import Python modules.

## Desktop and FaceEMG

The desktop command is `pose-studio`, also available via `python -m pose_studio`.
The browser server can still be launched with `python scripts/pose_studio.py`.
The implementation is in `scripts/studio_server.py`. Scripts that need the server
module directly can call `pose_studio.studio_gui.load_server()`.
Existing `EMG2POSE_EXO_VIEWER` and `EMG2POSE_ROOT` settings retain their meanings.
When using a new clone alongside FaceEMG, point `EMG2POSE_ROOT` at the clone
or install Pose Studio in the FaceEMG environment.
