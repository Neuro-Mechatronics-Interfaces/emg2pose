# Offline MyoHand blackout experiments

Use this workflow to compare finger joint predictions and simulated motion against a camera and EMG landmark predictor. It needs a complete pose on each side of the selected muscle simulation window. It cannot operate as a causal live tracker.

## Setup

Use the desktop extra of this checkout and the MaViS checkout containing the experimental `handtrack.processing._emg_occlusion` module. Keep participant manifests, baseline arrays and results outside both repositories. The benchmark scripts are source-checkout tools and do not create a runtime dependency between the packages.

The example assumes that `$Mavis` points at the experimental checkout and that `$Manifest`, `$Baseline` and `$Output` are paths you selected. Use a fresh output directory. Set the take numbers to your own right-hand recordings. First create the baseline with the MaViS environment and its `scripts/benchmark_emg_occlusions.py`. Then use the emg2pose desktop environment for the remaining commands.

```powershell
$env:PYTHONPATH = "$Mavis\src"
python "$Mavis\scripts\benchmark_emg_occlusions.py" $Manifest $Baseline --takes 0 2
# From the emg2pose root, with the desktop environment activated
$env:PYTHONPATH = "$PWD\src;$Mavis\src"
python scripts/benchmark_myohand_occlusions.py $Manifest $Baseline $Output --takes 0 2
python scripts/score_myohand_occlusions.py $Output
```

For recording-disjoint evaluation, use two distinct takes with matched channel identity, order, physical placement and sampling conventions. Pass `--transfer` to **both** benchmark commands and use fresh baseline and output directories. The software checks channel names and camera rate. Confirm hardware placement independently. To restrict durations, pass the same `--gaps` list in frames to all three commands.

## What the methods measure

- The default five blocked folds test within-recording behavior. Neighboring training windows are excluded by the MaViS embargo. Repeated gestures may occur on both sides of a split. Use transfer tests for a separate recording.
- The current model supplies the moving palm, including wrist and finger roots. The finger comparison holds those positions fixed. Neither the saved optical coordinates inside a blackout nor interpolated input angles are supplied to the predictor.
- `emg2hand.myohand_trajectory.MyoDigits` reads the installed right MyoHand hinge axes. Its inverse fit uses three segment directions per digit in the PoseModel palm frame. Missing digits, rank-deficient solutions and direction RMS above 20 degrees are masked. Angles use the 20 native signed radians in `JOINT_NAMES`.
- The same MaViS temporal model predicts each coordinate with and without EMG. The forward fit uses training-only median optical segment lengths. Anchor correction interpolates endpoint registration residuals in camera metres. The blend averages those corrected landmarks with the current model.
- `track_gap` starts from the last measured pose, stationary with zero activation. It resets the simulator, controller and solver for each gap. Fourteen predicted flexion coordinates drive the existing 31-muscle excitation controller. Other digit hinges evolve freely. The simulated finger directions are attached to the predicted palm. Wrist support stays neutral inside the simulator.
- Simulated activations describe controller behavior. There is no channel-to-muscle assignment, measured muscle force or claim that inverse-fitted coordinates are independent anatomical ground truth.

## Outputs

`track.npz` holds optical references, native coordinates, masks via NaNs and names. Each `gap-*-fold-*.npz` contains the predictions and their frame indices. Each corresponding `muscle-*.npz` contains integrated timestamps, simulated joint angles, activations in `track.npz` muscle order and retargeted positions. Insufficiently observed windows have no simulated output. These archives contain participant data.

In `scores.csv`, `tip_mm` is Euclidean fingertip error and `flex_deg` is absolute error on the 14 flexion coordinates. Each group uses the same finite references for all included methods. `digit` permits partial hands. `whole` requires the muscle simulation as well. The two groups have different coverage. The angular reference itself comes from optical inverse kinematics. A low angular error does not establish accurate camera-space fingertip positions.
