# Offline MyoHand blackout experiments

Use this workflow to compare finger joint predictions and simulated motion against a camera and EMG landmark predictor. It needs a complete pose on each side of the selected muscle simulation window. It cannot operate as a causal live tracker.

## Setup

Use `pose-studio[desktop]` and the MaViS build containing the experimental
`handtrack.processing._emg_occlusion` module. The packages install independently.
Keep participant manifests, baseline arrays and results outside both repositories.
Use absolute paths and fresh output directories.

### Installed study wheels

With both study wheels installed in the same virtual environment, use the
following PowerShell commands. Set `$Manifest`, `$Baseline` and `$Output` to your
own paths and choose your right-hand take indices. For the calibration and
selection commands below, replace `scripts/` with `$Tools/` inside double quotes.

```powershell
$Share = python -c "import sysconfig; print(sysconfig.get_path('data') + '/share')"
$Tools = "$Share/emg2hand/scripts"
python "$Share/mavis-track/scripts/benchmark_emg_occlusions.py" $Manifest $Baseline --takes 0 2
python "$Tools/benchmark_myohand_occlusions.py" $Manifest $Baseline $Output --takes 0 2
python "$Tools/score_myohand_occlusions.py" $Output
```

### Source checkouts

The example assumes that `$Mavis` points at the experimental checkout and that `$Manifest`, `$Baseline` and `$Output` are paths you selected. Use a fresh output directory. Set the take numbers to your own right-hand recordings. First create the baseline with the MaViS environment and its `scripts/benchmark_emg_occlusions.py`. Then use the Pose Studio desktop environment for the remaining commands.

```powershell
$env:PYTHONPATH = "$Mavis\src"
python "$Mavis\scripts\benchmark_emg_occlusions.py" $Manifest $Baseline --takes 0 2
# From the pose-studio root, with the desktop environment activated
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

## Experimental adaptation on a separate recording

Generate the ordinary within-recording predictions in `$Paired` and the
recording-disjoint predictions in `$HeldOut` using the procedure above.
Use the same two take indices, channels, calibration and manifest for both.
Use new external directories for `$Replay` and `$Analysis`. The examples
use takes 0 and 2. Substitute your own indices in all commands.

```powershell
python scripts/calibrate_myohand_replay.py "$Paired/take-2" "$HeldOut/take-0" "$Replay/take-0"
python scripts/calibrate_myohand_replay.py "$Paired/take-0" "$HeldOut/take-2" "$Replay/take-2"
python scripts/evaluate_hand_selector.py $Paired $HeldOut $Replay $Analysis --takes 0 2
```

The calibration uses ten disjoint 21-frame clips from the source recording.
It minimizes flexion error on the recorded angle trajectories, first choosing
feedback gain and target preview, then force scaling and activation time
scaling. These effective simulation parameters cannot identify an individual's
force capacity or tendon mechanics. The preview uses already predicted targets
inside the same gap. The ordinary live controller retains its original gain
and excitation bounds.

The selector learns digit-level fingertip error reduction from the source
take's out-of-fold predictions. It uses duration, digit identity, segment
length errors, fingertip motion and disagreement between predictions. For
each supported digit in a gap longer than 300 ms, it chooses the 50/50 blend
only when the estimated improvement exceeds 0.1 mm. This threshold is a
heuristic. A missing prediction anywhere in that chain preserves the current
track. All frames of a digit use one decision for the window.

The test take supplies the EMG and measured flanks for prediction. Only the
scoring step uses its optical targets inside the gaps. In the analysis CSV,
`all_mm` compares current, unconditional eligible blending and adaptive
selection across all scored fingertip samples. `whole_mm` restricts that
comparison to samples also available to both muscle simulations. The
`aligned` outputs add the optical endpoint residuals to the positions without
changing dynamics. Keep the calibration JSON, selection weights, activation
traces and all derived predictions outside Git.

## Outputs

`track.npz` holds optical references, native coordinates, masks via NaNs and names. Each `gap-*-fold-*.npz` contains the predictions and their frame indices. Each corresponding `muscle-*.npz` contains integrated timestamps, simulated joint angles, activations in `track.npz` muscle order and retargeted positions. Insufficiently observed windows have no simulated output. These archives contain participant data.

In `scores.csv`, `tip_mm` is Euclidean fingertip error and `flex_deg` is absolute error on the 14 flexion coordinates. Each group uses the same finite references for all included methods. `digit` permits partial hands. `whole` requires the muscle simulation as well. The two groups have different coverage. The angular reference itself comes from optical inverse kinematics. A low angular error does not establish accurate camera-space fingertip positions.
