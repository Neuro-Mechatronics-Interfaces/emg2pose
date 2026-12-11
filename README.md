# EMG2Hand

A research Python package for exploring the relationship between surface electromyography (EMG), muscle activity, and human hand and wrist movement using signal processing, machine learning, and musculoskeletal modeling.

This project is under active development.

## Quick start

Requires Python 3.10 or newer.

```bash
python -m pip install -e ".[dev,viz,xdf]"
pytest -q
emg2hand --help
```

Keep recordings, experiment results, and third-party model assets outside the repository.

## MyoHand desktop tracking

From the repository root, install the optional desktop dependencies with `python -m pip install -e ".[desktop]"`. The viewer uses MuJoCo 3.17.0 and the right-arm models from MyoSim 0.2.5.

```powershell
python scripts/live_myohand.py synthetic --landmarks --choose-model
python scripts/live_myohand.py udp
python scripts/live_myohand.py lsl --model myoarm
```

MyoHand is the default. Choose MyoArm in the picker or pass `--model myoarm` for a shoulder-to-fingertips model. Both accept the same wrist and finger stream. The synthetic demo opens and closes the fingers and rotates the forearm. The viewer displays camera controls and the **N** shortcut for setting a neutral wrist pose when using tracked orientation. Press **H** to hide or show the controls. Close the viewer to stop. Use `--dynamic` to follow the target with a virtual position controller through MuJoCo dynamics. The default displays the fitted kinematic pose directly.

With a live stream in kinematic mode, the viewer updates the model on new poses and refreshes viewer controls periodically between them. When MAVIS streams a newly selected person, the viewer clears the previous person's held joint targets and wrist calibration.

### Connect a tracker

Send one UTF-8 JSON packet per frame to UDP `127.0.0.1:50123`. For LSL, publish the same JSON as one string sample on a one-channel stream named `MyoHandPose`. Use `--stream` to select a different name. Both transports use a monotonically increasing `seq` and display the newest frame. After 0.5 seconds without a pose the viewer holds the last target.

```json
{"schema":"myohand.pose.v1","hand":"right","seq":42,"joints_rad":{"pro_sup_r":0.2,"flexion_r":0.1,"mcp2_flexion_r":0.6,"pm2_flexion_r":0.8,"md2_flexion_r":0.4}}
```

Use `joints_rad` for the shared MyoHand wrist and finger names. MyoArm maps these names internally. Omitted coordinates hold their last value. MyoArm starts with the shoulder and elbow fixed at its reference pose. Supply independent measurements as `shoulder_elv_r`, `elv_angle_r`, `shoulder_rot_r`, and `elbow_flexion_r` in `joints_rad` to move those joints when MyoArm is selected.

For optical input, include `landmark_order` with the value `wrist_thumb_index_middle_ring_little_21` and `landmarks_m`, a list with the wrist followed by four XYZ points per digit, from proximal to tip, in a right-handed tracker world frame. Use `null` for a missing point. A digit with at least two observed segments can still update the visible joints, while unobserved joints keep their previous values. The solver needs a calibrated palm frame and holds fingers when too few landmarks are visible.

For a wrist quaternion, send `wrist_wxyz` in place of the named wrist joints. This quaternion must rotate from the sensor’s local frame into the tracker world frame. The viewer subtracts the first neutral orientation. When landmarks and the quaternion arrive together, hold the palm and forearm at the model’s open neutral pose to align the two world frames. For quaternion input with named finger joints alone, supply the known tracker-world-to-MuJoCo-world rotation using `--tracker-to-model-wxyz W X Y Z`. A single tracked wrist orientation drives the model’s three available forearm and wrist coordinates as a combined visualization.

For a landmarks-only stream such as MAVIS, start the viewer with
`python scripts/live_myohand.py udp --model myohand --palm-orientation`.
Hold your hand open at neutral when the stream starts, or press **N** in the
viewer to re-zero it. The viewer derives palm orientation from the wrist and
the index, middle, and little finger knuckles. This drives the model's wrist
and forearm coordinates together. Separating anatomical wrist motion from
forearm rotation requires an independent forearm measurement. Explicit wrist
angles or a quaternion from the sender take precedence over the optical estimate.

Press **C** to compare the measured 3D hand with the simulated model in the
same view. The cyan landmarks use the fixed neutral alignment and share the
model's wrist position, so the overlay makes rotation differences visible
even when the hand moves through the capture space.

### Follow the shoulder and elbow with MyoArm

```powershell
python scripts/live_myohand.py udp --model myoarm --palm-orientation
```

For MAVIS, enable MediaPipe **Hands** and **Body** with calibrated cameras and
start its `mavis_to_myohand.py --myoarm` bridge. The bridge forwards the right
hand and right arm, with shoulders and hips for torso alignment. MyoArm also accepts this protocol
from other programs. A `myohand.pose.v1` packet can include
`body_landmark_order: "mediapipe_pose_33"` and `body_landmarks_m` with 33 XYZ
triples or null entries. Body and hand points should be from the same frame
and calibrated world axes. The body field works on its own for shoulder and elbow
tracking, or alongside the existing right-hand fields.

Both shoulders and at least one hip establish a torso frame. The right shoulder, elbow
and wrist determine the arm directions and elbow bend. Missing points leave
unobserved targets at their last pose. The simulator keeps its torso fixed.
In the desktop viewer, the visible shoulder blade and collarbone stay fixed to the
torso as the shoulder joint rotates the upper arm.
With `--palm-orientation`, hold your wrist neutral and press **N** with the palm
visible. Both viewers measure wrist rotation from the reconstructed 3D hand
using at least three noncollinear palm points shared with the neutral pose.
The body landmarks drive the shoulder and elbow in MyoArm. Wrist tracking
can start while the torso is occluded.
MyoArm follows flexion and extension, radial and
ulnar deviation, and forearm pronation and supination. The terminal displays
the signed optical angle estimates and identifies any model joint limit. Each
displayed joint stops at its own limit while the estimate can continue beyond it.
Separately measuring wrist motion and forearm roll requires forearm orientation tracking.
Explicit named arm targets take precedence over the optical arm fit.

The terminal's `pose … Hz` reports new poses applied per second. Use the
default kinematic mode for direct tracking, or add `--dynamic` to include the
virtual position controller's response.

For a UDP loopback test, start the viewer first and run the synthetic sender in a second terminal. For LSL, start the sender first so the viewer can discover it.

```powershell
python scripts/live_myohand.py send-udp --landmarks
python scripts/live_myohand.py send-lsl --landmarks
```

The dynamic mode uses an ideal virtual controller with muscle actuators disabled. It illustrates position following through the model’s mechanics.

### Muscle-driven MyoHand

```powershell
python scripts/live_myohand.py synthetic --muscle-driven --muscles
python scripts/live_myohand.py udp --muscle-driven --muscles
```

`--muscle-driven` uses 31 native MyoHand actuators to follow 14 finger flexion coordinates. The wrist has neutral support, and finger abduction and thumb CMC motion are free from direct control. The reference brakes to a hold when finger targets stop arriving. This mode accepts the same named angles and landmarks as the desktop viewer. Excitations and activations are model outputs from position feedback.

Run the six-second synthetic test or replay a single saved trial headlessly. The parent directory for `--output` must exist. Keep these outputs outside Git.

```powershell
python scripts/replay_muscle_hand.py
python scripts/replay_muscle_hand.py --input trial.npz --output replay.npz
```

The trial NPZ contains `time_s` in increasing seconds, `joint_names` as a Unicode array of MyoHand coordinate names, and `target_rad` as a sample-by-joint array of signed radians. The 14 controller coordinates are required in any column order: `mp_flexion_r`, `ip_flexion_r`, and `mcpN_flexion_r`, `pmN_flexion_r`, and `mdN_flexion_r` for digits 2–5. Use NaN for an unavailable command row. Optional `reference_rad` and boolean `reference_valid` carry the reference and its per-coordinate validity mask.

For a saved deployment examples NPZ, pass `--deployment-summary summary.json --trial ID` with `--input`; use the exact trial ID in the archive. Replay preserves the recorded time offsets and applies each target on the next native step. The output includes requested, bounded, and simulated angles, excitation and activation traces, and peak joint-limit excursion. Where reference labels are available, it compares the direct and simulated poses on common valid entries after a one-second warm-up. These experiments use generic MyoHand dynamics.

The offline retargeting workflow uses `scripts/prepare_ik_targets.py` for
palm-local optical targets, `scripts/biomechanics_phase.py` for the fixed
kinematic pilot, and `scripts/retarget_phase.py` for the pose and dynamics
audit. See each script's `--help` for the required inputs and run IDs.
`scripts/dynamics_smoothing_audit.py` compares candidate derivatives on the
same saved source frames. Outputs are model-relative estimates.

### Muscle paths and heat index

In MyoArm, press **1** for a translucent rib cage and upper spine, **2** to
switch between the full arm and a wrist close-up, **3** to cycle through muscle
path groups, and **4** to show the model's joint axes and angles. To try the
views with a simulated pose stream, run:

```powershell
python scripts/live_myohand.py synthetic --model myoarm
```

Enable **Show muscle and tendon paths** in the picker or pass `--muscles`. Enable **Color paths by estimated muscle use** or pass `--muscle-heat` to color paths from cool to warm as the model moves. The heat index uses smoothed pose derivatives and highlights tendons whose modeled pull aligns with the motion-related inverse-dynamics torque. It decays during a hold or after the stream stops. It is a unitless visualization. Measured temperature, muscle activation, and tendon force require separate evidence. The overlay works in both kinematic and dynamic view modes.
