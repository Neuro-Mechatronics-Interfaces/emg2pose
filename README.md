# Pose Studio

Pose Studio combines motion tracking, interactive anatomy, and wearable EMG analysis.
It includes the EMG2Hand research tools for hand and wrist modeling.

This project is under active development.

## Quick start

Requires Python 3.10 or newer. From a clone of
[pose-studio](https://github.com/Neuro-Mechatronics-Interfaces/pose-studio),
activate a fresh virtual environment and install the extras you need.

```bash
python -m pip install -e ".[dev,viz,xdf]"
pytest -q
emg2hand --help
```

For the desktop app, run `python -m pip install -e ".[studio]"` and then
`pose-studio`. The Python import is `pose_studio`. The previous `emg2hand`
imports and command remain available. See the [migration guide](docs/migration.md)
for existing environments and packages with legacy dependency requirements.

Keep recordings, experiment results, and third-party model assets outside the repository.

## Facial replay for FaceEMG

The [face visualization guide](docs/face_visualization.md) covers the Python replay backend,
electrode placement, synchronization and optional muscle atlas. The desktop controls live
in a separate FaceEMG checkout with the Recorded 3D tab. The backend also supports a
geometry-only preview with all signal values masked when the placement is unknown.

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

In the MAVIS multi-camera dashboard, enable **Body** with calibrated cameras.
Use MediaPipe or, on builds with the optional RTMPose backend, select RTMPose.
Enable UDP streaming,
then run `python examples/03_streaming/mavis_to_myohand.py --myoarm` from the MAVIS
checkout. Enable **Hands** to include wrist and finger tracking. The bridge forwards the right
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

For an offline comparison against the experimental MaViS hand blackout model, see
[predicting joint angles and replaying muscle dynamics](docs/myohand_occlusions.md).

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

### Pose Studio desktop and streamed landmarks

On Windows, double-click **Run_Pose_Studio.bat** or run `pose-studio` in
the activated project environment. Closing the desktop window releases the
local HTTP and UDP ports. The window uses WebView2. For a browser-only session
run `.\scripts\live_upper_body.ps1` and open [Pose Studio](http://127.0.0.1:8765/).
Use one launcher at a time. Set `EMG2POSE_EXO_VIEWER` to the Exo folder containing
`viewer.js` and `demo/export_myohand.py` if it isn't discovered automatically.

For recorded experiments, select **Playback → Open session** and choose a
prepared Pose Studio v1 JSON or JSON.gz file. Sleeve scenes open a linked
inspector. The **Controls** button opens the side panel on smaller screens.
Camera capture and UDP senders can be offline during playback.

For a new checkout, run these commands from the project root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[studio]"
.\.venv\Scripts\python.exe scripts/setup_makehuman.py
.\.venv\Scripts\pose-studio.exe
```

**Skin · Male** uses the [MakeHuman CC0 graphical assets](https://github.com/makehumancommunity/makehuman/blob/a8bc2d54ff0ac92e78ff71431b1023eda42bf482/LICENSE.md).
The setup script verifies the pinned files against `models/manifests/makehuman.json`
and stores them in the sibling `External_Resources` folder. The fit averages
the three adult male base targets and applies 35% of the athletic shape target.
The full-body MyoSim composition includes the torso and both articulated arms.
The shorts use a fitted surface material with a printed waistband. The logo
comes from the sibling `MindRove-EMG/nml/assets/NML_logo.png` when available.
No lab or third-party artwork is bundled in this repository.

Use **Body regions** to isolate the head and neck, torso, arms or legs.
Choose **Skin + skeleton** to check the fitted surface against the bones.
**Fit view** uses the sacrum as the horizontal center for the male avatar.
Enable **Inspect physical depth** and raise skin opacity to check for protruding
bones. The surface is fitted in the reference pose and follows the same rig
as the skeleton. Some intersections are possible during joint motion.
**Muscles** shows illustrative muscle volumes on the skeleton and is the
fallback when MakeHuman assets are absent.
The male avatar uses the same animated biceps, triceps, oblique and abdominal
routes as the muscle layer, even with muscles hidden. The waist tapers between
the pelvis and lower ribs. Upper-arm fullness follows the modeled belly widths
as the elbow bends. These are illustrative proportions, independent of measured
EMG, strength or individual anatomy.
Use **Skeleton** to inspect joints, **Tendon paths** to trace the modeled paths,
or **Combined** to see the paths through translucent muscles. These controls
also work in manual pose mode and the simulated full-body replay.

Any compatible sender can stream one UTF-8 JSON packet per frame to
`127.0.0.1:5011` by default. Use `schema` set to `rig_pose.v1`,
`coordinate_space` set to `calibrated_world_meters`, `timestamp_clock` set to
`perf_counter` and a strictly increasing numeric `timestamp` in seconds.
Send `body_landmarks_m` in MediaPipe's 33-point order and/or
`hand_landmarks_m` with anatomical `left` and `right` arrays of 21 points each.
Each point is an [x, y, z] triple in the same calibrated world frame in metres.
Use JSON null for missing points. An optional `subject_id` string identifies
the tracked person and resets the fit when it changes.

Existing MAVIS senders can keep using `mavis.rig_pose.v1`. Enable **Body**,
**Hands** and **UDP**, choose **Both hands** under **Broadcast Hand**, and
stop any bridge already listening on the same port.

Select **Streamed** and face forward. The first valid frame sets neutral.
Use **Set neutral head and torso** while standing comfortably and looking straight ahead.

- Show both shoulders and both hips for torso rotation around the sacrum.
  For a tighter crop, show both ears and shoulders at calibration. This holds
  pitch fixed and follows the shoulder line. Recalibrate with hips visible to
  restore pitch tracking.
- The first usable face sets the head reference. Nose, eye, ear and mouth points
  estimate head rotation relative to the torso. The renderer shares this rotation
  between the skull and cervical spine. These are visual pivots on a fixed-neck rig.
- Shoulder, elbow and wrist landmarks drive each shoulder and elbow. Each
  21-point hand in `hand_landmarks_m.left` or `.right` supplies palm orientation
  and finger directions. The model estimates combined wrist and forearm motion.
  Finger fitting can continue when only the hand is visible. Missing digits
  hold their prior pose. Whole-body translation is fixed.
- The relaxed starting and reset pose uses slightly bent elbows and knees,
  separated feet and gently curled fingers. The generic proportions and rest
  angles are illustrative. Tracking replaces observed joint angles.
- Hip, knee and ankle points estimate hip flexion, adduction and knee bend.
  Leg angles hold through missing observations. Pelvic rotation follows the torso.
  Foot contact, ankle angles and hip twist are not independently solved.
- Missing observations hold the affected motion. The stream displays a pause
  after 0.6 seconds without a fresh packet. Changing subject ID resets the fit.
  The viewer keeps the latest sample in memory and does not record landmarks.

### Explore the upper body and full body

```powershell
python scripts/anatomy_viewer.py --physics --output build/myosim-upper-body
python scripts/anatomy_viewer.py --physics --model full --output build/myosim-full-body
```

Open the generated `index.html` in a WebGL2 browser. The upper-body composition includes both articulated arms and hands, the muscled torso, and the rigid skull and cervical-spine meshes. The full-body composition adds the legs. Use the layer controls to inspect tendon paths and individual regions. `--physics` uses virtual pose control through MuJoCo dynamics before export. The page plays the resulting trajectory and uses the viewer assets from the sibling `NML_Hand_Exo` checkout.

### Interactive Pose Studio

The Session controls sit above the **Controls** and **Settings** tabs.
Use **Controls** for display layers, manual joint controls and playback.
Camera and **Fit view** stay above the model. **Settings** includes four panels.

- **Stream connection** remembers the applied UDP port and whether the listener
  is enabled. **Disconnect** keeps the port for next time. If the saved port is
  busy at launch, choose a free port in Settings. A failed change leaves the
  working listener in place. An explicit `--stream 5012` (legacy alias `--mavis 5012`) overrides the saved
  connection for that launch.
- **Rigged avatars** imports a skinned humanoid. Choose **Active avatar** to
  swap surfaces while keeping the current pose, calibration and UDP connection.
  The last selection opens automatically, including **Studio default**.
  **Remove** deletes the library copy and restores the default. Your original
  file stays untouched.
- **Custom model** opens a standalone STL or attaches a rigid mesh to a
  tracked part. Select the original units, then enter translations in mm and
  rotations in degrees. Attachments clear on scene changes. STL has no skin
  weights or joint rig.
- **Movement and replay** opens version 1 scene JSON or JSON.gz and joint-angle
  CSV clips. **Try example** plays an elbow exercise using the CSV reader.
  For your own CSV use `time_s` followed by the joint names shown in Settings.
  Supply 2–240 increasing timestamps starting at zero and angles in degrees.
  Unspecified joints start in the standing pose. The local service evaluates
  the angles and returns a replay without writing the uploaded data to disk.
  The latest imported movement and standalone mesh remain available in
  **Playback** until the page reloads or closes.

#### Rigged avatar requirements

Use a self-contained glTF 2.0 binary with Mixamo names or VRM 0/1 humanoid
metadata. Export one neutral A- or T-pose character with triangle meshes,
up to four influences per vertex, and embedded PNG/JPEG base colors on UV0.
Limits are 64 MiB, 250,000 vertices, 400,000 triangles and 64 materials.
Disable mesh compression. Include hips, spine, head, both arms, wrists,
thighs, shins and feet, plus three weighted joints for each of ten digits.
The importer derives scale and left/right axes from the bind skeleton and
fits the surface to the MyoSim joint positions. Unmapped child bones follow
their nearest mapped ancestor. Unskinned accessories, facial expressions,
spring physics, custom shaders and animation tracks are not imported.

Select **Streamed** and send calibrated body and bilateral hand landmarks.
Legs follow the hips and knees. Feet follow the lower legs. Head rotation
uses face landmarks, and each hand uses its own wrist and finger landmarks.
Missing observations hold the last pose. Avatar switching is available on
the live and manual body and compatible full-body replays.

The desktop and browser viewers share a local library. In a source checkout
it lives at `../External_Resources/PoseStudio/library.sqlite3`. Installed
copies use the local application data folder. Set `POSE_STUDIO_HOME` to
choose another directory. The library keeps original GLB and VRM bytes,
display names, the last avatar selection and stream connection settings.
Identical files share one entry. Only the selected model loads at startup.
Re-import any avatars used only in older, session-only versions once.
Landmark streams, calibration, STL attachments and motion clips are excluded.

Install the desktop dependencies above and place the NML_Hand_Exo checkout next to
pose-studio, or set `EMG2POSE_EXO_VIEWER` to its `viewer` directory. The exporter imports
Python helpers from that checkout. The renderer integration was tested with Exo
revision `62e81f5`. Pose Studio runs from the source checkout.

Start the local studio with a simulated full-body clip, or add a recording.

```powershell
python scripts/pose_studio.py
python scripts/pose_studio.py --recording path/to/landmark_orientation.npz --trial 114
```

Open `http://127.0.0.1:8765/` in Edge or Chrome. The studio starts on the recorded hand and wrist replay when a recording is supplied. Use **Clip** to switch recordings, then scrub the timeline or slow playback.

Add `--arm-recording path/to/clip.npz` to start on a synchronized right-arm replay. The archive needs a scalar text `label`, `time_s` in capture seconds, and `body_landmarks_m` and `hand_landmarks_m` arrays with 33 MediaPipe body and 21 right-hand points per frame, respectively, in the same calibrated metre frame. Use an evenly sampled continuous clip with both shoulders, the right elbow, at least one consistent hip, and all 21 hand points including the wrist. **Clip** switches between the 4 Hz zero-phase Butterworth replay and the same optical inputs without the added filter. Both drive the MyoArm inverse kinematics and show the raw cyan landmark overlay registered at the right shoulder.

**Manual** exposes named MyoSim finger, wrist, forearm, elbow, and shoulder joints on each side. The browser asks the loopback MuJoCo process to evaluate forward kinematics for each pose. The studio uses joint angle sliders in native model ranges. The recorded overlay and browser assets stay on the machine serving the app.

**Anatomy layers** has visibility and opacity controls for the skeleton regions, muscle volumes, musculotendon paths, passive tendons, and tracked landmarks available in each clip. The muscle surfaces use distinct belly shapes and thinner attachments along the native MyoSim paths. Their dimensions and thickness changes are illustrative.

The male and female MyoVerse upper-body skins share a defective neck binding.
Leave both disabled until the neck deformation is repaired and validated.
Pose Studio ignores those surfaces in existing replays as well. Hand clips
and sleeve projection can still use isolated arm geometry. Use `--skin-avatar`
to specify the local MyoVerse GLB for those arm-only surfaces.

Supply `--sleeve-recording path/to/sleeve-overlay.npz` alongside `--arm-recording` to render a synchronized forearm sleeve. **Strip placement** shows the CAD pattern by strip and **Recorded RMS** colors the contacts using recorded EMG magnitude on a fixed scale. The wrist defines the axial origin, the elbow sets the proximal axis, and the neutral brachioradialis route anchors the middle strip. Contact and backing vertices are cast onto the skin and move with the same triangles as the arm bends and twists. The default fit centers the sleeve between wrist and elbow, with equal strip-center spacing around each modeled cross-section. Use `--sleeve-wrist-offset-mm` and `--sleeve-roll-deg` to apply measured placement offsets. The Session 9 overlay uses nominal pad order for Port A pending a recording-specific wiring check. Keep the derived overlay and participant data outside Git.

Use `--sleeve-placement path/to/placement.json` to load a video-derived fit for the same arm archive. The fit transfers the observed sleeve endpoints as fractions of the wrist-to-elbow interval and adjusts ring rotation along the forearm. The modeled spacing still uses the CAD strip geometry where the backing is hidden.

#### Linked sleeve review

Select a dot in the 3D view, on the flat map or in the channel list. The
white highlight identifies the selection. Gray contacts and breaks in traces
indicate unavailable samples. The flat map uses the original CAD coordinates
when present. Older scenes without those coordinates show acquisition order.
Measured RMS uses a fixed µV scale. **Interpolated RMS** shades the backing
using up to three nearby contacts on the closest strip within 18 model mm,
weighted by inverse squared distance. It leaves unsupported or invalid
neighborhoods gray. Muscle shapes and tendon paths show model geometry.

Click or drag a trace to seek. Frame buttons step between camera samples.
Use **Next valid signal** to jump over missing EMG. Between captures the
viewer interpolates RMS only when both endpoints are valid. The sleeve median
uses valid contacts at each capture. The optical tip gap uses the thumb and
index landmarks before model fitting. A dotted trace and * flag reconstructed
tips. **Follow forearm** tracks the elbow–wrist axis. **Fit view** restores
the scene camera. For a camera-fitted sleeve, check both the fit evidence
and the independent pad assignments before interpreting spatial patterns.

To create a reusable session from a prepared take, run the following from
the checkout with the original arm skin available. Choose a new destination
outside Git. For a continuous short clip use the corresponding
`--arm-recording`, `--sleeve-recording` and `--sleeve-placement` options.

```powershell
python scripts/pose_studio.py --full-recording ../Data/timeline.npz --full-sleeve-recording ../Data/sleeve.npz --full-sleeve-placement ../Data/placement.json --export-session ../Results/take.pose.json.gz
```

Optional scene data lives in `inspection`. All per-frame vectors follow
`times` exactly and use JSON null for missing values. Keep the session and
any embedded camera imagery private.

- `frameIds`, `gapMm` and `estimated` describe camera IDs, optical tip distance
  and reconstruction flags. `timing` describes clock evidence and filtering.
  Trial markers in `events` use `label` and `time` in replay seconds.
- Each entry in `tracks` has a `name`, `units` and `values`. Add `prediction`
  and `model` to compare paired predictions, sharing a vertical scale and
  showing absolute error. Supply values only at matching, valid evaluation
  frames. Use **Next matched interval** to find them.
- `cameras` stores labeled camera observations with a zero-based scene
  `index`, base64 `jpeg`, optional `pixelScale` and `points`. Each point has
  a `name`, `observed` and `projected` pixel pair in original crop coordinates.
  `fitNote` describes calibration and whether frames were held out.
- `native` can describe contiguous Intan RHD chunks with 32-bit counters
  followed by channel-major unsigned 16-bit samples. Set `rateHz`, `gainUv`,
  zero-based `columns` in sleeve order, verified `interval` in seconds, and
  camera seconds = `offset + counter * step`. Each chunk requires `file`,
  `sha256`, `first` counter, `header` and `block` byte sizes, `samples` per
  block and `blocks`. **Link native EMG** checks file hashes and counters
  locally, with a 512 MiB total limit. The native lane rescales to the
  visible interval and preserves sample extrema when zoomed out.

Use `--full-recording path/to/timeline.npz` for an entire captured take, or `--full-scene path/to/timeline.json.gz` for an already-baked replay. The full take becomes the initial clip. Its playback status reports when joints hold their last pose, the torso uses a reference, or hand points come from reconstruction. For a live bake, `--full-sleeve-recording` and `--full-sleeve-placement` accept matching full-take sleeve data.
