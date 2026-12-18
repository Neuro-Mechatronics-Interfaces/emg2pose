# FaceEMG integration

FaceEMG's **Face Muscle_Viz** tab uses this checkout for facial replay,
electrode geometry, clock handling, signal projection, and anatomy. Install
Pose Studio in the FaceEMG environment or point `EMG2POSE_ROOT` at this
checkout. Existing sibling checkouts named `emg2pose` continue to work.

In **Recorded 3D**, open a prepared `*.json.gz` replay with its camera MP4.
Set `FACEEMG_REPLAY_DIRECTORY` to list prepared trials automatically. Run this
from the FaceEMG checkout to open the review without starting the camera.

```powershell
python mpipe/mediapipe_demo/run_landmark_muscle_demo.py --face-replay "C:\path\to\trial.json.gz"
```

The replay has the camera timestamps, 478 landmark positions per frame,
triangles, electrode IDs and measured placement, RMS on the EMG clock,
and the provenance of the time offset. For TMSi takes in the local review
folder, the viewer reads the sibling group's Poly5 headers to recognize
the 8-8-L routing family. The bundle's DEMUSE-derived labels determine
channel order. The first bank agrees with the vendor's 8-8-L table and the
second bank has a different recording order. The vendor lists an 8.75 mm
pitch for 8-8-L and 4 mm for the small textile. Each split half has a 4 × 8
lattice. The actual textile's label or a physical measurement takes
precedence if available.

Playback uses the recorded camera timestamps. Common-clock recordings require
one RMS row per frame. Separate-clock recordings supply `emgRate` (the RMS
series rate in Hz), `emgEnd` (duration in seconds) and `emgOffset` (camera
time of the first EMG sample). Outside the overlap the API returns NaNs.
The reader rejects reused channel indices, duplicate nonzero RMS banks,
invalid clocks and inconsistent dimensions. Check raw channel identities
before export. Distinct RMS values alone cannot establish correct wiring.

For an explicitly illustrative replay, supply a `geometryPreview` object
with a `reason` string and a `grid` object containing `rows`, `columns`,
`row_pitch_mm` and `column_pitch_mm`. The reader masks all activity in this
mode. Keep the labeled example separate from any measured electrode fit.

Enter the subject's distance between the outer eye corners for a measured
reference. The initial 90 mm value gives an estimated face scale. The
fit uses the recorded footprint's center and orientation and reports any
placement shift and pitch error. The camera cannot see individual pads beneath
the textile. Rotate either grid by 180 degrees if the connector orientation
indicates it. During large expressions the viewer keeps the calibrated
shape if the skin mesh would stretch adjacent pad spacing by more than
15 percent and reports the resulting gap from the tracked surface.

In **Live camera**, **Registered electrode activity** uses the FaceEMG
channel assignments and the detected marker's physical pitch and backing
dimensions. An incompatible footprint is omitted. The camera overlay
requires a compatible, visible marker and a connected, assigned EMG stream.

## Anatomy and signal interpretation

Set `FACEEMG_ANATOMY_DIRECTORY` to a local ArtiSynth Badin asset folder.
The sibling workspace default is `External_Resources/ArtiSynth-Badin-Face`.
The reader uses `face_muscles_CH_with_LLS.node`,
`face_muscles_topology_flynn.mac`, `badincranium.obj`, `badinmaxilla.obj`,
and `badinjaw.obj` from the ArtiSynth Models face geometry directory.
The published fiber paths supply 11 named muscle groups and augment the
landmark-based upper-face and other muscle shapes. The local layer represents
the fibers as tapered surfaces and retargets them to tracked landmarks.
Eyeballs include sclera, iris, and pupil and use the tracked iris direction.
The playback represents optical motion and regional surface RMS. The skin
depth and subject-specific registration are estimated from one camera.

- [TMSi grid variants and pitch](https://tmsi-artinis.squarespace.com/hd-emg-accessories)
- [ArtiSynth Integrated Face, Tongue, and Jaw](https://www.artisynth.org/Demo/IntegratedFaceTongueJaw)
- [Upstream ArtiSynth Models and license](https://github.com/artisynth/artisynth_models)
