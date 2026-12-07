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

MyoHand is the default. Choose MyoArm in the picker or pass `--model myoarm` for a shoulder-to-fingertips model. Both accept the same wrist and finger stream. The synthetic demo opens and closes the fingers and rotates the forearm. Press **N** in the viewer while holding a neutral pose to reset quaternion calibration. Close the viewer to stop. Use `--dynamic` to follow the target with a virtual position controller through MuJoCo dynamics. The default displays the fitted kinematic pose directly.

### Connect a tracker

Send one UTF-8 JSON packet per frame to UDP `127.0.0.1:50123`. For LSL, publish the same JSON as one string sample on a one-channel stream named `MyoHandPose`. Use `--stream` to select a different name. Both transports use a monotonically increasing `seq` and display the newest frame. After 0.5 seconds without a pose the viewer holds the last target.

```json
{"schema":"myohand.pose.v1","hand":"right","seq":42,"joints_rad":{"pro_sup_r":0.2,"flexion_r":0.1,"mcp2_flexion_r":0.6,"pm2_flexion_r":0.8,"md2_flexion_r":0.4}}
```

Use `joints_rad` for the shared MyoHand wrist and finger names. MyoArm maps these names internally. Omitted coordinates hold their last value. MyoArm starts with the shoulder and elbow fixed at its reference pose. Supply independent measurements as `shoulder_elv_r`, `elv_angle_r`, `shoulder_rot_r`, and `elbow_flexion_r` in `joints_rad` to move those joints when MyoArm is selected.

For optical input, include `landmark_order` with the value `wrist_thumb_index_middle_ring_little_21` and `landmarks_m`, a list with the wrist followed by four XYZ points per digit, from proximal to tip, in a right-handed tracker world frame. Use `null` for a missing point. Incomplete digits hold their last pose. The solver matches finger segment directions to the model, so fit depends on landmark correspondence and visibility.

For a wrist quaternion, send `wrist_wxyz` in place of the named wrist joints. This quaternion must rotate from the sensor’s local frame into the tracker world frame. The viewer subtracts the first neutral orientation. When landmarks and the quaternion arrive together, hold the palm and forearm at the model’s open neutral pose to align the two world frames. For quaternion input with named finger joints alone, supply the known tracker-world-to-MuJoCo-world rotation using `--tracker-to-model-wxyz W X Y Z`. A single tracked wrist orientation drives the model’s three available forearm and wrist coordinates as a combined visualization.

For a UDP loopback test, start the viewer first and run the synthetic sender in a second terminal. For LSL, start the sender first so the viewer can discover it.

```powershell
python scripts/live_myohand.py send-udp --landmarks
python scripts/live_myohand.py send-lsl --landmarks
```

The dynamic mode uses an ideal virtual controller with muscle actuators disabled. It illustrates position following through the model’s mechanics.

### Muscle paths and heat index

Enable **Show muscle and tendon paths** in the picker or pass `--muscles`. Enable **Color paths by estimated muscle use** or pass `--muscle-heat` to color paths from cool to warm as the model moves. The heat index uses smoothed pose derivatives and highlights tendons whose modeled pull aligns with the motion-related inverse-dynamics torque. It decays during a hold or after the stream stops. It is a unitless visualization. Measured temperature, muscle activation, and tendon force require separate evidence. The overlay works in both kinematic and dynamic view modes.
