# TurtleBowl sim audit

*Audit of `main` @ 3264ebc, 2026-11-27. Scripts are in `audit/scripts/`, raw numbers in `audit/data/`, figures in `audit/figs/`.*

**Evidence tags.** Each finding says how I know it:
- **[ran]**: I ran an experiment; the script is named.
- **[reasoned]**: worked out from geometry, physics or datasheets, not run.
- **[suspicion]**: plausible, but I did not confirm it.

## TL;DR

1. **At the ram's ball speed (~0.2 m/s), the floor decides where the ball goes, and the sim models a perfectly level floor.** A sideways tilt of **0.1°** (1.7 mm per metre) moves the ball **14–20 cm** at the head pin over 1 m. That is more than half the 25 cm lane. Whether the ball reaches the pins at all depends on one unmeasured number, the rolling resistance: Crr ≈ 0.003 is the cutoff for 1 m. **[ran]**
2. **The real camera can't see what the sim's camera sees.** The sim assumes a camera tilted 15° *down* at 9.5 cm. The real one is tilted 8° *up*, at an unknown height. At a 12 cm mount it loses the 2" ball **0.45 m** before the lens, and the planner's run-up CHECK step looks at a ball the camera can't see. **[ran]**
3. **Ranging off the floor, which is all we have without a depth camera, is fragile at lane distances.** At 1 m, a 1° pitch error gives 16 cm of range error. Using the robot's default `/camera_info` gives about 1.2 m. The Lab 6 calibration is badly conditioned: an equally good re-fit moves the principal point by 66 px, which is about 5° of ray direction. **[ran]**
4. **The sim is built at about 2× the proposal's scale**: a 10 cm ball and a 52 cm-wide rack, against a 2" ball and a 25 cm lane. The README's pin counts, camera-cover result and planner tolerances all come from that geometry. At the proposal's scale a 0.21 m/s ball knocks down **0–5 pins and never strikes**. **[ran]**
5. **The ROS sim stack doesn't run on Humble.** It crashes on the first `CameraInfo` publish. After a two-line patch, 0 of ~79 camera frames reached a subscriber and the bowler ended in `FAILED` 2 out of 2 times. The README's closed-loop success numbers come from a non-ROS harness that uses a depth camera we don't have. **[ran]**

The headline numbers in the README **do reproduce**: every speed matches to 3 decimals, and pin means match within ±0.2 (table in the appendix). The problem is what they describe, not whether they are repeatable.

---

## 1. Things to pay attention to (ranked by how much they could change a decision)

### #1 The floor, not the robot, sets the ball's path. Decides: lane location and orientation, lane length, possibly the actuator
![slope](figs/fig_slope_rolling.png)

- **What happens.** The ram releases the ball at about the robot's speed. The ball then rolls at ~0.21 m/s (sim) and takes 5 s or more to cover 1 m. Over that time even a tiny sideways gravity component builds up.
  - The 2-D rolling model and MuJoCo with tilted gravity agree: 0.1° gives 15 cm in MuJoCo and 16 cm from the ODE at Crr 0.002.
  - Lateral drift scales roughly with 1/v². At 0.3 m/s the same slope costs about 7 cm, and at 0.5 m/s about 2 cm. **[ran: `physics_checks.py c cm`]**
- **Reaching the pins.** Distance rolled on a level floor is d = v²(1+k)/(2·Crr·g).
  - At 0.21 m/s: about 1.7 m at Crr 0.002, 0.69 m at 0.005, 0.35 m at 0.01.
  - A 0.1° slope *along* the lane changes the distance by a factor of 2 to 8 at Crr 0.002 (0.76 m uphill, 11 m downhill). **[ran]**
- **What the repo assumes.** It uses a rolling-friction length of 1e-4 m (`scene.py:29`), which is Crr 0.002 for its 10 cm ball. The same length on a 2" ball is Crr 0.0039, which no longer reaches 1 m. MuJoCo's rolling model matches the textbook formula to 4 digits, so the *model* is fine; the *number* is a guess. **[ran: `physics_checks.py b`]**
- **What to do.**
  - Measure the slope where the lane will go, and lay the lane along the fall line, downhill toward the pins. That turns sideways drift into extra distance.
  - Build the planner's ball model as straight line + slope + Crr fitted from a few real rolls, not the proposal's straight-line path.
  - If the actuator is still open: everything that raises launch speed reduces this sensitivity quadratically. That is the strongest physical argument for a stored-energy launcher. I am **not** carrying over the README's kicker recommendation, which came from a different framing; this is the reason the question matters.

### #2 Camera: up-tilted, low, height unknown; ball out of view for the final approach. Decides: camera mount/aim, perception approach, run-up design
![blind zone](figs/fig_blind_zone.png)
![views](figs/fig_camera_views.png)

- **The blind zone.** With the measured +8.12° tilt and the Lab 6 intrinsics:
  - the floor first appears **0.45 m** (h = 12 cm) to **0.57 m** (h = 15 cm) ahead of the lens;
  - the 2" ball is completely gone inside 0.26–0.37 m.
- **The planner's CHECK step.** It looks at the ball from 0.40 m ahead of the axle, which is 0.285 m from the lens if the Lab 4 x = 0.115 is right. The ball is fully in view there only if the lens is below about 7 cm (`planner.py:47-50, 279-303`).
- **The sim's camera.** At 15° down and 9.5 cm (`scene.py:61,187-194`), it sees the ball down to 0.12 m. So in sim the "look again just before the run-up" step always works; on the robot it will mostly see nothing.
  - When that happens, `CHECK` silently falls through to `STRIKE`, because `b is None` skips the correction. **[ran: `camera_geometry.py`; reasoned for the planner behavior]**
- **Field of view and lens.** The sim uses a Pi Camera v2 FOV (fovy 48.8°). The real webcam's vertical FOV from Lab 6 is ~40°, with a principal point offset of (−49, −37) px. MuJoCo cannot model an off-center principal point; my renders emulate it by rendering larger and cropping.
- **What to do.**
  - Ask whether the camera can be re-aimed downward. Tilting it down by 10° roughly halves the blind zone: the floor becomes visible from 0.26 m instead of 0.46 m at h = 12 cm.
  - Otherwise, do the final alignment open-loop from odometry/IMU, using the ball position measured at ≥ 0.6 m.
  - Treat "lose the ball at 0.3–0.5 m" as a design input.

### #3 Without depth, floor-plane ranging needs a better calibration than we have. Decides: how pins and ball are located
![ranging](figs/fig_ranging_errors.png)
![calibration](figs/fig_calibration.png)

- **Error budget at h = 15 cm, ball 1 m away:**
  - 1° pitch error → **16 cm**; 1 cm height error → 8 cm. A single pin spacing is 7.3 cm.
  - The robot's default `/camera_info` (700, 320, 240) instead of the Lab 6 K → **116 cm**. `config/real.yaml:6` sets `use_camera_info: true`, so this is exactly what the real launch would do.
  - Copying the 8.12° into `real.yaml`'s `cam_pitch_deg` → **71 cm**. The repo's convention is positive = *down* (`perception.py:31-35`); `lab_ref/common.py:22` uses positive = *up*.
  - Ignoring lens distortion → only ~2 cm.

  **[ran: `camera_geometry.py`]**
- **The Lab 6 calibration is under-constrained.** I re-detected the corners in 20/24 frames and re-ran `calibrateCamera` on the same 17 images it used. RMS is identical (0.726 vs 0.725 px), but the principal point is (337, 248) instead of (271, 203).
  - Bootstrap 5–95%: cx 288–348 and cy 209–257, with k3 anywhere from −5 to +21.
  - No checkerboard corner sits below v = 405 px. That bottom band is exactly where the ball and pin feet appear.
  - Because cy trades off against pitch (37 px ≈ 3.2°), the staff's 8.12° tilt is only meaningful together with whatever K was used to measure it. **[ran: `calib_check.py`]**
- **What to do.**
  - Don't compose K + mount + pitch + height. Tape ≥ 8 marks at known floor positions in the robot's view and fit a floor homography directly. This also measures the "unknown height."
  - For pins, don't range at all. Project the 10 known spot positions into the image using the backstop tags, and classify each spot as standing or fallen.
  - For heading relative to the lane, use the *bearings* of the two tag centers. A single tag's orientation at 1.3 m (~70 px wide) is noisy and ambiguous. **[reasoned]**

### #4 Scale: the sim's rack and ball don't fit the proposal's lane, and pin counts don't transfer. Decides: pin design, scoring expectations
![geometry](figs/fig_lane_geometry.png)

- **The mismatch.** The sim uses ½-scale pins with 15.2 cm spacing; the rack is 52 cm wide, so 6 of 10 pins would sit outside a 25 cm lane. The ball is 10 cm and 250 g.
- **The proposal is internally consistent at about ¼ scale.** A 0.24-scale rack is 7.3 cm spacing and 24.8 cm wide, and a 2" ball is a regulation ball at ¼ scale. **[reasoned]**
- **Pin action at the proposal's scale** (my rebuild in `auditlib.Proposal`, ball arriving at full 0.21 m/s):
  - 6 g pins: 1–5 down;
  - 12 g pins: 1–3 down;
  - 30 g pins: 0–2 down;
  - no strikes anywhere in 21 offsets × 3 masses.
- **Arrival speed.** At 0.16 m/s and Crr 0.002 the ball arrives too slowly to topple anything, and at 0.12 m/s it never arrives. **[ran: `pin_action.py`]**
- **Physical reading.** At these speeds struck pins tip in place rather than flying into their neighbors. Roughly, only pins the ball touches fall. **[reasoned]**
- **Trust level.** Low for exact counts: they jump with 1 cm of offset, restitution and pin friction are unknown, and the README's own seeded runs drift ±0.2 pins between MuJoCo versions. The trend is more trustworthy: light pins with narrow bases, few pins per ball, and the score dominated by the ball's path.

![pins](figs/fig_pin_action.png)

### #5 Aim = robot heading at contact (good news for the flat bumper). Decides: heading accuracy budget, run-up length
![contact](figs/fig_contact.png)

- **Flat bumper, 2" ball** **[ran: `contact_checks.py`]**:
  - ±5 cm of lateral offset changes launch heading by only ±0.7°, and the robot yaws ~0.03°. The "off-center hit turns the robot" hunch is **killed** for a 60 g ball.
  - The ball goes where the robot points at contact, within about 0.5°. If the heading loop hasn't settled (starting 4° off, 12 cm run-up), the ball leaves at the residual angle (2.1°).
  - 1° of heading = 1.75 cm at 1 m, so the system needs ≲ 1° heading relative to the *lane*, not just relative to odometry.
- **The repo's ram is not a flat bumper.** The 10 cm ball is hit by the camera box 3.2 cm above its center, or by the cover's bottom edge 1.5 cm above center (`scene.py:185-203`). Launch direction is erratic with offset: 2 cm gives 9.6° and 4 cm gives 1.5°. The planner's "2 cm offset glances off" comment and 8 mm `ram_check_tol` (`planner.py:49, 269-270`) are tuned to that artifact.
- **Bumper height.** It's forgiving: the bottom edge can sit anywhere from 0.5 to 3.8 cm. At 4.5 cm the ball wedges under the bumper.

### #6 The ROS stack is not yet exercised against anything resembling the real robot. Decides: software plan for next week
- **Humble crash.** `mujoco_bridge.py:152-153` assigns Python ints into `CameraInfo.r` / `.p`. Humble's message setters reject that, so the bridge dies on its first camera publish. The README says "Jazzy (Humble should also work)"; it doesn't. **[ran]**
- **Images don't get through.** With that patched (scratch copy only):
  - a BEST_EFFORT subscriber received **0 of ~79** raw 640×480 frames in 20 s;
  - perception processed fewer than 50 frames in 66 s;
  - the bowler went `SCAN → FAILED` in 2/2 runs, the second with no other CPU load;
  - the sim ran at 0.4× real time on this 8-vCPU VM. The middleware was the default `rmw_fastrtps_cpp`. **[ran]** The root cause is likely large best-effort messages getting dropped. **[suspicion]**
  - Even when frames arrive, the ball is in the sim camera's FOV at only 1 of the 10 SCAN headings from the default start. **[ran]**
- **Real interface mismatches** **[reasoned, from your facts + `/opt/ros/humble/share/turtlebot3_bringup`]**:
  - Camera topics: `launch/real_bowling.launch.py:25-26` defaults to `/camera/image_raw` and `/camera/camera_info`. The robots publish `/image_raw` or `/<robot>/image_raw`.
  - Wrong defaults in `config/real.yaml`: 15° *down* (`:12`), `ball_radius 0.05` (`:14`), `cam_z 0.095` (`:10`).
  - `tools/calibrate_pitch.py:24` only searches 0–35° down, so it cannot find the real −8°.
  - Perception never undistorts (`perception_node.py:85-88`).
  - The sim publishes no `base_link→camera` TF and no `/imu` or `/scan`.
  - Sim odometry is encoder-only. Humble's `burger.yaml` sets `odometry.use_imu: true`.
  - The real launch has no namespace argument.
- **Clocks.** The bowler's stale-odom check compares the workstation clock with Pi odom stamps (`bowler_node.py:96-98`). The planner's settle window compares image stamps with bowler-clock state times (`planner.py:165-175`). With unsynced clocks the robot never moves, or detections are never or prematurely accepted. **[reasoned; check `date` on both]**
- **Bandwidth.** Raw 640×480 rgb8 at 10 Hz is ~74 Mbit/s over lab WiFi. Use `image_transport` compressed (the perception node supports `compressed:=true`) or run detection on the Pi. **[reasoned]**

### #7 Hard stop after the hit can put the bumper on the floor. Decides: bumper clearance, braking profile
- After the hit, the sim robot stops abruptly (Humble `burger.yaml`: `profile_acceleration: 0`, i.e. no ramp). The result depends on where the center of mass is:
  - **COM 3.2 cm behind the axle** (repo's assumption, `scene.py:266-270`): pitches 0.7–3.3° nose-down, worse with heavier bumpers.
  - **COM on the axle** (the URDF's inertial origin): nose-dives ~8°, and a 1 cm-clearance bumper hits the floor for any bumper mass.
- **What to do.** Ramp the stop in software, and measure the COM. **[ran: `contact_checks.py` brake]**

### #8 Top speed depends on the battery
- The sim robot never reaches 0.22 m/s; it saturates at 0.210 because commanded wheel speed ≈ motor no-load speed (`sim.py:40`).
- At the XL430 datasheet no-load speed for 11.1 V (57 rpm), it does 0.186 m/s. Roll distance scales with v², so that is **−22%**.
- In the DR trials, ram ball speed tracks the no-load-speed knob (r ≈ +0.75). **[ran: `physics_checks.py d`; datasheet figures from memory, check the e-manual]**

---

## 2. Unverified assumptions and how much they matter

| Assumption (where) | Value used | Status | Sensitivity of conclusions |
|---|---|---|---|
| Floor is level (`scene.py:261`) | 0° | never measured | **Dominant.** 0.1° sideways → 14–20 cm at head pin; 0.1° along lane → roll distance ×0.5 to ×8 |
| Ball rolling resistance (`scene.py:29`) | 1e-4 m (Crr 0.002 for a 10 cm ball) | guess | **Dominant.** Crr > 0.003 → a 0.21 m/s ball doesn't reach 1 m |
| Ball / pins (`scene.py:26-35`) | 10 cm, 250 g; ½-scale 60 g pins | contradicts proposal | Changes everything about pin action and camera contact; see #4 |
| Restitution "calibrated with a drop test" (`scene.py:39-42`) | dampratio 0.2 | **circular**: measures the solver, not plastic | e is 0.44–0.79 depending on dampratio *and speed* (0.51 at 0.2 m/s, 0.66 at 0.5 m/s). Ram launch speed is insensitive (≈ robot speed); pin counts are sensitive |
| Camera pose (`scene.py:61,187`; `config/real.yaml:8-12`) | 15° down, 9.5 cm, x 4.5 cm | contradicts staff measurement (+8.12° up) | **Dominant** for perception; see #2–#3 |
| Camera x offset (`lab_ref/common.py:21`) | 0.115 m, z = 0 | copied from Lab 4, z = 0 is impossible (lens at base_link height) | Blind-zone distance shifts 1:1 with x; anything using `T_BASE_CAM` for floor geometry is wrong |
| Camera height | — | unknown | Blind zone 0.38–0.76 m over h = 10–20 cm; range error ∝ height error |
| Intrinsics | sim: perfect pinhole; real: default `/camera_info` | Lab 6 K ill-conditioned (±30 px cx/cy) | 1 m ranging error up to >1 m |
| Motor no-load speed (`sim.py:40`) | 6.7 rad/s (≈ 12.6 V) | top of plausible range | ball speed −11% at nominal battery → roll distance −22% |
| Reflected rotor inertia (`scene.py:56`) | 0.005 kg·m² per wheel | plausible order of magnitude | robot's effective mass ≈ 10 kg in collisions and braking; small effect on ball speed |
| Chassis COM (`scene.py:266-270`) | 3.2 cm behind axle | URDF says on axle | braking pitch 1–3° vs 8° (#7) |
| Yaw inertia | box geom, 0.0037 kg·m² about axle | URDF 0.0020; `RobotParams.base_izz` is declared but never used | minor for the ram (robot yaw from hits ~0.03°) |
| Added hardware mass | camera 3 g, cover 15 g | real robot has webcam, mount, wood plate, bumper | COM and pitch (#7); negligible for launch |
| Start yaw DR (`sim.py:81`) | U(±2°) | invented | the reported "~1° direction spread" *is* this input (fig below) |
| Latency DR (`sim.py:82,154,167`) | 0–30 ms | only delays the start of an open-loop run | **No effect on anything.** There is no latency model; WiFi/camera lag is untested |
| Odometry (`robot_sim.py:99-101`) | 1% *white* noise per step | averages out; no systematic error | sim odom is *too good* in scale but has a 3.5% turn slip artifact (§3) |
| Lane length (`experiments.py:16`) | 1 m robot-center to head pin | proposal: ~1 m *foul line* to head pin | ball travels ~0.75 m in the repo's 1 m runs, not 1 m |

![DR is circular](figs/fig_dr_circular.png)

---

## 3. Anything sketchy

Bugs:
- **`mujoco_bridge.py:152-153`**: int literals in float64 arrays crash the bridge on Humble. **[ran]**
- **`lab_ref/calibration/calibration.json:61-83`**: `per_image_rms_px` ≈ 300 px is a reporting bug in the Lab 6 script. The stored K/D reproject each image's corners at a median 0.58 px. **[ran]** Also, 3 frames in `corners/` (0020, 0021, 0023) aren't in the solve.
- **`tools/calibrate_pitch.py:24`**: searches 0–35° down only, so it cannot return the real up-tilt. **[reasoned]**
- **`sim.py:228`**: `y_at_deck` is recorded 0.3 m *before* the head pin, so the README's "spread at pins" is the spread at 70% of the way. **[reasoned]**
- **Sim odometry over-reports turns by ~3.5%.** One commanded 360° turn: odom yaw is 12–13° ahead of truth at 0.6–2.84 rad/s, with a position error of 0.1 cm. This is probably wheel-cylinder contact geometry and scrub in MuJoCo. It explains the ~6° `aim_yaw_err_deg` and ~5 cm `odom_drift_cm` in `results/closed_loop_summary*.json`. The README instead reports the 0.1–0.2 cm *relative* metric. **[ran: `physics_checks.py e`; cause = suspicion]**

Physics that looks off:
- **The ram's contact surface is an artifact.** The 10 cm ball meets the camera box or cover edge, not a bumper (#5). The README's "camera hit in 100% of ram trials, 68 N" and the whole camera-cover question exist only because the ball is 10 cm tall. A 2" ball can't reach a camera mounted above 5 cm. **[ran / reasoned]**
- **The robot's front in sim is the URDF's bounding box.** It's a flat wall from 0.85 to 15 cm (`scene.py:271`), so any ball gets a perfect center-height hit. The real Burger's front at 1–5 cm height is open, with wheels, motors and plate edges. **[reasoned; measure]**
- **Contact parameters are mixed.** MuJoCo averages solref between the two geoms, so ball-floor and ball-wheel contacts get dampratio 0.6 (e ≈ 0.1), not the stated 0.2. Friction uses element-wise max, so the floor-friction DR is masked wherever the ball's own friction is higher. **[reasoned from MuJoCo semantics]**

Results that seem too clean:
- **Kicker "direction spread ~1°"** = the ±2° start-yaw DR passed through: heading = 0.99 × yaw0, R² = 1.00. **[ran: regression on committed `trials.csv`]**
- **"Head-pin aim error 0.2 cm", "floor fit recovers height to 1 mm, pitch to 0.1°", "ball seen 30/30".** These checks share four advantages the real robot won't have:
  - they use a depth camera the robot doesn't have;
  - the detector is handed the sim's exact intrinsics and extrinsics (`check_aim.py:21-22`, `check_perception.py:19-21`, `closed_loop_test.py:57-65`);
  - there's no lens distortion and a perfectly planar floor;
  - they run in a harness that skips ROS transport and timing.
- **The colour (RGB) pipeline**, the only one usable on the real robot, finished 5/9 and hit 2/9 in the README's own realistic-room test.
- **100 trials** are plenty for the *DR it samples*: the SE of pin means is ~0.1. But the DR omits the three things that dominate the real outcome: slope, Crr, and heading error from localization. Differences under ~0.3 pins between configs are within the MuJoCo-version noise I measured (bat-35: 2.71 → 2.52 with identical seeds).

Conclusions that don't follow:
- "Spread is dominated by the pins, not the launch" holds only on a perfectly level, known floor.
- "Bat speed is limited by the robot" and the kicker/servo ranking may be right for a 250 g ball, but they weren't evaluated for a 60 g ball at ¼ scale. I did **not** re-evaluate actuators; I only showed why launch speed matters (#1).

---

## 4. What this sim is and isn't good for, given the Dec 10–11 demo

**Good for (trust the trend, sometimes the number):**
- rigid-body geometry: bumper height and width, contact steering, robot pitch on braking, whether a ball wedges;
- sensitivity analysis to decide *what to measure* next week;
- planner and state-machine logic, and synthetic test cases;
- rendering what a *given* camera mount sees, once it uses the real K and mount (`camera_geometry.render_view` does).

**Not good for (don't quote these numbers):**
- where the ball ends up or whether it arrives (slope and Crr unknown);
- pin counts (chaotic; restitution and friction unknown);
- perception accuracy (perfect renders, exact parameters, depth);
- anything about timing, WiFi, QoS or clocks;
- absolute odometry (turn-slip artifact).

**Most worth building or fixing before the robot, in order:**
1. **A ball-path model with slope and Crr as parameters, plus a fitter.** Given 5–10 observed rolls (camera track or phone video), estimate (v0, Crr, slope vector) and let the planner aim upslope. Test it now on synthetic rolls from `auditlib.roll_ode`. This replaces the proposal's straight-line assumption, which #1 shows is wrong by up to the lane's half-width.
2. **Rebuild the sim at proposal scale with the real camera.** Use a 2" ball, 0.24 pins, rails, a flat bumper and a backstop with tags; `auditlib.Proposal` and `camera_geometry.render_view` are a start. Make the camera *parametric* (height, tilt, K with an off-center principal point, distortion) and stop handing perception the true values. Randomize them in tests instead.
3. **Perception that doesn't range off the floor**: a tag-anchored pin-spot template, two-tag bearings for heading, and a floor-homography calibration tool. Write the tool now so it's a 10-minute job in the lab.
4. **Make the ROS path real:**
   - fix the Humble crash;
   - real topic names with a robot namespace argument;
   - compressed images;
   - camera frame and TF matching Lab 4's `base_link→camera`;
   - replace wall-clock-vs-stamp comparisons with stamp-vs-stamp;
   - record a rosbag at the lab and replay it through perception.
5. **Re-tune the run-up.** The flat-bumper result says contact heading is the aim, and the camera result says the ball is invisible at the CHECK pose. Move the final ball measurement to ≥ 0.6 m and lengthen the run-up so the heading loop settles. A cheap sim sweep: run-up length vs. residual yaw at contact.
6. **Park** the bat, servo and spring studies, the camera-cover question and the depth/cloud pipeline unless something changes: they answer a different problem. The OpenCV 4.5.4 old ArUco API (`cv2.aruco.detectMarkers`; no `ArucoDetector` here) matters if you write your own tag code.

---

## 5. For the lab visit next week (each with a quick check)

1. **Floor slope where the lane goes.** Use a phone inclinometer, and read it twice rotated 180° to cancel the phone's offset. Or use a 1 m straightedge and coins. Check both directions at 2–3 spots and lay the lane along the fall line.
2. **Rolling resistance.** Release the ball down a fixed ramp (book + ruler, height h gives v = √(10/7·g·h)) and measure the roll distance d: Crr ≈ v²·1.4/(2·g·d). Also check that the ball rolls straight on the flattest spot; seams and out-of-round balls show up here.
3. **Real top speed.** Command 0.22 m/s for 3 s; read the `/odom` twist and tape-measure the distance. Note the battery voltage (`/battery_state`) and repeat later in the session.
4. **Camera mount.** Tape-measure the lens height and x offset from the axle. Then image ≥ 8 taped floor marks at known positions and fit a homography; this checks tilt and cy *together*. Also check that the camera is fixed: does tilt change if you nudge it?
5. **Intrinsics.** Re-calibrate with the board in the *bottom* third of the image and with tilted views. Compare cx/cy with Lab 6's (271, 203).
6. **Interfaces.**
   - `ros2 topic list` (namespace?);
   - `ros2 topic info -v /image_raw` (QoS);
   - `ros2 topic hz /image_raw` on the workstation (delivered rate over WiFi);
   - is `/image_raw/compressed` available?
   - `ros2 topic echo --once /camera_info`.
7. **Clock skew.** Run `date +%s.%N` on the Pi and the workstation, or `ros2 topic delay /odom`.
8. **COM and nose-dive.** Balance the robot on a pencil under the axle. Film a full-speed stop in slow motion and watch the front edge's clearance.
9. **Front geometry at ball height.** Find what part of the bare robot a 2" ball touches (0–5 cm), and where the bumper can mount.
10. **Odometry and IMU.** Drive 1 m and tape it. Spin 360° and compare `/odom` yaw with where it actually ends up.
11. **LiDAR.** Does the scan plane (~17.5 cm) see the backstop? If the backstop is ≥ 20 cm tall, a line fit on `/scan` gives lane-relative yaw and range independent of the camera.
12. **Ball and pins.** Ball mass, and solid vs hollow (shake it). Pin mass and base width; does a pin topple when tapped at 0.2 m/s?

---

## Questions only you can answer (blocking some recommendations)

- Can we re-aim the camera downward, or add a mount or second camera? That decides whether #2 is a design fix or a software workaround.
- Is the actuator fixed to the flat-bumper ram, or still open? #1 is the physics argument either way.
- What is the Cory 105 floor surface (tile, sealed concrete, carpet), and where can the lane go? On carpet the ram concept fails outright: Crr ≫ 0.01.
- Which robot will we use, and are all six cameras mounted the same way? The staff tilt may be an average.
- Is "~1 m foul line to head pin" negotiable? Drift grows roughly with distance² at fixed speed.

---

## Appendix: reproduction and how to rerun

README headline numbers rerun in a scratch copy (`SET=first LANE=1.0` and `SET=all LANE=2.0`, 100 trials each, MuJoCo 3.17.0, numpy 1.21.5). Reproduced summaries are in `audit/data/repro/`.

| config | v_mean README → rerun | pins_mean README → rerun | reached % |
|---|---|---|---|
| ram, exposed (1 m) | 0.207 → 0.207 | 1.00 → 1.00 | 100 → 100 |
| ram, clear cover (1 m) | 0.227 → 0.227 | 0.98 → 0.98 | 100 → 100 |
| bat 25 cm (1 m) | 0.472 → 0.472 | 2.43 → 2.43 | 100 → 100 |
| bat 35 cm (1 m) | 0.478 → 0.477 | 2.71 → 2.52 | 100 → 100 |
| bat 25 + cover (1 m) | 0.481 → 0.481 | 2.54 → 2.70 | 100 → 100 |
| ram, exposed (2 m) | 0.208 → 0.208 | 0 → 0 | 83 → 83 |
| MG996R 15 cm (2 m) | 0.964 → 0.964 | 5.60 → 5.65 | 100 → 100 |
| spring kicker (2 m) | 1.506 → 1.506 | 5.95 → 5.88 | 100 → 100 |

Scripts (run from the repo root with `~/venvs/bowl`, `MUJOCO_GL=osmesa`; none modify repo files):

| script | what | writes |
|---|---|---|
| `calib_check.py` | re-detect Lab 6 corners, re-calibrate, bootstrap | `data/calib_check.json` |
| `physics_checks.py [a b c cm d e]` | restitution, rolling, slope (ODE + MuJoCo), motor top speed, odom turn slip | `data/physics_checks.json` |
| `contact_checks.py` | repo-ram contact, flat-bumper offset/height/yaw sweeps, braking pitch | `data/contact_checks.json` |
| `camera_geometry.py [--render]` | blind zone, ranging errors, renders | `data/camera_geometry.json`, `figs/fig_camera_views.png` |
| `pin_action.py` (`CRR=` env) | proposal-scale pins vs arrival offset, speed, pin mass | `data/pin_action_crr*.json` |
| `make_figs.py` | all other figures | `figs/` |
| `auditlib.py` | proposal-scale scene builder (patches `scene.build_xml` output) and rolling ODE | — |

ROS check: built `tb3_bowling` with colcon on Humble in a scratch workspace, ran `sim_bowling.launch.py mode:=ram perception:=color realistic:=false`, and introspected with `ros2 topic info -v` / `hz` and a BEST_EFFORT image counter. The repo's copy of `mujoco_bridge.py` is unpatched.
