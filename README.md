# TurtleBot bowling: MuJoCo feasibility study

Question: can a TurtleBot3 hit a ball hard and straight enough to bowl, and which
add-on (rotating bat, servo kicker, spring kicker) should we build? Also: does
the camera need a cover?

## Quick start
```bash
bash setup.sh                       # makes .venv, installs mujoco/numpy/matplotlib, smoke test
. .venv/bin/activate
SET=first LANE=1.0 python experiments.py 100   # ram+cover and bat, 1 m lane (~5 min) -> results/first_lane1m/
LANE=1.0 python plots.py results/first_lane1m
SET=all LANE=2.0 python experiments.py 100     # every config, 2 m lane -> results/all_lane2m/
mjpython view.py servo              # interactive viewer on macOS (bat | servo | spring | ram | cover)
```

## Files
| file | what |
|---|---|
| `scene.py` | MJCF builder: TurtleBot3 Burger (hand-converted from the official ROBOTIS URDF: collision shapes + inertials), ball, 10 pins, attachments, camera/cover |
| `sim.py` | motor models (XL430 wheels, SG90/MG996R servos), trial runner, domain randomisation, metrics |
| `experiments.py` | the 10 configurations and the DR sweep |
| `plots.py`, `render.py`, `view.py` | figures, stills, interactive viewer |
| `turtlebot3_burger.urdf.ref` | upstream URDF used for the conversion |
| `results/<set>_lane<L>m/` | `summary.csv`, `trials.csv` (every trial + its DR sample), plots |

## First build: ram with a clear camera cover, and the bat, on a 1 m lane
(100 randomised trials each, `results/first_lane1m/`)

| config | ball speed m/s | heading (mean / std) | spread at pins (1σ) | pins down | camera hit |
|---|---|---|---|---|---|
| ram, exposed camera | 0.21 ± 0.01 | −0.1° / 0.8° | 0.9 cm | 1.0 ± 0.2 | 100% of trials |
| **ram, clear plastic cover** | 0.23 ± 0.01 | −0.1° / 0.8° | 0.8 cm | 1.0 ± 0.1 | 0% |
| bat 25 cm, 150 g | 0.47 ± 0.03 | +4.7° / 1.0° | 1.2 cm | 2.4 ± 1.1 | 0% |
| bat 35 cm, 150 g | 0.48 ± 0.03 | +2.8° / 0.7° | 0.9 cm | 2.7 ± 1.1 | 0% |
| **bat 25 cm + clear cover** | 0.48 ± 0.02 | +5.0° / 1.0° | 1.1 cm | 2.5 ± 1.2 | 0% |

- Lane is now 1 m from the robot's centre to the head pin (was 2 m). The ram ball
  now always reaches the pins (it only made it 83% of the time at 2 m), but at
  ~0.2 m/s it just topples the head pin.
- The clear cover takes every camera contact and costs nothing: it is the
  front-most point, so the ball leaves slightly faster (0.23 vs 0.21 m/s).
- Bat is ~2× the ram speed and knocks down ~2.5 pins. The mean heading offset
  (+3° to +5°) is a fixed bias: shift the robot ~5–8 cm sideways (already done
  in the sim) and the 1σ spread at the pins is ~1 cm.
- Adding the cover to the bat robot changes nothing measurable.

## Earlier full comparison on a 2 m lane (`results/all_lane2m/`; 100 randomised trials per config, 30 for the slow "ram" configs)

| config | ball speed m/s (mean ± std) | heading std | lateral spread at pins | pins down (mean) |
|---|---|---|---|---|
| ram: drive forward, exposed camera | 0.21 ± 0.01 | 0.7° | 2.1 cm | 0 |
| ram: drive forward, plastic cover | 0.23 ± 0.01 | 0.8° | 2.0 cm | 0 |
| ram: drive forward, raised camera | 0.27 ± 0.01 | 0.8° | 1.9 cm | 0 |
| ram: spin in place, chassis corner | 0.25 ± 0.02 | 3.4° (mean −29°) | misses lane | 0 |
| rotating bat, 25 cm, 150 g | 0.47 ± 0.03 | 0.9° (mean +4.7°*) | 2.5 cm | 2.3 |
| rotating bat, 35 cm, 150 g | 0.48 ± 0.03 | 0.7° (mean +2.9°*) | 2.1 cm | 2.3 |
| servo pendulum, SG90, 15 cm arm, 100 g head | 0.79 ± 0.05 | 1.0° | 2.7 cm | 3.9 |
| servo pendulum, MG996R, 10 cm arm | 0.78 ± 0.04 | 1.1° | 3.1 cm | 5.2 |
| **servo pendulum, MG996R, 15 cm arm** | **0.96 ± 0.04** | 1.1° | 3.1 cm | 5.6 |
| **spring kicker (MG996R cocks, latch release), 0.6 J** | **1.51 ± 0.09** | 1.0° | 2.8 cm | 6.0 |

\* The bat launches the ball a few degrees off-axis because the contact normal
rotates during the hit. It is a fixed bias, so it is trimmed out once by
shifting the setup sideways (done in `experiments.py`, you'd do the same on the lane).
Robot tilt stayed under 5° in every trial (no tip-over risk).

### What this says
1. **The TurtleBot alone can't deliver much speed.** Its firmware caps are
   0.22 m/s and 2.84 rad/s (sim reaches ~2.55 rad/s spinning in place). Driving
   into the ball gives ~0.2 m/s; the ball barely reaches pins 2 m away and
   knocks nothing down. Spinning the bare chassis sends the ball ~30° off line.
2. **A rotating bat doubles that (~0.48 m/s) but no more.** The robot is light
   (~1 kg, Izz ≈ 0.003 kg·m²), so a longer bat has faster tip speed but less
   effective mass. 25 cm vs 35 cm and 60–300 g all landed in 0.38–0.50 m/s in
   the nominal sweep. Bat speed is limited by the robot, not the bat.
3. **A servo kicker on the Pi is the clear win: ~2× the bat speed.** An MG996R
   swinging a 15 cm pendulum gives ~0.96 m/s; the SG90 needs a heavy head to
   get ~0.79 m/s. Direction spread is about the same as the bat (~1°, ~3 cm at
   2 m), so it costs nothing in accuracy.
4. **If you want more, store energy.** A rubber-band/spring kicker that the
   MG996R cocks (0.6 Nm holding torque, 0.6 J stored) and a small latch releases
   gave ~1.5 m/s and the best pin count. This is a design suggestion I added, not on your list.
5. **Camera cover: needed only if you ram.** With a 10 cm ball, a Pi camera on the
   front plate is the first point of contact when driving into the ball: it
   was hit in 100% of ram trials (peak ~68 N in the sim; absolute contact forces
   in MuJoCo are soft-model dependent, treat as "yes it gets hit"). A thin plastic
   cover or raising the camera above ball height (>10 cm) removes all camera
   contacts and costs no speed. With the bat or kicker the ball never touched the camera.
6. **Spread is dominated by the pins, not the launch.** All good configs put the ball
   within ~3 cm (1σ) at the head pin; pin count varies ±1.3–1.5 pins from
   pin-to-pin chaos. No strikes in the sim with a dead-centre aim; aim for the pocket next.

## Domain randomisation (uniform, per trial)
floor friction ±20%, wheel friction ±15%, ball friction ±20%, ball/pin/attachment
mass ±10%, wheel motor no-load speed ±7% and stall torque ±10% (battery), servo
speed/torque ±10%, ball placement ±5 mm, robot start yaw ±2°, command latency
0–30 ms, contact damping ±25% (restitution ≈ 0.55–0.68).

## Assumptions to check (all tagged `ASSUMPTION` in the code)
- **Robot is a TurtleBot3 Burger.** mujoco_menagerie has no TurtleBot, so the
  model is converted by hand from the ROBOTIS URDF. If you have a Waffle Pi or
  TurtleBot 4, the masses/track change; tell me and I'll swap it.
- **Wheel motors:** XL430-W250 1.5 Nm stall, 6.7 rad/s no-load (fresh 3S
  battery), reflected rotor inertia 0.005 kg·m². Calibrate on the real robot:
  command `angular.z = 2.84` and read the steady yaw rate from `/odom`; sim says ~2.55 rad/s.
  Adjust `WHEEL` in `sim.py` to match.
- **Ball and pins:** 10 cm / 250 g toy ball, half-scale regulation pins
  (19 cm, 60 g, 15 cm spacing), 1 m from robot to head pin (2 m in the earlier run). A regulation 6 kg
  ball is out of reach for a 1 kg robot. Change `SceneParams` to match the set you buy.
- Pi camera on the front plate at ~9.5 cm height.
- Restitution ≈ 0.6 for plastic-on-plastic (calibrated with a drop test of the contact model).
- Spring kicker stiffness 0.3 Nm/rad is a design choice, not a part.

## ROS 2 stack (sim and real)
The current stack is `ros2_ws/src/turtlebowl`: the U pusher (`README.md` there) and the bat
(`README_BAT.md` there). Printable bat and pins are in `cad/`. What follows describes the older
`tb3_bowling` package.

See `ros2_ws/src/tb3_bowling/README.md`: MuJoCo bridge, perception (depth point cloud with
RANSAC floor fit, or RGB colour), bowler nodes, the realistic-room sim option, plus what to
retune on the real robot. `scene.py` here is the same file as the package's `sim/scene.py`
(`SceneParams(visual="realistic")` gives the wood-floor room).

## Next step: ROS 2 (original note)
Recommended build: MG996R pendulum (15 cm arm) or spring kicker on the Pi,
robot used only to aim (rotate to heading, then fire). ROS 2 node outline:
`aim` (rotate in place to a target yaw via `/cmd_vel` + `/odom`) →
`fire` (Pi GPIO PWM to the servo, or latch release) → `reset`.
