import sys, math
from multiprocessing import Pool
from sim import *
from scene import RobotParams
def one(c):
    r=run_trial(c); return c.name, round(r['v_ball_max'],3), r['pins_down'], round(r['heading_deg'],1), round(r['cam_force_max'],1), round(r['robot_tilt_max'],1)
cs=[Config("ram_drive","drive"), Config("ram_drive_cover","drive",robot=RobotParams(camera_mode="cover")),Config("ram_drive_raised","drive",robot=RobotParams(camera_mode="raised")), Config("ram_spin","spin")]
for L in [0.25,0.35,0.45]:
  for bm in [0.06,0.15,0.3]:
    cs.append(Config(f"bat L={L} m={bm}","spin",robot=RobotParams(attachment="bat",bat_length=L,bat_mass=bm)))
for sv in ["SG90","MG996R"]:
  for la in [0.10,0.15]:
    for hm in [0.02,0.05,0.1]:
      cs.append(Config(f"servo {sv} arm={la} head={hm}","servo",servo=sv,robot=RobotParams(attachment="pendulum",pend_head_mass=hm,pend_arm_len=la)))
for k in [0.3]:
  for hm in [0.02,0.05,0.1,0.2]:
    cs.append(Config(f"spring k={k} head={hm}","spring",robot=RobotParams(attachment="pendulum",pend_spring_k=k,pend_head_mass=hm)))
with Pool(4) as p:
    for r in p.map(one, cs): print(*r, sep=" | ")
