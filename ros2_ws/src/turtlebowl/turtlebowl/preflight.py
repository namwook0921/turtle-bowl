"""ROS-free part of `ros2 run turtlebowl preflight`: measurements in, PASS/WARN/FAIL rows out.

`measurements` keys (None = nothing received / unknown):
  odom_hz, scan_hz, image_hz, det_hz, state_hz   message rates over the listening window
  image_age_s     median (now - header.stamp) of the images; large = Pi/workstation clock skew
  info            dict(fx, cx, cy, width, height) from /camera_info
  cmd_vel_subs    number of subscribers on /cmd_vel (the TurtleBot's node must be one)
  brightness      mean HSV V of one decoded frame (0-255)
  last_det        the last /bowl/detections message (dict with "ball" and "pins")
  topics          optional dict of topic names for the table (odom, scan, image, ...)
"""
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


def _hz(x):
    return "none" if x is None else f"{x:.1f} Hz"


def evaluate(m, min_odom_hz=5.0, min_image_hz=10.0, max_age_s=0.5):
    """list of (check, level, detail)"""
    t = {"odom": "/odom", "scan": "/scan", "image": "/image_raw/compressed", "info": "/camera_info",
         "det": "/bowl/detections", "state": "/bowl/state", "cmd_vel": "/cmd_vel", **(m.get("topics") or {})}
    rows = []

    def add(name, level, detail):
        rows.append((name, level, detail))

    hz = m.get("odom_hz")
    if hz is None:
        add(f"{t['odom']} rate", FAIL, "no messages: is turtlebot3_bringup running, same ROS_DOMAIN_ID?")
    else:
        add(f"{t['odom']} rate", PASS if hz > min_odom_hz else WARN, f"{_hz(hz)} (expect > {min_odom_hz:g})")

    hz = m.get("scan_hz")
    if hz is None:
        add(f"{t['scan']} rate", WARN, "no messages: the front guard and the stance clearance are blind")
    else:
        add(f"{t['scan']} rate", PASS, _hz(hz))

    hz = m.get("image_hz")
    if hz is None:
        add(f"{t['image']} rate", FAIL, "no frames: is the camera node running? check the topic name / namespace")
    else:
        add(f"{t['image']} rate", PASS if hz >= min_image_hz else WARN, f"{_hz(hz)} (expect >= {min_image_hz:g})")

    age = m.get("image_age_s")
    if age is None:
        add("image age", WARN if hz is not None else FAIL, "no stamps to compare")
    elif abs(age) > max_age_s:
        add("image age", WARN, f"{age:+.2f} s vs this clock: clock skew between Pi and workstation (chrony/ntp) or a backlog")
    else:
        add("image age", PASS, f"{age:+.2f} s")

    info = m.get("info")
    if not info or not info.get("fx", 0) > 0 or not info.get("width") or not info.get("height"):
        add(f"{t['info']}", FAIL, "missing or fx <= 0: the camera is uncalibrated (camera_info_url)")
    else:
        w = info["width"]
        txt = f"fx={info['fx']:.1f} cx={info['cx']:.1f} cy={info['cy']:.1f} ({w}x{info['height']})"
        off = abs(info["cx"] - w / 2)
        if off > 0.1 * w:
            add(f"{t['info']}", WARN, txt + f"; cx is {off:.0f} px off the centre: wrong calibration file or resolution?")
        else:
            add(f"{t['info']}", PASS, txt)

    hz = m.get("det_hz")
    add(f"{t['det']} rate", FAIL if hz is None else PASS,
        "no messages: the perception node is not running (or is waiting for camera_info)" if hz is None else _hz(hz))

    hz = m.get("state_hz")
    add(f"{t['state']} rate", WARN if hz is None else PASS,
        "no messages: the bowler node is not running (fine before launch)" if hz is None else _hz(hz))

    n = m.get("cmd_vel_subs")
    if n is None:
        add(f"{t['cmd_vel']} listeners", WARN, "unknown")
    elif n < 1:
        add(f"{t['cmd_vel']} listeners", FAIL, "nothing subscribes: the TurtleBot's node is not listening (bringup? domain?)")
    else:
        add(f"{t['cmd_vel']} listeners", PASS, f"{n} subscriber(s)")

    b = m.get("brightness")
    if b is None:
        add("image brightness", WARN, "no frame decoded")
    elif b < 40 or b > 230:
        add("image brightness", WARN, f"mean V = {b:.0f}: {'too dark' if b < 40 else 'washed out'} (expect 40-230); colours will not hold")
    else:
        add("image brightness", PASS, f"mean V = {b:.0f}")

    d = m.get("last_det")
    if d is None:
        add("last detection", WARN, "none received")
    else:
        ball, pins = d.get("ball") is not None, len(d.get("pins") or [])
        add("last detection", PASS if (ball or pins) else WARN,
            f"ball {'yes' if ball else 'no'}, {pins} pin(s)" + ("" if (ball or pins) else ": put the ball and pins in view"))
    return rows


def exit_code(rows):
    return 1 if any(r[1] == FAIL for r in rows) else 0


def format_table(rows):
    w = max(len(r[0]) for r in rows)
    lines = [f"{'check':<{w}}  result  detail", "-" * (w + 40)]
    lines += [f"{n:<{w}}  {lv:<6}  {d}" for n, lv, d in rows]
    nf, nw = sum(r[1] == FAIL for r in rows), sum(r[1] == WARN for r in rows)
    lines.append("-" * (w + 40))
    lines.append(f"{nf} FAIL, {nw} WARN: " + ("not ready" if nf else "ready" if not nw else "ready, read the warnings"))
    return "\n".join(lines)


def rate_hz(times):
    """Message rate from arrival times (s); None if nothing arrived, 0.0 for a single message."""
    if not times:
        return None
    if len(times) < 2 or times[-1] <= times[0]:
        return 0.0
    return (len(times) - 1) / (times[-1] - times[0])


def median(xs):
    xs = sorted(xs)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])
