#!/usr/bin/env python3
"""Can the servos actually lift the robot? Dynamic lift tests with motor limits.

Each servo is simulated as its firmware does it: a PD position loop whose
torque is clipped by a DC-motor envelope
    |tau| <= stall * (1 - |w| / w0)   when driving (tau and w same sign)
    |tau| <= stall                    when braking
(stall torque and no-load speed w0 from spec.SERVO).

Tests (each: hold start pose, follow a quasi-static balanced path to the end
pose with a smooth ramp, hold):
    squat_up    biped: deep crouch -> STAND
    spider_up   spider: body low -> SPIDER height (push-up on 3 legs)
For each test: success at nominal mass, peak torque per joint, time spent at
the torque limit, then the largest extra payload (on the body) that still lets
the robot reach the end pose.

Writes robots/tripod/reports/strength.md.
"""

import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build  # noqa: E402
import spec as S  # noqa: E402

ROOT = HERE.parents[1]
REPORT = HERE / "reports/strength.md"
KP, KD = 12.0, 0.25          # [est] servo position loop, Nm/rad and Nm.s/rad
RAMP, HOLD = 0.8, 0.8        # s

def _variant(name, **limbs):
    base = S.POSES[name]
    return {**base, "limbs": {**base["limbs"], **limbs}}


TESTS = {
    # Biped: deepest crouch with every joint in range (see deepest_crouch) -> STAND.
    "squat_up": dict(start="deepest_crouch", end=S.POSES["STAND"]),
    # Spider: lowest body height reachable within the joint ranges -> SPIDER.
    "spider_up": dict(
        start={**S.POSES["SPIDER"], "limbs": {
            l: {**v, "pitch": -2.2, "knee": 0.7} for l, v in S.POSES["SPIDER"]["limbs"].items()}},
        end=S.POSES["SPIDER"]),
}


def target_state(m, d, pose):
    q, qpos = build.solve_pose(m, d, pose)
    return np.array([q[n] for n in build.JOINTS]), qpos


WAYPOINTS = 8


def in_range(m, q):
    return all(m.jnt_range[m.joint(n).id][0] - 1e-6 <= v <= m.jnt_range[m.joint(n).id][1] + 1e-6
               for n, v in zip(build.JOINTS, q))


def deepest_crouch(m, d):
    """Deepest balanced biped crouch (knee bend) whose joints all stay in range."""
    import contextlib, io
    for knee in np.arange(2.5, 0.69, -0.05):
        pose = _variant("STAND", left=dict(pitch=-knee / 2, knee=knee),
                        right=dict(pitch=-knee / 2, knee=knee))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                q, _ = target_state(m, d, pose)
        except SystemExit:
            continue
        if in_range(m, q):
            return pose, knee
    raise SystemExit("no crouch within joint ranges")


def waypoints(m, d, start, end):
    """Quasi-static path: interpolate the pose parameters and re-solve balance /
    touch at each waypoint, so the CoM stays over the feet all the way (what a
    controller would do). Returns (K x nu joint targets, start qpos, end qpos)."""
    qs, qpos0, qpos1 = [], None, None
    for i in range(WAYPOINTS + 1):
        a = i / WAYPOINTS
        limbs = {}
        for l, v0 in start["limbs"].items():
            v1 = end["limbs"][l]
            limbs[l] = {k: (1 - a) * v0.get(k, 0.0) + a * v1.get(k, 0.0)
                        for k in ("yaw", "roll", "pitch", "knee")}
        q, qpos = target_state(m, d, {**end, "limbs": limbs})
        qs.append(q)
        qpos0 = qpos if i == 0 else qpos0
        qpos1 = qpos
    return np.array(qs), qpos0, qpos1


def run(m, d, path, qpos_start, z_end, extra_mass):
    base_mass, base_inertia = m.body_mass[1], m.body_inertia[1].copy()
    m.body_mass[1] = base_mass + extra_mass
    m.body_inertia[1] = base_inertia * (base_mass + extra_mass) / base_mass
    try:
        mujoco.mj_resetData(m, d)
        d.qpos[:] = qpos_start
        mujoco.mj_forward(m, d)
        dof = [m.jnt_dofadr[m.joint(n).id] for n in build.JOINTS]
        qadr = [m.jnt_qposadr[m.joint(n).id] for n in build.JOINTS]
        sv = S.SERVO
        steps = int((HOLD + RAMP + HOLD) / m.opt.timestep)
        peak = np.zeros(len(dof))
        sat = np.zeros(len(dof))
        up_min = 1.0
        z_axis0 = d.xmat[1].reshape(3, 3)[:, 2].copy()  # tilt vs the start orientation
        for i in range(steps):
            t = i * m.opt.timestep
            a = np.clip((t - HOLD) / RAMP, 0, 1)
            a = a * a * (3 - 2 * a)  # smoothstep
            x = a * (len(path) - 1)
            i0 = min(int(x), len(path) - 2)
            target = path[i0] + (x - i0) * (path[i0 + 1] - path[i0])
            q, w = d.qpos[qadr], d.qvel[dof]
            tau = KP * (target - q) - KD * w
            driving = np.sign(tau) == np.sign(w)
            limit = np.where(driving, sv.stall_torque * np.clip(1 - np.abs(w) / sv.no_load_speed, 0, 1),
                             sv.stall_torque)
            at_limit = np.abs(tau) >= limit
            tau = np.clip(tau, -limit, limit)
            d.ctrl[:] = tau
            mujoco.mj_step(m, d)
            peak = np.maximum(peak, np.abs(tau))
            sat += at_limit
            up_min = min(up_min, d.xmat[1].reshape(3, 3)[:, 2] @ z_axis0)
        # success: at least 80% of the planned rise, body upright
        rise = z_end - qpos_start[2]
        reached = (d.qpos[2] - qpos_start[2]) >= 0.8 * rise and up_min > 0.9
        return dict(ok=reached, z=d.qpos[2], z_end=z_end, up_min=up_min, peak=peak,
                    sat_frac=sat / steps)
    finally:
        m.body_mass[1], m.body_inertia[1] = base_mass, base_inertia


RESULTS = []  # filled by main(), read by release.py


def main():
    RESULTS.clear()
    m = mujoco.MjModel.from_xml_path(str(ROOT / "models/tripod/scene.xml"))
    d = mujoco.MjData(m)
    # Turn the position actuators into torque motors: ctrl = torque.
    m.actuator_gainprm[:, :] = 0
    m.actuator_gainprm[:, 0] = 1
    m.actuator_biasprm[:, :] = 0
    m.actuator_ctrlrange[:, :] = [-10, 10]
    total = m.body_subtreemass[1]
    weight = total * S.G
    sv = S.SERVO
    lines = ["# Lift strength report", "",
             f"motor {sv.name}: stall {sv.stall_torque} Nm, no-load {sv.no_load_speed} rad/s; "
             f"servo loop kp {KP}, kd {KD}; robot {total * 1000:.0f} g ({weight:.1f} N)", ""]
    summary = []
    for name, t in TESTS.items():
        import contextlib, io
        if t["start"] == "deepest_crouch":
            start, knee = deepest_crouch(m, d)
            t = {**t, "start": start}
            lines.append(f"(squat_up starts from the deepest in-range crouch: knee {knee:.2f} rad)")
        with contextlib.redirect_stdout(io.StringIO()):
            path, qpos0, qpos1 = waypoints(m, d, t["start"], t["end"])
        r = run(m, d, path, qpos0, qpos1[2], 0.0)
        lines += [f"## {name}: body {qpos0[2] * 1000:.0f} -> {qpos1[2] * 1000:.0f} mm in {RAMP} s",
                  f"nominal mass: {'reached' if r['ok'] else 'FAILED'} (end height "
                  f"{r['z'] * 1000:.0f} mm, upright min {r['up_min']:.2f})", "",
                  "| joint | peak torque Nm | % stall | time at limit |", "|---|---|---|---|"]
        order = np.argsort(-r["peak"])
        for j in order[:6]:
            lines.append(f"| {build.JOINTS[j]} | {r['peak'][j]:.2f} | "
                         f"{100 * r['peak'][j] / sv.stall_torque:.0f} | {100 * r['sat_frac'][j]:.0f}% |")
        # Payload search.
        lo, hi = 0.0, 5.0
        if not r["ok"]:
            payload = 0.0
        else:
            for _ in range(14):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if run(m, d, path, qpos0, qpos1[2], mid)["ok"] else (lo, mid)
            payload = lo
        lines += ["", f"max extra payload on the body: **{payload * 1000:.0f} g** "
                  f"(= {100 * payload / total:.0f}% of robot mass)", ""]
        j = order[0]
        RESULTS.append(dict(name=name, ok=r["ok"], z0=qpos0[2], z1=qpos1[2],
                            joint=build.JOINTS[j], torque=r["peak"][j],
                            pct=r["peak"][j] / sv.stall_torque, payload=payload))
        summary.append(f"{name}: {'OK' if r['ok'] else 'FAIL'}, worst {build.JOINTS[j]} "
                       f"{r['peak'][j]:.2f} Nm ({100 * r['peak'][j] / sv.stall_torque:.0f}% stall), "
                       f"payload margin {payload * 1000:.0f} g")
    lines += ["## Summary"] + [f"- {s}" for s in summary]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(summary))
    print(f"report: {REPORT}")


if __name__ == "__main__":
    main()
