#!/usr/bin/env python3
"""Physical-plausibility checks for models/tripod (run after build.py).

Writes robots/tripod/reports/latest.md and prints a PASS/WARN/FAIL summary.
Exit code 1 if any FAIL. Checks:

  mass      budget by category, total vs spec.TARGET_MASS
  hold      each keyframe held 3 s by the position servos (no policy):
            upright, height drift, foot slip
  torque    steady joint torques while holding, vs continuous / stall torque
  support   single-leg support at RUN_PEAK_FACTOR x body weight (biped running)
  gait      spider: can one leg lift while the other two hold the body?
  overlap   visual parts of non-adjacent bodies interpenetrating in a pose
  ranges    keyframe joint targets inside joint ranges
  structure link side-plate bending stress at stall torque vs material
  power     holding current, battery runtime, worst-case peak current
  speed     no-load joint speed -> upper bound on foot speed
"""

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build  # noqa: E402
import spec as S  # noqa: E402

ROOT = HERE.parents[1]
SCENE = ROOT / "models/tripod/scene.xml"
REPORT = HERE / "reports/latest.md"

results = []  # (level, check, message)
lines = []


def log(level, check, msg):
    results.append((level, check, msg))


def md(s=""):
    lines.append(s)


def settle(m, d, key, seconds=3.0, ctrl_override=None):
    mujoco.mj_resetDataKeyframe(m, d, key)
    if ctrl_override:
        for n, v in ctrl_override.items():
            d.ctrl[m.actuator(n).id] = v
    z0 = d.qpos[2]
    soles0 = {l: d.site_xpos[m.site(f"{l}_sole").id].copy() for l in build.LIMBS}
    mujoco.mj_forward(m, d)
    soles0 = {l: d.site_xpos[m.site(f"{l}_sole").id].copy() for l in build.LIMBS}
    n = int(seconds / m.opt.timestep)
    tail = int(0.5 / m.opt.timestep)
    tau = np.zeros(m.nu)
    up_min = 1.0
    z_axis0 = d.xmat[1].reshape(3, 3)[:, 2].copy()  # "upright" = keeps its start orientation
    for i in range(n):
        mujoco.mj_step(m, d)
        up_min = min(up_min, d.xmat[1].reshape(3, 3)[:, 2] @ z_axis0)
        if i >= n - tail:
            tau += np.abs(d.actuator_force) / tail
    soles = {l: d.site_xpos[m.site(f"{l}_sole").id] for l in build.LIMBS}
    slip = {l: float(np.linalg.norm((soles[l] - soles0[l])[:2])) for l in build.LIMBS
            if soles0[l][2] < 0.003}
    return dict(up_min=up_min, dz=d.qpos[2] - z0, tau=tau, slip=slip,
                up_end=d.xmat[1].reshape(3, 3)[:, 2] @ z_axis0, z_end=d.qpos[2])


def check_mass(m):
    ledger = json.loads((ROOT / "models/tripod/mass_ledger.json").read_text())
    total = sum(i["mass"] for i in ledger)
    cats = {}
    for i in ledger:
        cats[i["category"]] = cats.get(i["category"], 0) + i["mass"]
    md("## Mass budget")
    md("| category | g | % |\n|---|---|---|")
    for c, v in sorted(cats.items(), key=lambda x: -x[1]):
        md(f"| {c} | {v * 1000:.0f} | {100 * v / total:.0f} |")
    md(f"| **total** | **{total * 1000:.0f}** | |")
    level = "PASS" if total <= S.TARGET_MASS else "FAIL"
    log(level, "mass", f"total {total * 1000:.0f} g (limit {S.TARGET_MASS * 1000:.0f} g), "
        f"servos {100 * cats.get('servo', 0) / total:.0f}%")
    return total


def check_hold_and_torque(m, d, total):
    sv = S.SERVO
    md("\n## Hold test and static joint torque (3 s, position servos only)")
    md("| pose | upright min | height drift mm | max slip mm | worst joint | torque Nm | % stall |")
    md("|---|---|---|---|---|---|---|")
    holds = {}
    for k in range(m.nkey):
        name = m.key(k).name
        r = settle(m, d, k)
        holds[name] = r
        j = int(np.argmax(r["tau"]))
        slip = max(r["slip"].values()) if r["slip"] else 0.0
        md(f"| {name} | {r['up_min']:.3f} | {r['dz'] * 1000:+.1f} | {slip * 1000:.1f} | "
           f"{m.actuator(j).name} | {r['tau'][j]:.3f} | {100 * r['tau'][j] / sv.stall_torque:.0f} |")
        if r["up_min"] < 0.9 or r["dz"] < -0.02:
            log("FAIL", "hold", f"{name}: does not hold (upright min {r['up_min']:.2f}, "
                f"drop {r['dz'] * 1000:.0f} mm)")
        else:
            log("PASS", "hold", f"{name}: holds (upright min {r['up_min']:.3f})")
            t = r["tau"][j]
            lvl = "FAIL" if t > 0.6 * sv.stall_torque else "WARN" if t > sv.continuous_torque else "PASS"
            log(lvl, "torque", f"{name}: worst {m.actuator(j).name} {t:.3f} Nm "
                f"({100 * t / sv.stall_torque:.0f}% stall, continuous {sv.continuous_torque} Nm)")
        if slip > 0.005:
            log("WARN", "hold", f"{name}: foot slip {slip * 1000:.0f} mm")
    return holds


def check_single_support(m, d, total):
    """Biped running, one foot on the ground, swing leg tucked, foot under the CoM.

    Two load cases (they peak at different times in a stride):
      mid-stance  RUN_PEAK_FACTOR x weight, directed from the foot to the CoM
      braking     RUN_BRAKE_VERTICAL x weight + RUN_BRAKE_RATIO of it backward
    Joint torques = J^T F at the sole (quasi-static, leg inertia ignored).
    """
    import contextlib
    import io
    sv = S.SERVO
    base = S.POSES[S.BIPED_POSE]
    pose = {**base, "balance": ("left",),
            "limbs": {**base["limbs"], "right": dict(pitch=-0.9, knee=1.8)}}
    with contextlib.redirect_stdout(io.StringIO()):
        _, qpos = build.solve_pose(m, d, pose)
    d.qpos[:] = qpos
    build._kin(m, d)
    w = total * S.G
    foot = d.site_xpos[m.site("left_sole").id]
    v = d.subtree_com[1] - foot
    v = v / v[2]
    cases = {
        "mid-stance": S.RUN_PEAK_FACTOR * w * np.array([v[0], v[1], 1.0]),
        "braking": S.RUN_BRAKE_VERTICAL * w * np.array([v[0] - S.RUN_BRAKE_RATIO, v[1], 1.0]),
    }
    jacp = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jacp, None, m.site("left_sole").id)
    md(f"\n## Single-leg support while running ({S.BIPED_POSE}-based, foot under the CoM)")
    md(f"mid-stance {S.RUN_PEAK_FACTOR}x weight toward the CoM; braking "
       f"{S.RUN_BRAKE_VERTICAL}x weight + {S.RUN_BRAKE_RATIO:.0%} backward\n")
    md("| joint | " + " | ".join(f"{c} Nm" for c in cases) + " | % stall (worst) |")
    md("|---|" + "---|" * (len(cases) + 1))
    worst = (0, "")
    for jn in build.LEG_JOINTS:
        dof = m.jnt_dofadr[m.joint(f"left_{jn}").id]
        ts = {c: abs((jacp.T @ F)[dof]) for c, F in cases.items()}
        tmax = max(ts.values())
        md(f"| left_{jn} | " + " | ".join(f"{t:.2f}" for t in ts.values())
           + f" | {100 * tmax / sv.stall_torque:.0f} |")
        c = max(ts, key=ts.get)
        worst = max(worst, (tmax, f"left_{jn} ({c})"))
    lvl = "FAIL" if worst[0] > sv.stall_torque else "WARN" if worst[0] > 0.8 * sv.stall_torque else "PASS"
    log(lvl, "support", f"running: worst {worst[1]} {worst[0]:.2f} Nm "
        f"({100 * worst[0] / sv.stall_torque:.0f}% stall)")


def check_spider_gait(m, d):
    """Lift each spider leg in turn: does the body stay up on the other two?

    The lift folds the shank outward (knee -LIFT, ankle +LIFT keeps the foot
    flat). The commanded clearance is computed kinematically (body held still);
    in simulation, a foot that still touches or a tilted body means the robot
    tipped onto the lifted side.
    """
    if S.TRIPOD_POSE not in [m.key(k).name for k in range(m.nkey)]:
        return
    LIFT = 0.8
    k = m.key(S.TRIPOD_POSE).id
    md(f"\n## {S.TRIPOD_POSE}: lift one leg (knee folded {LIFT} rad, ankle compensates), hold 2 s")
    md("| lifted | commanded clearance mm | foot still touching | body tilt deg |")
    md("|---|---|---|---|")
    tipped = []
    for limb in build.LIMBS:
        # Fold the knee in whichever direction raises the sole more (body held still).
        best = None
        for sgn in (-1, 1):
            cmd = {f"{limb}_knee": m.key_ctrl[k][m.actuator(f"{limb}_knee").id] + sgn * LIFT}
            if S.MOUNTS[limb]["ankle"]:
                cmd[f"{limb}_ankle_pitch"] = (m.key_ctrl[k][m.actuator(f"{limb}_ankle_pitch").id]
                                              - sgn * LIFT)
            mujoco.mj_resetDataKeyframe(m, d, k)
            for n, v in cmd.items():
                d.qpos[m.joint(n).qposadr[0]] = v
            mujoco.mj_kinematics(m, d)
            c = d.site_xpos[m.site(f"{limb}_sole").id][2]
            if best is None or c > best[0]:
                best = (c, cmd)
        clearance, cmd = best
        r = settle(m, d, k, 2.0, cmd)
        foot = m.geom(f"{limb}_foot_collision").id
        touching = any(foot in (c.geom1, c.geom2) for c in d.contact[:d.ncon])
        tilt = math.degrees(math.acos(min(1.0, r["up_end"])))
        md(f"| {limb} | {clearance * 1000:.0f} | {touching} | {tilt:.1f} |")
        if touching or tilt > 5:
            tipped.append(f"{limb} ({tilt:.0f} deg)")
    if not tipped:
        log("PASS", "gait", "tripod: any single leg can lift statically")
    else:
        log("WARN", "gait", f"tripod: body tips when lifting {', '.join(tipped)}: "
            "2 contacts = support line, so a crawl needs a dynamic gait, a body shift "
            "over the stance line, or the body/tail as a 4th contact")


def body_family(m):
    """Map each body to its parent so adjacent bodies can be skipped."""
    return {b: m.body_parentid[b] for b in range(m.nbody)}


def check_overlap(m, d):
    parent = body_family(m)
    vis = [g for g in range(m.ngeom) if m.geom_group[g] == 2 and m.geom_size[g][0] > 0.002]

    def adjacent(b1, b2):
        if b1 == b2 or parent[b1] == b2 or parent[b2] == b1:
            return True
        # mount bodies are rigidly part of the trunk
        p1 = parent[b1] if m.body(b1).name.endswith("_mount") else b1
        p2 = parent[b2] if m.body(b2).name.endswith("_mount") else b2
        return p1 == p2 or parent[p1] == p2 or parent[p2] == p1

    md("\n## Part interpenetration (visual parts, non-adjacent bodies, > 1 mm)")
    fromto = np.zeros(6)
    for k in range(m.nkey):
        mujoco.mj_resetDataKeyframe(m, d, k)
        mujoco.mj_forward(m, d)
        hits = []
        for i, g1 in enumerate(vis):
            for g2 in vis[i + 1:]:
                b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
                if adjacent(b1, b2):
                    continue
                dist = mujoco.mj_geomDistance(m, d, g1, g2, 0.01, fromto)
                if dist < -0.001:
                    hits.append((dist, m.geom(g1).name, m.geom(g2).name))
        name = m.key(k).name
        if hits:
            hits.sort()
            for dist, a, b in hits[:8]:
                md(f"- {name}: {a} x {b}: {-dist * 1000:.1f} mm")
            log("WARN", "overlap", f"{name}: {len(hits)} interpenetrating part pairs "
                f"(worst {-hits[0][0] * 1000:.0f} mm: {hits[0][1]} x {hits[0][2]})")
        else:
            md(f"- {name}: none")
            log("PASS", "overlap", f"{name}: no interpenetration")


def check_ranges(m):
    bad = []
    for k in range(m.nkey):
        for a in range(m.nu):
            v = m.key_ctrl[k][a]
            lo, hi = m.jnt_range[m.actuator_trnid[a][0]]
            if not lo - 1e-6 <= v <= hi + 1e-6:
                bad.append(f"{m.key(k).name}:{m.actuator(a).name}={v:+.2f}")
    log("FAIL" if bad else "PASS", "ranges", ", ".join(bad) or "all keyframe targets in range")


def check_structure():
    pw, pt = S.LEG.plate
    z = 2 * pt * pw**2 / 6  # two side plates bending in the leg plane
    sigma = S.SERVO.stall_torque / z
    allow = S.MATERIAL.allow_stress
    md(f"\n## Structure: link side plates ({S.MATERIAL.name}, 2 x {pw * 1000:.0f} x {pt * 1000:.0f} mm)")
    md(f"bending at stall torque: {sigma / 1e6:.1f} MPa vs allowable {allow / 1e6:.0f} MPa "
       f"(printed, layer-dependent; impacts not covered)")
    lvl = "FAIL" if sigma > allow else "WARN" if sigma > 0.5 * allow else "PASS"
    log(lvl, "structure", f"plate stress {sigma / 1e6:.1f} MPa / {allow / 1e6:.0f} MPa allowable")


def check_power(holds):
    sv = S.SERVO
    n = len(build.JOINTS)
    md("\n## Power (2S LiPo)")
    for name, r in holds.items():
        amps = n * sv.idle_current + float(np.sum(sv.stall_current * r["tau"] / sv.stall_torque))
        hours = 0.8 * S.BATTERY_CAPACITY_AH / amps
        md(f"- {name} holding: {amps:.2f} A -> {hours * 60:.0f} min (80% of {S.BATTERY_CAPACITY_AH} Ah)")
    peak = n * sv.stall_current
    md(f"- worst case all servos stalled: {peak:.0f} A (battery must supply this briefly: "
       f">= {peak / S.BATTERY_CAPACITY_AH:.0f}C; wiring/fuse sized for it)")
    need_c = peak / S.BATTERY_CAPACITY_AH
    log("WARN" if need_c > S.BATTERY_C_RATING else "PASS", "power",
        f"peak {peak:.0f} A needs {need_c:.0f}C; battery rated {S.BATTERY_C_RATING}C "
        f"x {S.BATTERY_CAPACITY_AH} Ah")


def check_speed():
    L = S.LEG
    v = S.SERVO.no_load_speed * (L.thigh + L.shank)
    md(f"\n## Speed\nno-load {S.SERVO.no_load_speed:.1f} rad/s; hip swing alone moves the foot "
       f"at most {v:.2f} m/s (torque is ~0 at that speed: real gait well below)")
    log("INFO", "speed", f"foot speed bound from hip swing {v:.2f} m/s")


def main():
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    md("# Tripod model validation report\n")
    md(f"motor {S.SERVO.name}, material {S.MATERIAL.name}, model {SCENE.relative_to(ROOT)}\n")
    total = check_mass(m)
    holds = check_hold_and_torque(m, d, total)
    check_single_support(m, d, total)
    check_spider_gait(m, d)
    check_overlap(m, d)
    check_ranges(m)
    check_structure()
    check_power(holds)
    check_speed()

    md("\n## Summary")
    for lvl, c, msg in results:
        md(f"- **{lvl}** {c}: {msg}")
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    for lvl, c, msg in results:
        print(f"{lvl:5s} {c:9s} {msg}")
    print(f"report: {REPORT}")
    return 1 if any(r[0] == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
