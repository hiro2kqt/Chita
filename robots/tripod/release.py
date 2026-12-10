#!/usr/bin/env python3
"""Freeze the current model as releases/<spec.VERSION>/ with a short report.

Runs the whole loop (build, validate, strength, renders), then copies the
generated model, spec and images into the release folder and writes a
human-readable REPORT.md. Refuses to overwrite an existing release.

    .venv/bin/python robots/tripod/release.py
"""

import contextlib
import datetime
import io
import shutil
import sys
from pathlib import Path

import mujoco

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build  # noqa: E402
import render  # noqa: E402
import render_joints  # noqa: E402
import spec as S  # noqa: E402
import strength  # noqa: E402
import validate  # noqa: E402

ROOT = HERE.parents[1]

NOTES = {  # plain-language notes for known WARNs
    "gait": "Lifting one leg in the spider stance leaves 2 contacts (a line), so the body "
            "tips ~10-13 deg. The spider crawl must be dynamic, shift the body first, or "
            "use the body/tail as a 4th contact. Design property, not a tuning issue.",
}


def main():
    out = HERE / "releases" / S.VERSION
    if out.exists():
        raise SystemExit(f"{out} exists: bump spec.VERSION first")
    with contextlib.redirect_stdout(io.StringIO()):
        build.main()
        validate.main()
        strength.main()
        render.main(ROOT / "media/tripod_poses.png")
        render_joints.main(ROOT / "media")
    out.mkdir(parents=True)
    for f in ("robot.xml", "scene.xml", "actuators.json", "mass_ledger.json"):
        shutil.copy2(ROOT / "models/tripod" / f, out / f)
    shutil.copy2(HERE / "spec.py", out / "spec.py")
    for f in ("latest.md", "strength.md"):
        shutil.copy2(HERE / "reports" / f, out / f"details_{f.replace('latest', 'validation')}")
    (out / "img").mkdir()
    for img in [ROOT / "media/tripod_poses.png", *sorted((ROOT / "media").glob("tripod_joints_*.png"))]:
        shutil.copy2(img, out / "img" / img.name)

    m = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    total = m.body_subtreemass[1]
    sv = S.SERVO
    res = validate.results
    fails = [r for r in res if r[0] == "FAIL"]
    warns = [r for r in res if r[0] == "WARN"]
    hold = {r[2].split(":")[0]: r for r in res if r[1] == "torque"}
    support = next(r[2] for r in res if r[1] == "support")
    today = datetime.date.today().isoformat()

    L = [f"# Tripod robot model {S.VERSION}", "",
         f"Date: {today}. Status: **{'not ready (FAIL)' if fails else 'model checks pass; no training task yet'}**.",
         "",
         "Two main legs (5 servos each) and a rear leg that doubles as a tail "
         "(4 servos, point tip). Biped stance with the tail up, or a 3-leg spider "
         "stance (side hips turned out ~64 deg).", "",
         "![poses](img/tripod_poses.png)", "",
         "## Key numbers", "",
         "| | |", "|---|---|",
         f"| Mass | {total * 1000:.0f} g (servos {sum(i['mass'] for i in build.LEDGER.items if i['category'] == 'servo') * 1000:.0f} g) |",
         f"| Servos | {m.nu} x {sv.name}, stall {sv.stall_torque} Nm (6 V figure), {sv.no_load_speed} rad/s |",
         f"| Power | 2S LiPo {S.BATTERY_CAPACITY_AH * 1000:.0f} mAh {S.BATTERY_C_RATING}C |",
         f"| Frame | printed {S.MATERIAL.name} |",
         f"| Leg | thigh {S.LEG.thigh * 1000:.1f} mm, shank {S.LEG.shank * 1000:.1f} mm |", ""]
    L += ["## Is it physically plausible?", "",
          "| Check | Result |", "|---|---|"]
    for name, r in hold.items():
        L.append(f"| Hold {name} pose, servos only | holds; worst joint {r[2].split('worst ')[1].split(' (')[0]} "
                 f"({r[2].split('(')[1].split(' stall')[0]} of stall) |")
    for t in strength.RESULTS:
        L.append(f"| Lift: {t['name']} ({t['z0'] * 1000:.0f} -> {t['z1'] * 1000:.0f} mm) | "
                 f"{'OK' if t['ok'] else 'FAILS'}; worst {t['joint']} {t['pct']:.0%}; "
                 f"still lifts +{t['payload'] * 1000:.0f} g |")
    L.append(f"| Running, one foot | {support.split(': ', 1)[1]} |")
    L += ["", f"Checks: {sum(r[0] == 'PASS' for r in res)} pass, {len(warns)} warn, {len(fails)} fail.", ""]
    if fails or warns:
        L += ["## Open issues", ""]
        for lvl, c, msg in fails + warns:
            L.append(f"- **{lvl}** {NOTES.get(c, msg)}")
        L.append("")
    L += ["## Not modelled yet / to measure", "",
          "- Servo values tagged [TODO] in spec.py: 7.4 V stall torque, friction, "
          "backlash, firmware gain, bus latency (bench test one servo).",
          "- Battery sag, heat, printed-part flex, cable drag.", "",
          "## Files", "",
          "`scene.xml` / `robot.xml` (open with `python -m mujoco.viewer --mjcf=scene.xml`), "
          "`spec.py` (all inputs), `actuators.json` (motor parameters for mjlab), "
          "`details_*.md` (full check output), `img/`.", ""]
    (out / "REPORT.md").write_text("\n".join(L))
    print(f"released {S.VERSION} -> {out}")
    print("\n".join(L))


if __name__ == "__main__":
    main()
