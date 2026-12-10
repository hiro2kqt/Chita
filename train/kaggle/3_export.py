# Cell 3 of 3: video of the newest checkpoint (optional), then zip the logs for download.
import shutil, subprocess
from pathlib import Path

r = subprocess.run("MUJOCO_GL=egl uv run python scripts/record_policy.py", shell=True,
                   cwd=TRAIN, capture_output=True, text=True)
print(r.stdout[-1500:] if r.returncode == 0 else "video skipped:\n" + r.stderr[-1500:])

shutil.copy(TRAIN / "train.log", TRAIN / "logs")
archive = shutil.make_archive(str(OUT / "tripod_logs"), "zip", TRAIN, "logs")
print(archive, f"{Path(archive).stat().st_size / 1e6:.1f} MB")
