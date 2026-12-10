# Cell 1 of 3: find the repo in the input dataset, install the training environment.
# Paste into the first Kaggle cell. Needs: Accelerator = GPU T4, Internet = on.
import os, shutil, subprocess, zipfile
from pathlib import Path

INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("OCTO_WORK", "/tmp/octo"))        # code + venv (not exported)
OUT = Path(os.environ.get("KAGGLE_OUT", "/kaggle/working"))  # only the logs zip goes here
TRAIN = WORK / "train"


def sh(cmd: str) -> None:
  print("$", cmd, flush=True)
  subprocess.run(cmd, shell=True, check=True)


def find_repo(root: Path) -> Path | None:
  for p in root.rglob("train/pyproject.toml"):
    return p.parent.parent
  return None


subprocess.run("nvidia-smi", shell=True)

shutil.rmtree(WORK, ignore_errors=True)
src = find_repo(INPUT)
if src is None:  # dataset kept as a .zip
  zips = sorted(INPUT.rglob("*.zip"))
  assert zips, f"no repo folder or zip under {INPUT}: add the dataset as input"
  tmp = WORK.parent / "octo_unzip"
  shutil.rmtree(tmp, ignore_errors=True)
  zipfile.ZipFile(zips[0]).extractall(tmp)
  src = find_repo(tmp)
  assert src is not None, f"{zips[0]} has no train/pyproject.toml"
shutil.copytree(src, WORK)
print("repo:", src, "->", WORK)

if shutil.which("uv") is None:
  sh("pip install -q uv")
sh(f"cd {TRAIN} && uv sync 2>&1 | tail -n 3")
print("setup done")
