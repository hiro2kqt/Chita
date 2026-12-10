# Training on Kaggle

Free GPU (T4, ~30 h/week). A T4 runs about as fast as a laptop RTX 3050, so one
3000-iteration run takes roughly 1-2 h.

## 1. Upload the code as a private dataset

On a machine with the repo (WSL shown):

```bash
cd ~/octo && git pull
git archive --format=zip -o ~/octo.zip HEAD
cd ~ && explorer.exe .   # opens the folder in Windows Explorer
```

`git archive` packs only committed files (no logs, no `.venv`, no `.git`).
Kaggle -> **Datasets -> New Dataset** -> upload `octo.zip`, visibility **Private**.
To update later: open the dataset -> **New Version** -> upload the new zip.

## 2. Notebook

**Code -> New Notebook**, then in the right panel:

- **Add Input** -> your dataset
- **Session options**: Accelerator **GPU T4 x2** (not P100: too old for torch 2.9), Internet **on**
  (needs a verified phone number)

Make 3 code cells and paste one file into each, in order:

| cell | file | time |
|---|---|---|
| 1 | `1_setup.py` | ~3-5 min (finds the repo, installs uv + packages) |
| 2 | `2_train.py` | the run; settings at the top (`NUM_ENVS`, `MAX_ITERATIONS`, `RUN_NAME`) |
| 3 | `3_export.py` | video of the last checkpoint + `tripod_logs.zip` |

Test first with **Run All** and `MAX_ITERATIONS = 20`. For the real run use
**Save Version -> Save & Run All (Commit)**: it runs in the background (12 h limit)
and the browser can be closed.

## 3. Results

Open the saved version -> **Output** -> download `tripod_logs.zip`. Unzip it into
`train/` on your machine, then:

```bash
uv run tensorboard --logdir logs
```
