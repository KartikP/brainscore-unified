# Installing Brain-Score UMI (cold machine)

These three files are the bootstrap. `setup.sh` clones unified at the
`unified-model-interface-v2` branch and core, vision and language at the commits it
pins in `peer-revisions.json`, builds the pinned conda environment, and runs a
consistency check.

## One-liner (no prior checkout)

~~~bash
mkdir brainscore-umi && cd brainscore-umi    # empty folder for the four repositories
base=https://raw.githubusercontent.com/KartikP/brainscore-unified/unified-model-interface-v2/install
curl -fsSLO "$base/setup.sh"
curl -fsSLO "$base/environment-unified.yml"
bash setup.sh          # clones the four repositories, builds the environment
conda activate brainscore-unified
~~~

Override the env name with `UMI_ENV_NAME=my-env bash setup.sh` if `brainscore-unified`
already exists.

## With the four repositories already present

`setup.sh` and the environment file are for a machine with no checkout. If `core/`,
`vision/`, `language/` and `unified/` already sit side by side, skip both. The packages
declare only broad bounds; `v2-constraints.txt` holds the tested versions, so keep the
`-c` option:

~~~bash
cd <workspace-root>           # holds core/, vision/, language/, unified/
conda create -y -n brainscore-unified --override-channels -c conda-forge python=3.11
conda activate brainscore-unified
python -m pip install -c unified/install/v2-constraints.txt -e ./core -e ./vision -e ./language -e "./unified[notebooks,test]"
python -m pip check
python -m brainscore.doctor
~~~

Do not point conda at `install/environment-unified.yml` in place. Its `-e ./core`
entries are relative, and conda runs its pip step from *the file's own directory*, so
`./core` becomes `unified/install/core`:

~~~
ERROR: ./core is not a valid editable requirement.
CondaEnvException: Pip failed
~~~

Invoking conda from the workspace root does not help. The file itself has to be there.
`setup.sh` downloads it to the workspace root, which is why the bootstrap never hits
this. To use the file directly, `cp` it beside the repositories first.

### The full lock with checkouts that `setup.sh --lock` refuses

`setup.sh --lock` accepts only git checkouts: unified on `unified-model-interface-v2`, and
core, vision and language on that branch or at the commits of `peer-revisions.json`. For
other code (archives, a branch in work), run its three lock steps from the workspace root:

~~~bash
LOCK=unified/install/lock-linux-py311-cu124.txt
conda create -y -n brainscore-unified --override-channels -c conda-forge "python==$(sed -n 's/^# python==\([0-9.]*\)$/\1/p' $LOCK)" pip
conda run -n brainscore-unified python -m pip install -r $LOCK
conda run -n brainscore-unified python -m pip install --no-deps -e ./core -e ./vision -e ./language -e ./unified
~~~

Code without `.git` (an archive) names its commit in a file `COMMIT` in each repository's
folder (`git rev-parse HEAD > COMMIT` when the archive is made); a score then records it in
`code_commits`, else None.

## Common mistakes

| Symptom | Cause |
| --- | --- |
| `PackagesNotFoundError: install/environment-unified.yml` | `conda create -f` means *force*. Use `conda env create -f`. |
| `./core is not a valid editable requirement` | copy the yml to the workspace root first; conda resolves its relative paths from the file's own directory |
| `CondaValueError: prefix already exists` | that env name is taken; use `-n` with another name |

## Requirements

- `conda` (miniforge or miniconda). `setup.sh` uses conda-forge only: it never contacts
  Anaconda's default channels and accepts no terms of service on your behalf. Without conda,
  install Miniforge (Linux or macOS):

  ~~~bash
  curl -fsSLO "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
  bash "Miniforge3-$(uname)-$(uname -m).sh" -b -p "$HOME/miniforge3"   # -b: no questions
  eval "$("$HOME/miniforge3/bin/conda" shell.bash hook)"            # conda in this shell
  ~~~
- `git`, outbound HTTPS to GitHub, ~10 GB free disk.

## After installing

`setup.sh` writes `install-manifest.txt` with the exact commit of each repo. Keep it.
First run:
`unified/notebooks/lessons/01_your_first_subject.ipynb`.

See [SETUP.md](SETUP.md) for supported versions, hardware notes (CPU / Apple MPS /
NVIDIA CUDA), and troubleshooting.

## A model with its own environment

A model plugin whose code needs a package version outside this environment (for example another transformers)
states its environment in its folder. `requirements.txt` names what the model code needs; the load checks it.
`requirements.lock` holds every package of `requirements.txt` at one version, and the rest of the environment the
model ran in, each version with the sha256 of its files. The exception is a platform build (torchaudio,
torchvision, torchcodec): it is built for one torch build, so `requirements.txt` states it with one exact version
and it comes from the PyTorch index of your torch. A stated environment never changes numpy, scipy, scikit-learn,
pandas, xarray or torch; the load refuses a plugin whose files would.

Loading such a model here stops before any download with one sentence that names the needed version and the one
command, run from this environment (`<plugin>` is the folder name, for example `minicpm_o`):

~~~bash
python -m venv --system-site-packages ~/.brain-score/environments/<plugin> && \
  ~/.brain-score/environments/<plugin>/bin/python -m pip install --no-deps --require-hashes -r brainscore/models/<plugin>/requirements.lock
# only when requirements.txt states platform builds: one step for each, as the refusal names them, from the
# index of your torch's build (no --index-url when torch has no build tag, as on macOS):
~/.brain-score/environments/<plugin>/bin/python -m pip install --no-deps <build>==<version> --index-url https://download.pytorch.org/whl/<torch build>
~~~

The lock is installed with `--require-hashes`, and the last steps install only the platform builds, so nothing
the lock holds is resolved again. A stated environment is used only for the plugin that states it: score every
other model from this environment. A plugin drops its statement once this environment satisfies its
`requirements.txt` (a test fails until it does). Then run your script with `~/.brain-score/environments/<plugin>/bin/python`.
This environment is not changed. Every score of such a model states, in its registration, `stated_environment`:
the plugin, the lines of `requirements.txt`, the installed version of every package of the two files and of the
scoring stack, and `differs_from_lock` (each installed version that is not the locked one). In `software` it states
the environment fingerprint. These scores are outside the bit-for-bit reference table.

## Reproduce the reviewed peer revisions

The candidate peer versions are not published on PyPI. Supply all four local
repositories in one pip operation, as above, or build all four wheels before
installing them together. An isolated install of unified alone cannot resolve
these candidate dependencies from PyPI.

`peer-revisions.json` records the core, vision, and language commits that integration
CI uses for this unified revision. It names the last pinned set: a branch in work can
need later peer commits than the ones it names. For a fresh workspace, first clone
unified at the revision you want to evaluate, then run from the workspace root:

```bash
git clone --branch unified-model-interface-v2 https://github.com/KartikP/brainscore-unified.git unified
# Clone core, vision, language at the pinned commits
python3.11 - <<'PYTHON'
import json, subprocess
from pathlib import Path
peers = json.loads(Path('unified/install/peer-revisions.json').read_text())
for name, revision in peers.items():
    subprocess.run(['git', 'clone', '--no-checkout',
                    f'https://github.com/brain-score/{name}.git', name], check=True)
    subprocess.run(['git', '-C', name, 'checkout', '--detach', revision], check=True)
PYTHON
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -c unified/install/v2-constraints.txt -e ./core -e ./vision -e ./language -e "./unified[test]"
python -m pip check
python -m brainscore.doctor
python unified/examples/partner_integration.py --out /tmp/umi-first-experiment
```

Record the unified commit alongside the peer manifest. Use new output directories
for each experiment. This is a v2 integration profile, not approval for a general
production release or a replacement for CUDA scientific qualification.

## Check the installed packages

After building and installing the four candidate wheels, run from outside the
checkouts. Use absolute paths for the workspace, wheels and report:

```bash
python -I -m brainscore.validation.workspace \
  --root /path/to/workspace \
  --mode installed \
  --wheels /path/to/wheels \
  --out /path/to/reports/installed.json
```

This runs the same required offline tests as the source profile. It copies tests,
fixtures and examples into temporary directories, verifies installed package
files against the wheels, and rejects imports from source checkouts. Reports
include wheel hashes, package versions, import locations and skip reasons.
Each suite gets a temporary home and cache directories; result caching and model
downloads are disabled. Cache-integrity tests enable their own temporary caches.

This checks package contents and behavior. The separate new-user trial covers
installation from the guide, first-time data access and the first benchmark run.

## Run the offline CI on several candidates

`run_candidate.sh` holds every command of the GitHub Actions offline workflow.
The workflow calls one phase per step; a Linux machine with Python 3.11 runs all
of them. Give a local checkout path or `[owner/repo@]ref` for each repository
that changes; the other peers use the pins in `peer-revisions.json`:

```bash
# Each repository: a local checkout or owner/repo@ref
unified/install/run_candidate.sh --work ~/umi-candidate --venv ~/umi-candidate/venvs \
  --core ~/src/core --vision brain-score/vision@my-branch \
  --language ~/src/language --unified ~/src/unified all
```

Each job gets a fresh virtual environment and its own folder under
`~/umi-candidate/qualification`. As on GitHub, a failed step skips the rest of
its job, the jobs run independently, and any failure fails the run. Uncommitted
changes in a local checkout are built and tested: the script copies each local
checkout into a snapshot under `--work` and builds only the snapshot, so local
paths are only read. They must lie outside `--work` and `--venv`, and must not
contain symlinks that lead outside them; `--venv` must be a folder inside
`--work`. `--work` must not exist or must be empty, so give each run a new
folder. Use the script on copies (for example an rsync of a worktree to EC2),
never on the only copy of uncommitted work. Git hooks never run.
To run the same set on GitHub, start the offline workflow manually with the
`core_revision`, `vision_revision` and `language_revision` inputs (full SHAs).

## Check that the pins agree

`check_pins.py` reads the core pin and the unified pin at every site and fails
when they disagree. It also fails when the vision or language commit named in
`peer-revisions.json` has other code than the vision or language source it reads;
only the peer's pin files (`requirements-v2.txt`, `.github/workflows/umi-v2.yml`)
may differ. It compares the content of the two trees, not their history, so a
squash merge with the same files passes:

```bash
python unified/install/check_pins.py --root /path/to/siblings
python unified/install/check_pins.py --core <sha> --vision my-branch --language ../language
```
