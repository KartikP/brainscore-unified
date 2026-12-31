# Install

UMI is four Python packages that are installed together: `core` (the interface), `vision` and `language` (classic Brain-Score models and benchmarks), and `unified` (wrappers, new models and benchmarks, experiment tools). The three peer packages are not on PyPI at the versions UMI needs, so all four are installed from their checkouts.

## Requirements

- Linux, or macOS 15 or later on Apple silicon (the pinned torch has no wheel for an Intel Mac, and `setup.sh` stops there; the pinned netCDF4 has no wheel for an earlier macOS), about 10 GB of free disk, and outbound HTTPS to GitHub.
- `git`. On macOS, git comes with the Xcode Command Line Tools: `xcode-select --install`.
- `conda` (Miniforge or Miniconda). The set-up uses conda-forge only: it never contacts Anaconda's default channels and accepts no terms of service for you. Without conda, install Miniforge:

  ```bash
  curl -fsSLO "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
  bash "Miniforge3-$(uname)-$(uname -m).sh" -b -p "$HOME/miniforge3"   # -b: no questions
  eval "$("$HOME/miniforge3/bin/conda" shell.bash hook)"            # conda in this shell
  ```

  To have conda in each new terminal, run `"$HOME/miniforge3/bin/conda" init "$(basename "$SHELL")"` once.
- `python3` on the PATH: `setup.sh` reads `install/peer-revisions.json` with it before the environment exists. The conda base environment gives one.

`install/environment-unified.yml` sets Python 3.14, the tested version. The tested versions of the libraries that can move a score or break an import are in `install/v2-constraints.txt`: NumPy 2.5, pandas 3.1, xarray 2026.12, SciPy 1.18, PyTorch 2.16, scikit-learn 1.7 (always below 1.8), Transformers 5.27 and importlib-metadata below 5. `pyproject.toml` accepts wider ranges (Python 3.11 to 3.14), but the tested versions need Python 3.12 or later.

## On a new machine

```bash
mkdir brainscore-umi && cd brainscore-umi    # empty folder for the four repositories
base=https://raw.githubusercontent.com/KartikP/brainscore-unified/unified-model-interface-v2/install
curl -fsSLO "$base/setup.sh"
curl -fsSLO "$base/environment-unified.yml"
bash setup.sh                       # clones the four repositories and builds the environment
conda activate brainscore-unified
```

`setup.sh`:

1. Clones `unified/` at the `unified-model-interface-v2` branch, and `core/`, `vision/` and `language/` at the commits that `unified/install/peer-revisions.json` names. A repository that is already there must be on that branch or at its pinned commit, else the script stops.
2. Writes `install-manifest.txt` (the commit of each repository; keep it) and a short `README.md` in the folder.
3. Creates the conda environment from `environment-unified.yml`. It refuses an environment name that exists, and it checks this before the first clone: give another name with `UMI_ENV_NAME=<name> bash setup.sh`.
4. Installs the four repositories as editable packages, with the notebook extras, against `v2-constraints.txt`.
5. Runs `pip check`, imports the four packages, checks the Transformers cache operation that language scoring uses, and runs `python -m brainscore.doctor` (`--lock` runs `python -m brainscore.doctor --lock`).

### Update an install

From the workspace folder:

```bash
bash setup.sh --update     # for another environment name: UMI_ENV_NAME=<name> bash setup.sh --update
```

`setup.sh --update`:

1. Checks the install before it changes anything. The environment must exist and be the one that `install-manifest.txt` names. Each of the four repositories must have no changed files and be at the commit of `install-manifest.txt`. The Python of the environment must be the one that the new `environment-unified.yml` names. If a check fails, the script stops and changes nothing.
2. Moves `unified/` to the tip of the `unified-model-interface-v2` branch, and `core/`, `vision/` and `language/` to the commits that the new `unified/install/peer-revisions.json` names.
3. Runs the same `pip install` with `v2-constraints.txt` in the existing environment, then the same checks as the set-up.
4. Writes `install-manifest.txt` and `README.md` again. Other files in the workspace folder do not change.

If a step fails after a repository moved, `install-manifest.txt` still names the installed commits, and the file `unified/.git/brainscore-update` names the new ones. Repair the cause, then run `bash setup.sh --update` again.

`--update` runs the copy of `setup.sh` in the workspace folder. The new `unified/install/` can hold a newer `setup.sh` or `environment-unified.yml`; the script then tells you. Copy the two files into the workspace folder and run `bash setup.sh --update` again. The update does not apply a change of the environment file: for that, make a new environment from the same folder with `UMI_ENV_NAME=<new name> bash setup.sh`.

When the new version needs another Python, `--update` stops before it moves a repository. Make a new install: in a new empty folder, download the two files as in [On a new machine](#on-a-new-machine) and run `UMI_ENV_NAME=<new name> bash setup.sh`.

`--update` does not update an install made with `--lock`. Make a new install with `bash setup.sh --lock` in a new folder.

### Several installs on one machine

Run each install in its own empty folder, with its own environment name: `UMI_ENV_NAME=<name> bash setup.sh`, then `conda activate <name>`.

The caches belong to the user account, not to an install: results (`~/.result_caching`), hosted data (`~/.brainio`), local data (`~/brainscore-data`) and model weights (`~/.cache/huggingface`, `~/.cache/torch`, and `~/.brain-score` for the weights some Brain-Score 2.0 models fetch). Two installs of different code then read each other's cached results. To keep an install apart, point each cache at a folder of that install before you start Python:

```bash
export RESULTCACHING_HOME=~/umi-a/cache/results BRAINIO_HOME=~/umi-a/cache/brainio \
       BRAINSCORE_DATA_HOME=~/umi-a/data \
       HF_HOME=~/umi-a/cache/huggingface TORCH_HOME=~/umi-a/cache/torch
```

These exports do not move `~/.brain-score`: the Brain-Score 2.0 weight cache stays shared between installs.

## With the four repositories already side by side

`setup.sh` and the environment file are for a machine with no checkout. The packages declare only broad bounds; `v2-constraints.txt` holds the tested versions, so keep the `-c` option:

```bash
# From the folder that holds core/, vision/, language/, unified/
conda create -y -n brainscore-unified --override-channels -c conda-forge python=3.14
conda activate brainscore-unified
python -m pip install -c unified/install/v2-constraints.txt \
    -e ./core -e ./vision -e ./language -e "./unified[notebooks,test]"
python -m pip check
```

To use `environment-unified.yml` here, copy it beside the repositories first: conda reads its relative `-e ./core` entries from the folder of the file, so in place `./core` becomes `unified/install/core`. Use `conda env create -f`, not `conda create -f` (there `-f` means force).

## The full lock (the scoring platform)

On Linux x86_64 with CUDA 13.2, `bash setup.sh --lock` installs the Python and every package (also `pip`, `setuptools` and `wheel`) at the version of `unified/install/lock-linux-py314-cu132.txt`, then the four repositories with `--no-deps`. On another platform the option stops with a message. Do not combine the lock with `v2-constraints.txt`: that file is the CPU test profile.

The lock installs its own CUDA libraries, and it ran on NVIDIA driver 580.126.09. A system CUDA folder in `LD_LIBRARY_PATH` can hide them: a convolution then stops with `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`. Remove that folder from the variable before you start Python.

`setup.sh --lock` accepts only git checkouts on the branch or at the pinned commits. For other code (an archive, a branch in work), run its three steps from the workspace folder:

```bash
LOCK=unified/install/lock-linux-py314-cu132.txt
conda create -y -n brainscore-unified --override-channels -c conda-forge "python==$(sed -n 's/^# python==\([0-9.]*\)$/\1/p' $LOCK)" pip
conda run -n brainscore-unified python -m pip install -r $LOCK
conda run -n brainscore-unified python -m pip install --no-deps -e ./core -e ./vision -e ./language -e ./unified
```

Code without `.git` (an archive) names its commit in a file `COMMIT` in the folder of each repository (`git rev-parse HEAD > COMMIT` when the archive is made); a score then records it in `code_commits`, else None (not known).

## Check the installation

```bash
python -m brainscore.doctor
```

This checks package versions, the imports and that the result cache is writable, and prints the environment fingerprint and the math threads that every score records. On Linux x86_64 with Python 3.14, in an install from the checkouts, it also gives the number of packages that differ from the full lock. This number is information, not a problem: the normal install holds only the tested versions of `v2-constraints.txt`. To compare with the scoring platform, install with `bash setup.sh --lock` and run `python -m brainscore.doctor --lock`. That lists each difference as a problem; on a platform with no lock it stops with a message. `setup.sh --lock` runs this check. A cache variable that you set (`RESULTCACHING_HOME`, `BRAINIO_HOME`, `BRAINSCORE_DATA_HOME`, `HF_HOME`, `TORCH_HOME`) to a folder on a drive that is not there (`/Volumes/<name>`, `/mnt/<name>`, `/media/<user>/<name>`) is a problem here, and `score()` refuses it; no folder is made on the system disk. Connect the drive, or set the variable to a folder on a drive that is there before you start Python. For the result cache, `RESULTCACHING_DISABLE=1` turns caching off. An empty mount folder on Linux looks like a normal folder, so this check does not see it.

Lesson 1 gives response times for four words from a small synthetic subject and downloads nothing; it is the first local result:

```bash
cd unified/notebooks/lessons
jupyter nbconvert --to notebook --execute --stdout 01_your_first_subject.ipynb >/tmp/umi-lesson01.ipynb
```

## Environment variables

Brain-Score works with none of these variables set. Set a variable before you start Python: some are read only at import.

| Name | Default | What it controls |
| --- | --- | --- |
| `RESULTCACHING_HOME` | `~/.result_caching` | The folder of cached results and activations. |
| `RESULTCACHING_DISABLE` | not set (caching on) | `1` turns the result cache off; a comma-separated list of name prefixes turns it off only for those. |
| `RESULTCACHING_CACHEDONLY` | not set (results are computed when not cached) | `1` gives cached results only, and a result that is not cached is an error; a comma-separated list of name prefixes does so only for those. |
| `BRAINIO_HOME` | `~/.brainio` | The folder of hosted data downloads, and of local builds that are identical to a hosted file. |
| `BRAINIO_CHUNKS` | `{}` | The `chunks` with which a hosted assembly opens in xarray when Dask is installed, as a Python dict literal (`{'presentation': 1000}`). Brain-Score Core reads it. |
| `BRAINSCORE_HOME` | `~/.brain-score` | The folder of model files that Brain-Score Core downloads from the Brain-Score storage, such as the HMAX patch set and the VOneNet weights. Brain-Score Core reads it. |
| `BS_INSTALL_DEPENDENCIES` | `yes` | `yes` installs the `requirements.txt` of a Brain-Score 2.0 plugin when it loads, at the versions already installed; `newenv` scores a Brain-Score 2.0 model and benchmark in a new conda environment with the versions of the plugins; `no` installs nothing. No value installs the `requirements.txt` of a plugin of `brainscore` (or of an outside package): install it yourself with `pip install -r <plugin folder>/requirements.txt`, the command that the load error gives. `yes` and `newenv` also let the NodeKit, CogGym and Mario plugins make their environment. |
| `BRAINSCORE_DATA_HOME` | `~/brainscore-data` | The folder of local data: sources, local builds and the files that you supply. It must be an absolute path or start with `~`. |
| `BRAINSCORE_REGIONS_PER_PASS` | `all` | `all` records all regions of a session in one model pass where possible; `one` gives each region its own pass, for less peak memory. |
| `BRAINSCORE_SKIP_MODEL_DOWNLOAD_CHECK` | not set | `1` lets a large model checkpoint download; without it, the load stops first and states the size (see [model downloads](../reference/model_downloads.md)). |
| `BRAINSCORE_ENVIRONMENTS_HOME` | `~/.brain-score/environments` | The folder in which the NodeKit, CogGym and Mario plugins make the environment of their outside library. It must be an absolute path or start with `~`. |
| `BRAINSCORE_QWEN25_05B_PATH` | not set | A local checkpoint folder for [`qwen2.5-0.5b-instruct`](../../brainscore/models/qwen25_05b_instruct/README.md); when set, the model loads from it with no download. |
| `TRIBE_V2_PYTHON` | not set | The Python of the own environment of [`tribe-v2`](../../brainscore/models/tribe_v2/README.md); the two TRIBE v2 models need it, and without it they stop with an error. |
| `TRIBE_V2_CACHE` | `~/.cache/tribe-v2` | The folder of the TRIBE v2 weights and features. |
| `XDG_CACHE_HOME` | `~/.cache` | The parent folder of the default Hugging Face home (`huggingface`) and of the default PyTorch cache (`torch`). |
| `HF_HOME` | `$XDG_CACHE_HOME/huggingface`, normally `~/.cache/huggingface` | The Hugging Face home: the downloaded models and data sets (`hub`) and the stored token. The Hugging Face library reads it. The V-JEPA v1 plugin uses it in another way: its checkpoint goes in `vjepa_v1` under `HF_HOME` if it is set, else under `XDG_CACHE_HOME`, else under `~/.cache`. |
| `HF_HUB_CACHE`, `TRANSFORMERS_CACHE` | `$HF_HOME/hub`; `TRANSFORMERS_CACHE` not set | The folder of downloaded Hugging Face models. The Hugging Face library reads `HF_HUB_CACHE`; Transformers 4 still reads `TRANSFORMERS_CACHE`, and it then has priority. The download check of [model downloads](../reference/model_downloads.md) looks for a checkpoint in the same folder. |
| `HF_TOKEN` | not set | A Hugging Face token, for a gated model page or data set; `hf auth login` stores one in place of it. The Hugging Face library reads it, not Brain-Score. |
| `TORCH_HOME` | `$XDG_CACHE_HOME/torch`, normally `~/.cache/torch` | The PyTorch weight cache. PyTorch reads it, not Brain-Score. |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_PROFILE` | not set | AWS credentials for hosted data. boto3 reads them; an AWS configuration file or a role also works. Without credentials, a request for hosted data is sent again with no signature, so public files need no credentials. |
| `AWS_REGION` | the region of the AWS configuration | The region of an Amazon Bedrock request. |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY` | not set | The key of each API model provider. |
| `EWOK_ARCHIVE_PASSWORD` | not set | The password of the protected EWoK archive, from the terms of use of its authors. Only the EWoK local build reads it. |

`BRAINSCORE_ENVIRONMENTS_HOME`, the two `TRIBE_V2_` names, `AWS_REGION`, the four API key names and `EWOK_ARCHIVE_PASSWORD` are needed only for the plugins that the table names. The plugins that need an access that the install does not give are listed in [Data](data.md#plugins-that-need-access).

## Hardware

- CPU: the lessons run on CPU. The installed PyTorch wheel follows the platform default.
- Apple silicon: the standard macOS arm64 PyTorch wheel includes MPS. Check it with `python -c "import torch; print(torch.backends.mps.is_available())"`. Small models run on MPS; large Qwen, BLIP-2, V-JEPA, video and multimodal scoring do not fit a laptop. [Laptop](laptop.md) gives measured pairs on a machine with 16 GB and no GPU, and three float16 models on a CPU (MPS is not verified).
- NVIDIA CUDA: check the wheel and the driver with `python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"`. If CUDA is not available, install the PyTorch wheel for the CUDA runtime of the machine from the PyTorch package index, then run `python -m pip check` again.

## Troubleshooting

| Symptom | Cause and remedy |
| --- | --- |
| `Error: conda environment '...' already exists` | `setup.sh` does not change an environment, and stops before the first clone. To bring that install to a newer version, run `bash setup.sh --update`. Else remove the environment, or choose another name with `UMI_ENV_NAME`. |
| `Error: ... has local changes` or `... not at the commit of install-manifest.txt` | `setup.sh --update` changed nothing. Commit or remove the changes, or move the repository back to the commit of `install-manifest.txt`, then run it again. |
| `Error: the environment '...' has Python ..., and the new version needs Python ...` | `setup.sh --update` changed nothing, because it cannot change the Python of an environment. Make a new install in a new empty folder ([Update an install](#update-an-install)). |
| `CondaValueError: prefix already exists` | That environment name is taken; use `-n` with another name. |
| `PackagesNotFoundError: install/environment-unified.yml` | `conda create -f` means force. Use `conda env create -f`. |
| `./core is not a valid editable requirement` | Copy the environment file beside the repositories first (see above). |
| A package imports but `pip check` fails | The install is not valid. Make the environment again; an import alone does not prove that the dependencies agree. |
| `ModuleNotFoundError: brainscore` | Check the four editable installs with `python -m pip show brainscore brainscore-core brainscore-vision brainscore-language`; repair them from the workspace folder with `python -m pip install -c unified/install/v2-constraints.txt -e core -e vision -e language -e "unified[notebooks]"`. |
| A cached result does not show a code change | Brain-Score caches scores and activations. Use a separate `RESULTCACHING_HOME` for experiments that change model state or hooks; see [Perturb and select units](perturb_and_select_units.md#interventions). |

**Next:** [Lesson 1](../../notebooks/lessons/01_your_first_subject.ipynb).
