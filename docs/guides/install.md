# Install

UMI is four Python packages that are installed together: `core` (the interface), `vision` and `language` (classic Brain-Score models and benchmarks), and `unified` (wrappers, new models and benchmarks, experiment tools). It needs conda, which installs Python 3.11, and git (on macOS, from the Xcode Command Line Tools: `xcode-select --install`).

## On a new machine

```bash
mkdir brainscore-umi && cd brainscore-umi    # empty folder for the four repositories
base=https://raw.githubusercontent.com/KartikP/brainscore-unified/unified-model-interface-v2/install
curl -fsSLO "$base/setup.sh"
curl -fsSLO "$base/environment-unified.yml"
bash setup.sh                       # clones the four repositories and builds the environment
conda activate brainscore-unified
```

To keep several installs on one machine, run each in its own empty folder and give each its own
environment name: `UMI_ENV_NAME=<name> bash setup.sh`, then `conda activate <name>`. The caches
are shared unless you move them: [Several installs on one machine](../../install/README.md#several-installs-on-one-machine).

## With the four repositories already side by side

```bash
# From the folder that holds core/, vision/, language/, unified/
conda create -y -n brainscore-unified --override-channels -c conda-forge python=3.11
conda activate brainscore-unified
python -m pip install -c unified/install/v2-constraints.txt \
    -e ./core -e ./vision -e ./language -e "./unified[notebooks,test]"
```

## Check the installation

```bash
python -m brainscore.doctor
```

This checks package versions and that the result cache is writable, and prints the environment fingerprint and the math threads that every score records. If the cache points to a drive that is not mounted, set `RESULTCACHING_HOME=/some/writable/folder` before starting Python, or `RESULTCACHING_DISABLE=1` to turn caching off.

More detail, including common conda mistakes, is in [install/README.md](../../install/README.md).

**Next:** [Lesson 1](../../notebooks/lessons/01_your_first_subject.ipynb).
