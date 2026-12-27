# The install folder

To install, read [the install page](../docs/guides/install.md). This folder holds the files that the install and the checks use:

| File | What it is |
| --- | --- |
| `setup.sh` | The set-up for a machine with no checkout: clones the four repositories, builds the conda environment, checks it. `--lock` installs the full lock; `--update` brings an install to the newest version. |
| `environment-unified.yml` | The conda environment that `setup.sh` builds (conda-forge only). Its `-e ./core` entries are relative: put the file beside the repositories before you use it. |
| `v2-constraints.txt` | The tested versions of the shared dependencies; give it to pip with `-c`. |
| `lock-linux-py314-cu132.txt` | Every package at one version for Linux x86_64, Python 3.14 and CUDA 13.2 (`setup.sh --lock`). |
| `peer-revisions.json` | The core, vision and language commits that this unified revision is tested with. |
| `check_pins.py` | Fails when the pin sites of the four repositories name different commits. |
| `run_candidate.sh` | The commands of the offline GitHub workflow, to run on one set of four checkouts. |
| `integration-tests.json` | The integration test profiles that `brainscore.validation.integration` runs. |
| `openpi-client-tests.txt`, `openpi-instrumentation-tests.txt` | The requirements of the two OpenPI test jobs. |

How to run the checks and the tests is in [tests/README.md](../tests/README.md).
