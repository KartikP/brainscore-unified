#!/usr/bin/env bash
set -euo pipefail

# Brain-Score Unified Model Interface local bootstrap.
# Usage: bash setup.sh            the pinned environment (environment-unified.yml)
#        bash setup.sh --lock     the exact scoring platform (Linux x86_64, Python 3.14,
#                                 CUDA 13.2): the Python and every package (pip,
#                                 setuptools and wheel included) at the version of
#                                 unified/install/lock-linux-py314-cu132.txt
#        bash setup.sh --update   an install made by this script: unified to the branch tip,
#                                 core, vision and language to the commits that unified names,
#                                 the same pip install in the existing environment, the same checks
# Optional: UMI_ENV_NAME=my-env bash setup.sh
# Both create the environment from conda-forge only, so a fresh miniconda does not stop
# at the terms of service of Anaconda's default channels.

LOCK=0
UPDATE=0
case "${1:-}" in
    "") ;;
    --lock) LOCK=1 ;;
    --update) UPDATE=1 ;;
    *) echo "Usage: bash setup.sh [--lock | --update]" >&2; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then
    echo "Usage: bash setup.sh [--lock | --update] (one option; --update of a --lock install is not supported)" >&2
    exit 2
fi
if [[ "$LOCK" == 1 && ( "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ) ]]; then
    echo "Error: --lock installs the Linux x86_64 scoring platform; this is $(uname -s) $(uname -m)." >&2
    echo "Run bash setup.sh without --lock here." >&2
    exit 2
fi
if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" != "arm64" ]]; then
    echo "Error: on macOS UMI needs Apple silicon (arm64), because the pinned torch has no wheel for $(uname -m)." >&2
    exit 2
fi

WORKDIR="$(cd "$(dirname "$0")" && pwd)"
BRANCH="unified-model-interface-v2"
ENV_NAME="${UMI_ENV_NAME:-brainscore-unified}"
ENV_FILE="$WORKDIR/environment-unified.yml"
MANIFEST="$WORKDIR/install-manifest.txt"
# Written by --update before it moves a repository, removed when the update is installed:
# the commits of an update that is not complete. A second --update accepts them. It is in
# the Git folder of unified, so no file of the workspace folder is read or changed for it.
PENDING="$WORKDIR/unified/.git/brainscore-update"
PENDING_HEADER="# Brain-Score UMI update in progress: these commits are not installed yet"

fail() {
    local line
    for line in "$@"; do echo "$line" >&2; done
    exit 1
}

commit_in() {    # the commit that a manifest file ($1) names last for a repository ($2); empty if none
    awk -v name="$2" '$1 == name {commit = $3} END {print commit}' "$1" 2>/dev/null || true
}

pending_has() {    # true if an update that is not complete moved repository $1 to commit $2
    awk -v name="$1" -v commit="$2" '$1 == name && $3 == commit {found = 1} END {exit !found}' \
        "$PENDING" 2>/dev/null
}

clone_or_verify() {
    # Unified is cloned at the branch tip; core, vision and language at the commit
    # unified was tested with (install/peer-revisions.json), passed as $3.
    local name="$1"
    local url="$2"
    local pinned="${3:-}"
    local destination="$WORKDIR/$name"

    if [[ ! -e "$destination" ]]; then
        echo "Cloning $name at $BRANCH${pinned:+ (pinned to ${pinned:0:7})}"
        git clone --branch "$BRANCH" --single-branch --depth 1 "$url" "$destination"
        if [[ -n "$pinned" ]]; then
            git -C "$destination" fetch --quiet --depth 1 origin "$pinned"
            git -C "$destination" checkout --quiet "$pinned"
        fi
        return
    fi

    if [[ ! -d "$destination/.git" ]]; then
        echo "Error: $destination exists but is not a Git checkout." >&2
        exit 1
    fi

    if [[ -n "$pinned" && "$(git -C "$destination" rev-parse HEAD)" == "$pinned" ]]; then
        echo "$name already exists at the pinned ${pinned:0:7}"
        return
    fi
    local current_branch
    current_branch="$(git -C "$destination" branch --show-current)"
    if [[ "$current_branch" != "$BRANCH" ]]; then
        echo "Error: $name is on '${current_branch:-a detached commit}'; expected '$BRANCH'${pinned:+ or ${pinned:0:7}}." >&2
        echo "Use a clean checkout or switch that repository explicitly." >&2
        exit 1
    fi
    echo "$name already exists on $BRANCH"
}

echo "Brain-Score UMI local setup"
echo "Root: $WORKDIR"
echo "Environment: $ENV_NAME"

peer() {    # the commit that a peer-revisions.json on stdin pins for a peer repository ($1)
    python3 -c "import json, sys; print(json.load(sys.stdin)[sys.argv[1]])" "$1"
}

write_manifest() {
    # Record the exact commit of each repo so a run is reproducible / citable
    # (branches move; this pins what was actually installed). Each commit is read first,
    # then a complete file in the same folder replaces the manifest: a failed write leaves
    # the old manifest whole. mktemp makes a new file with a free name, so no file of the
    # user is written or removed.
    local r commit lines="" mode="" temporary
    for r in core vision language unified; do
        commit="$(git -C "$WORKDIR/$r" rev-parse HEAD)"
        lines="$lines$(printf '%-9s %s %s' "$r" "$BRANCH" "$commit")"$'\n'
    done
    if [[ "$LOCK" == 1 ]]; then mode=" --lock"; fi
    temporary="$(mktemp "$MANIFEST.XXXXXX")" \
        || fail "Error: could not make a temporary file beside $MANIFEST; the previous one is unchanged."
    # mktemp gives mode 600; the manifest gets the mode of a new file (0666 without the umask).
    if ! chmod "$(printf '%o' $(( 0666 & ~$(umask) )))" "$temporary" \
        || ! printf '%s\n%s\n%s' "# Brain-Score UMI install manifest" \
            "# environment $ENV_NAME (setup.sh$mode)" "$lines" > "$temporary" \
        || ! mv -f "$temporary" "$MANIFEST"; then
        rm -f "$temporary"
        fail "Error: could not write $MANIFEST; the previous one is unchanged."
    fi
    cat "$MANIFEST"
}

keep_unified_tip() {
    # A shallow clone cannot show that origin has the tip of the unified branch ($1), so
    # the tip stays on a local branch before the branch moves.
    local name="before-update-${1:0:7}" existing
    existing="$(git -C "$WORKDIR/unified" rev-parse --verify --quiet "refs/heads/$name" || true)"
    if [[ -z "$existing" ]]; then
        git -C "$WORKDIR/unified" branch "$name" "$1"
    elif [[ "$existing" != "$1" ]]; then
        fail "Error: unified has a branch $name at another commit. Rename it, then run --update again."
    fi
    echo "The previous tip of unified stays on the branch $name"
}

check_environment_python() {
    # --update keeps the environment, and pip cannot change its Python. The Python that the
    # unified commit $1 needs is in the "- python=" line of its environment file.
    local file needed installed
    file="$(git -C "$WORKDIR/unified" show "$1:install/environment-unified.yml")"
    needed="$(sed -n 's/^ *- python=\{1,2\}\([0-9]*\.[0-9]*\).*/\1/p' <<< "$file")"
    [[ -n "$needed" ]] || fail "Error: install/environment-unified.yml of unified ${1:0:7} names no Python." \
        "--update changed no repository."
    installed="$(conda run --name "$ENV_NAME" python -c \
        "import sys; print('python %d.%d' % sys.version_info[:2])" | sed -n 's/^python //p')" \
        || fail "Error: the Python of the environment '$ENV_NAME' does not run. --update changed no repository."
    if [[ "$installed" != "$needed" ]]; then
        fail "Error: the environment '$ENV_NAME' has Python ${installed:-(not known)}, and the new version needs Python $needed." \
             "--update changed no repository, and it cannot change the Python of an environment." \
             "Make a new environment: download the new setup.sh and environment-unified.yml into a new empty folder" \
             "(\"On a new machine\" in unified/docs/guides/install.md), then run there:" \
             "    UMI_ENV_NAME=<new name> bash setup.sh"
    fi
}

added_paths_present() {
    # The paths that commit $2 adds to repository $1 and that its working tree already holds
    # (an untracked or an ignored file), one a line.
    local path
    git -C "$WORKDIR/$1" diff --name-only -z --no-renames --diff-filter=A HEAD "$2" |
        while IFS= read -r -d '' path; do
            if [[ -e "$WORKDIR/$1/$path" || -L "$WORKDIR/$1/$path" ]]; then
                printf '    %s/%s\n' "$1" "$path"
            fi
        done
}

update_repositories() {
    # Every check comes before the first change of a repository.
    [[ -f "$MANIFEST" ]] || fail "Error: no $MANIFEST: --update is for an install that setup.sh made."
    local recorded r head target new pins found collisions=""
    recorded="$(awk '$1 == "#" && $2 == "environment" {print $3}' "$MANIFEST")"
    if grep -q '^# environment .*--lock' "$MANIFEST"; then
        fail "Error: this install was made with --lock; --update does not support it." \
             "Make a new install with bash setup.sh --lock in a new folder."
    fi
    if [[ "$recorded" != "$ENV_NAME" ]]; then
        fail "Error: this install uses the environment '${recorded:-(not recorded)}', not '$ENV_NAME'." \
             "Run UMI_ENV_NAME=$recorded bash setup.sh --update."
    fi
    [[ -d "$WORKDIR/unified/.git" ]] || fail "Error: $WORKDIR/unified is not a Git checkout."
    if [[ -L "$PENDING" || ( -e "$PENDING" && ! -f "$PENDING" ) ]] \
        || [[ -f "$PENDING" && "$(head -n 1 "$PENDING")" != "$PENDING_HEADER" ]]; then
        fail "Error: $PENDING is not a file that setup.sh wrote. Remove it, then run --update again."
    fi
    for r in unified core vision language; do
        [[ -d "$WORKDIR/$r/.git" ]] || fail "Error: $WORKDIR/$r is not a Git checkout."
        if [[ -n "$(git -C "$WORKDIR/$r" status --porcelain --untracked-files=no)" ]]; then
            fail "Error: $r has local changes. Commit or remove them, then run --update again."
        fi
        head="$(git -C "$WORKDIR/$r" rev-parse HEAD)"
        if [[ "$head" != "$(commit_in "$MANIFEST" "$r")" ]] && ! pending_has "$r" "$head"; then
            fail "Error: $r is at ${head:0:7}, not at the commit of install-manifest.txt (own commits or another checkout)." \
                 "--update changes no repository. Move $r back to that commit, or update it yourself."
        fi
    done
    [[ "$(git -C "$WORKDIR/unified" branch --show-current)" == "$BRANCH" ]] \
        || fail "Error: unified is not on $BRANCH. Switch it back, then run --update again."

    echo "Fetching the tip of $BRANCH for unified"
    git -C "$WORKDIR/unified" fetch --quiet --depth 1 origin "$BRANCH"
    new="$(git -C "$WORKDIR/unified" rev-parse FETCH_HEAD)"
    check_environment_python "$new"
    pins="$(git -C "$WORKDIR/unified" show "$new:install/peer-revisions.json")"
    for r in core vision language; do
        target="$(peer "$r" <<< "$pins")"
        if [[ "$(git -C "$WORKDIR/$r" rev-parse HEAD)" != "$target" ]]; then
            echo "Fetching $r ${target:0:7}"
            git -C "$WORKDIR/$r" fetch --quiet --depth 1 origin "$target"
        fi
    done
    # A file in a working tree that a new commit adds (untracked or ignored) stops the
    # update before the first move. Other untracked files, such as own notebooks, stay.
    for r in core vision language unified; do
        if [[ "$r" == unified ]]; then target="$new"; else target="$(peer "$r" <<< "$pins")"; fi
        found="$(added_paths_present "$r" "$target")"
        if [[ -n "$found" ]]; then
            collisions="$collisions"$'\n'"$found"
        fi
    done
    if [[ -n "$collisions" ]]; then
        fail "Error: the new commits add these files, and they exist in the working tree:$collisions" \
             "--update changed no repository. Move the files away, then run --update again."
    fi
    head="$(git -C "$WORKDIR/unified" rev-parse HEAD)"
    if [[ "$head" != "$new" ]]; then
        keep_unified_tip "$head"
    fi
    # Lines are added, not replaced: after a second failure, each commit that a repository
    # was moved to stays accepted. The last line of a repository is its target.
    [[ -f "$PENDING" ]] || echo "$PENDING_HEADER" > "$PENDING"
    for r in core vision language; do
        printf '%-9s %s %s\n' "$r" "$BRANCH" "$(peer "$r" <<< "$pins")" >> "$PENDING"
    done
    printf '%-9s %s %s\n' unified "$BRANCH" "$new" >> "$PENDING"
    # Only now do the checkouts move. The peers move with --detach, so their branches stay;
    # the previous tip of the unified branch stays on its own branch. --no-overwrite-ignore
    # also stops a checkout that would overwrite an ignored file.
    for r in core vision language; do
        git -C "$WORKDIR/$r" checkout --quiet --no-overwrite-ignore --detach "$(commit_in "$PENDING" "$r")"
    done
    git -C "$WORKDIR/unified" checkout --quiet --no-overwrite-ignore -B "$BRANCH" "$new"
    for r in core vision language unified; do
        echo "$r now at $(git -C "$WORKDIR/$r" rev-parse --short HEAD)"
    done
}

# Before any clone: setup.sh never changes an environment that exists, and --update
# needs the one it updates.
if conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
    if [[ "$UPDATE" == 0 ]]; then
        fail "Error: conda environment '$ENV_NAME' already exists." \
             "Choose another name with UMI_ENV_NAME, remove it explicitly, or run bash setup.sh --update."
    fi
elif [[ "$UPDATE" == 1 ]]; then
    fail "Error: conda environment '$ENV_NAME' does not exist; --update needs it." \
         "Give its name with UMI_ENV_NAME, or run bash setup.sh without --update."
fi

if [[ "$UPDATE" == 1 ]]; then
    update_repositories
else
    clone_or_verify unified "https://github.com/KartikP/brainscore-unified.git"
    pins="$(cat "$WORKDIR/unified/install/peer-revisions.json")"
    clone_or_verify core "https://github.com/brain-score/core.git" "$(peer core <<< "$pins")"
    clone_or_verify vision "https://github.com/brain-score/vision.git" "$(peer vision <<< "$pins")"
    clone_or_verify language "https://github.com/brain-score/language.git" "$(peer language <<< "$pins")"
    write_manifest
fi

# Orientation for the workspace root. The four repositories are separate checkouts, so
# nothing owns this directory and a fresh clone would otherwise have no landing page.
cat > "$WORKDIR/README.md" <<'ROOT_README'
# Brain-Score UMI workspace

Four repositories, one interface. `unified/` is where you start.

| Path | What it is |
| --- | --- |
| `unified/` | the cross-domain `brainscore` package: models, benchmarks, metrics, templates |
| `core/` | shared contracts, assemblies, scoring utilities |
| `vision/`, `language/` | domain models, benchmarks, and extraction helpers |

## Start here

```bash
conda activate brainscore-unified
python -m brainscore.doctor
jupyter notebook unified/notebooks/lessons/01_your_first_subject.ipynb
```

`python -m brainscore.doctor` prints which interpreter answered, whether every
dependency sits inside the range scoring is verified against, and which
user-supplied data assets are present. Run it whenever a result surprises you.
Drift is worth catching early because it moves scores rather than raising them
as errors. If the command cannot import `brainscore_core` at all, the active
environment is the wrong one — easy to do on a machine with several.

Then, in order:

1. [Manual](unified/docs/README.md) and [core concepts](unified/docs/concepts.md):
   the vocabulary. Twenty minutes, and it makes everything else legible.
2. [Lessons](unified/notebooks/README.md#lessons): thirteen short notebooks, each building on
   the last; then the [experiments](unified/notebooks/README.md#experiments), which use them
   on scientific questions.
3. [Manual](unified/docs/README.md): guides for scoring a model, running experiments,
   adding data, and extending UMI.

Install details, several installs on one machine, the full lock and troubleshooting are in
[the install page](unified/docs/guides/install.md).

`install-manifest.txt` records the exact commit of each repository from this install.
`bash setup.sh --update` brings this install to the newest version.
ROOT_README

if [[ ! -f "$ENV_FILE" ]]; then
    echo "Error: missing $ENV_FILE" >&2
    exit 1
fi

# Only conda-forge is used: the environment file lists it with `nodefaults`, and the lock
# path passes --override-channels. Anaconda's default channels, whose terms of service a
# fresh miniconda asks to accept, are never contacted; nothing is accepted on your behalf.
cd "$WORKDIR"
if [[ "$LOCK" == 1 ]]; then
    LOCK_FILE="$WORKDIR/unified/install/lock-linux-py314-cu132.txt"
    # The lock names the Python (line "# python==3.14.11"); the same line is read by the doctor.
    LOCK_PYTHON="$(sed -n 's/^# python==\([0-9.]*\)$/\1/p' "$LOCK_FILE")"
    if [[ -z "$LOCK_PYTHON" ]]; then
        echo "Error: $LOCK_FILE names no Python (a line '# python==3.14.11')." >&2
        exit 1
    fi
    conda create --yes --name "$ENV_NAME" --override-channels --channel conda-forge "python==$LOCK_PYTHON" pip
    # The lock also names pip, setuptools and wheel, so the next step ends with those versions.
    echo "Installing every package at the version of $LOCK_FILE"
    conda run --name "$ENV_NAME" python -m pip install -r "$LOCK_FILE"
    echo "Installing the four repositories from this checkout (their dependencies are in the lock)"
    conda run --name "$ENV_NAME" python -m pip install --no-deps \
        -e "$WORKDIR/core" \
        -e "$WORKDIR/vision" \
        -e "$WORKDIR/language" \
        -e "$WORKDIR/unified"
else
    if [[ "$UPDATE" == 0 ]]; then
        conda env create --name "$ENV_NAME" --file "$ENV_FILE"
    fi

    echo "Refreshing editable installs from this checkout"
    conda run --name "$ENV_NAME" python -m pip install \
        -c "$WORKDIR/unified/install/v2-constraints.txt" \
        -e "$WORKDIR/core" \
        -e "$WORKDIR/vision" \
        -e "$WORKDIR/language" \
        -e "$WORKDIR/unified[notebooks]"
fi

echo "Verifying package consistency"
conda run --name "$ENV_NAME" python -m pip check
conda run --name "$ENV_NAME" python -c "import brainscore, brainscore_core, brainscore_vision, brainscore_language; print('Brain-Score imports: OK')"
# Check the cache operation the code uses (slice_kv_cache), not one transformers
# version's method: transformers 5 removed to_legacy_cache, and both are supported.
conda run --name "$ENV_NAME" python -c "import torch; from transformers import DynamicCache; from brainscore_language.model_helpers.huggingface import slice_kv_cache; cache = DynamicCache(); kv = torch.zeros(1, 1, 3, 2); cache.update(kv, kv, 0); assert slice_kv_cache(cache, 2).get_seq_length() == 2; print('Transformers cache API: OK')"
conda run --name "$ENV_NAME" python -c "import numpy, sklearn, transformers, xarray; print('numpy', numpy.__version__); print('xarray', xarray.__version__); print('scikit-learn', sklearn.__version__); print('transformers', transformers.__version__)"
# Same check the user is told to run, so a fresh install is verified by the tool
# they will actually use rather than by a one-off snippet that can drift from it.
# --lock also lists each difference from the full lock as a problem (doctor --lock).
if [[ "$LOCK" == 1 ]]; then
    conda run --name "$ENV_NAME" python -m brainscore.doctor --lock
else
    conda run --name "$ENV_NAME" python -m brainscore.doctor
fi

if [[ "$UPDATE" == 1 ]]; then
    write_manifest
    rm -f "$PENDING"
    if ! cmp -s "$WORKDIR/setup.sh" "$WORKDIR/unified/install/setup.sh" \
        || ! cmp -s "$ENV_FILE" "$WORKDIR/unified/install/environment-unified.yml"; then
        echo
        echo "Note: unified/install now holds another setup.sh or environment-unified.yml than this folder."
        echo "Copy them here, then run bash setup.sh --update again:"
        echo "    cp unified/install/setup.sh unified/install/environment-unified.yml ."
        echo "If the environment file changed, a new environment can be necessary (the install page says how)."
    fi
fi

echo
echo "Setup complete."
echo "Activate with: conda activate $ENV_NAME"
echo "Start with: unified/docs/README.md, then unified/notebooks/lessons/01_your_first_subject.ipynb"
