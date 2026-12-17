---
name: submit-data
description: Add a dataset (stimuli, neural recordings or behavioral answers) to Brain-Score as a data plugin that reproduces a result of its paper, and prepare its pull request. Use when a user asks to submit, package or add a dataset.
---

# Submit a dataset

The guide is [Add a data plugin](../../../docs/guides/add_data.md); the build from the source is in
[Package a dataset from its source](../../../docs/guides/data.md#package-a-dataset-from-its-source).

## Before you start

Ask the user for these. Stop and ask again if one is missing; never guess one.

- The source and its version (a DOI, a URL, a release), the licence, and who may share the files.
- The access: public, an account, or a signed agreement. The user gets access; you never sign or accept for them.
- The citation of the paper and of the dataset (BibTeX from the source, not from memory).
- The published number or figure to reproduce, and the analysis of the paper that makes it.

Stop when the licence does not let Brain-Score share the files and the user does not want a local asset.

## Steps

1. Run `python -m brainscore.new data <identifier>` and replace the template in the order of
   `templates/new_data/README.md`.
2. Write the build script in `data_packaging/` that makes the files from the public source, and declare it
   with a `DataBuilder` ([How the files are built](../../../docs/guides/add_data.md#how-the-files-are-built)).
3. Give each `presentation` row the coordinates that the analysis needs: `stimulus_id`, participant, session,
   `repetition`, split; on `neuroid`: `neuroid_id` and region. State the units in `attrs`.
4. Pin the sha1 of each file. Data that may not be shared is a `LocalAsset`
   ([Hosted files](../../../docs/guides/add_data.md#hosted-files-and-data-you-may-not-share)).
5. Write `README.md`: source, version, licence, access, citation, what was excluded and why, and the
   `## Rebuild` block that the builder prints.

## Requirements

- From the packaged files alone, reproduce at least one published number or figure of the paper. Give the
  published value, the reproduced value and the difference.
- If the values do not agree, say so in the pull request. Never change the data to make them agree.
- Keep each trial; do not average repetitions in the files. Keep the excluded rows out, and list them.

## Tests to write

- `test.py` loads each identifier and checks the shapes, the coordinates and the absence of NaN.
- A build with `build=` adds a tiny made-up source to `SOURCES` in `tests/test_data/test_data_packaging.py`.
- A test of the reproduction that needs the real files is marked `pytest.mark.slow`.

## Checks to run

```bash
python -m brainscore.lint brainscore/data/<name>
pytest brainscore/data/<name>/test.py
pytest tests/test_data/test_data_packaging.py tests/test_package/test_plugin_registrations.py
python -m brainscore.data package <data identifier> --source <source folder>
```

Run the last one only on a source folder that the user gave you; it prints the sha1 of each file.
Never add `--accept-licence`: only the user accepts a licence.

## Done when

- [ ] Source, version, licence, access and citation are in `README.md`, from the user or the source.
- [ ] Each file has a pinned sha1, and the `## Rebuild` block equals the builder.
- [ ] The reproduction gives the published value, the reproduced value and the difference.
- [ ] Each check passes, or the pull request names the one that did not run.

## Pull request

- Branch from `unified-model-interface-v2`; the pull request targets it.
- Title and commits: `feat(data): add <identifier>`; one change for each commit.
- Fill in `.github/pull_request_template.md`. Add: the source and licence, where the files are (hosted, local
  asset), the reproduction (figure, published value, reproduced value), and each check that did not run.
- Never upload the files yourself. Say in the pull request where they are now.
