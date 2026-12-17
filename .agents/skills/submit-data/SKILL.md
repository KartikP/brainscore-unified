---
name: submit-data
description: Add a dataset (stimuli, neural recordings or behavioral answers) to Brain-Score as a data plugin that reproduces a result of its paper, and prepare its pull request. Use when a user asks to submit, package or add a dataset.
---

# Submit a dataset

The guide is [Add a data plugin](../../../docs/guides/add_data.md); the build from the source is in
[Package a dataset from its source](../../../docs/guides/data.md#package-a-dataset-from-its-source).

## Before you start

Ask the user for these. Stop and ask again if one is missing; never guess one.

- The new data identifiers: the measurements and the stimulus set (the template registers `<id>`, `<id>-stimuli`
  and `<id>-choices`; keep the ones that the study has).
- The source and its version (a DOI, a URL, a release), the licence, and who may share the files.
- The access: public, an account, or a signed agreement. The user gets access; you never sign or accept for them.
- The citation of the paper and of the dataset (BibTeX from the source, not from memory).
- The published number or figure to reproduce, and the analysis of the paper that makes it.

Stop when the licence does not let Brain-Score share the files and the user does not want a local asset.

## Steps

1. Run `python -m brainscore.new data <identifier>`; replace the template in the order of
   `templates/new_data/README.md`.
2. Write the build script in `data_packaging/` and declare it with one `DataBuilder` under each identifier of
   the build ([How the files are built](../../../docs/guides/add_data.md#how-the-files-are-built)). When one build
   makes several identifiers, give `folder='<id>'`: the source folder `sources/<id>` and the record take it.
3. Give each `presentation` row the coordinates that the analysis needs: `stimulus_id`, participant, session,
   `repetition`, split; on `neuroid`: `neuroid_id` and region. State the units in `attrs`.
4. Pins. Hosted files (`reads='brainio'`): `sha1=` in the builder, the same sha1 in the loader. A local folder
   (`reads='<asset name>'` of a `LocalAsset`): no `sha1=`; copy the `files` of `build.json` into
   `data_packaging/expected.json` as `{"<folder>": {...}}`.
5. Package before the loader tests: `build.json` in the output holds the sha1 of every file; the command
   prints only 20.
6. In `test.py`, the template fixture points `BRAINSCORE_DATA_HOME` at an empty folder. Make it run your build
   script on a tiny made-up source into the place that the loaders read (`tmp_path / '<asset name>'`).
7. Write `README.md`: source, version, licence, access, citation, what was excluded and why, and the
   `## Rebuild` block that the builder prints.

## Requirements

- From the packaged files alone, reproduce at least one published number or figure of the paper. Give the
  published value, the reproduced value and the difference. If they do not agree, say so in the pull
  request; never change the data to make them agree.
- Keep each trial; do not average repetitions in the files. Keep the excluded rows out, and list them.

## Tests to write

- `test.py` loads each identifier and checks the shapes, the coordinates and the absence of NaN.
- A build with `build=` adds a tiny made-up source to `SOURCES` in `tests/test_data/test_data_packaging.py`.
- A test of the reproduction that needs the real files is marked `pytest.mark.slow`.

## Checks to run

```bash
python -m brainscore.data package <data identifier> --source <source folder>
python -m brainscore.lint brainscore/data/<name>
pytest brainscore/data/<name>/test.py
pytest tests/test_package/test_plugin_registrations.py tests/test_data/test_data_packaging.py
```

Run the build only on a source folder that the user gave you. Never add `--accept-licence`.

## Done when

- [ ] Source, version, licence, access and citation are in `README.md`, from the user or the source.
- [ ] Each file is pinned (step 4), and the `## Rebuild` block equals the builder.
- [ ] The reproduction gives the published value, the reproduced value and the difference.
- [ ] Each check passes, or the pull request names the one that did not run.

## Pull request

- Branch from `unified-model-interface-v2`; title and commits `feat(data): add <identifier>`.
- Fill in `.github/pull_request_template.md`. Add: the source and licence, where the files are (hosted, local
  asset), the reproduction (figure, published value, reproduced value), and each check that did not run.
- Never upload the files yourself. Say in the pull request where they are now.
