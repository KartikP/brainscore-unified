# Instructions for coding agents

This file is for Claude, Codex, Gemini and other coding agents. `CLAUDE.md` and `GEMINI.md` import it.

This repository is `brainscore` (the Unified Model Interface): models, benchmarks, data, metrics and tools are
plugins under `brainscore/`, each one folder with one or more registry lines in its `__init__.py`. The manual is
[docs/README.md](docs/README.md).

## Rules for each change

- Branch from `unified-model-interface-v2` and open the pull request against it.
- Follow [CONTRIBUTING.md](CONTRIBUTING.md): the lint, the tests, the commit form, the changelog line.
- Existing scores do not move. A change of the science is a new benchmark version.
- Never upload data, accept a licence or sign a form for the user. Never invent a value, a citation or a result.
- Put no credential, token or home path (`/Users/...`, `/home/...`) in a file.
- Run the checks of a skill from the root of the checkout, one command at a time, with `RESULTCACHING_DISABLE=1`
  and the `test` extra installed ([Before a pull request](CONTRIBUTING.md#before-a-pull-request)).
- Say which check you ran and its result. Name each check that you could not run; never call it passed.

## Choose a skill

Read the one skill for your goal, then do its steps. Each skill is in `.agents/skills/<name>/SKILL.md`.

| Goal | Skill |
| --- | --- |
| Add a model | [submit-model](.agents/skills/submit-model/SKILL.md) |
| Add a benchmark | [submit-benchmark](.agents/skills/submit-benchmark/SKILL.md) |
| Add a dataset (stimuli, recordings, answers) | [submit-data](.agents/skills/submit-data/SKILL.md) |
| Add a metric or a tool | [submit-metric-or-tool](.agents/skills/submit-metric-or-tool/SKILL.md) |
