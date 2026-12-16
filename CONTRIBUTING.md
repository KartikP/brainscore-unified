# Contributing

How to add a plugin, and the commands that check it, are in [EXTENDING.md](EXTENDING.md). This page holds what a pull
request must also keep. The rules that the linter and the code name by number are in
[Rules that the code cites](docs/reference/rules.md).

## A pull request

- Make your branch from `unified-model-interface-v2`, and open the pull request against it:
  `gh pr create --base unified-model-interface-v2`. The default branch of this repository holds older code.
- Before you open it, run the two commands of [Before a pull request](EXTENDING.md#before-a-pull-request) on each
  plugin folder that you changed: `python -m brainscore.lint <folder>`, then the tests of that folder with `pytest`.
- Write each commit as `type(scope): subject` (types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `ci`): the
  subject in the imperative, 72 characters or fewer, with no period at the end. One commit holds one change.

## Scores

- Existing scores do not move. A change that moves the score of an existing pair of model and benchmark is a bug,
  unless it is a deliberate change of the science: that is a new version of the benchmark, not a change of the old one.
- A new benchmark first reproduces one figure of its paper from the packaged data. Say in the pull request which
  figure, and how close the result is.

## When a plugin folder has a README

- A data plugin always has one: where the data comes from, its licence, and how to build it. Its `## Rebuild` block
  is the text of its builder, and a test compares the two.
- A benchmark has one when it needs files that it does not download, or an access right.
- Other plugin folders (models, metrics, tools) need none: the docstring of the factory and the `test.py` say enough.
  When a folder has a README, link it from the page that lists its identifier.
