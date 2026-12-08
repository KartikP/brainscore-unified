# Grid game benchmark

Registered identifiers, version 1, one form of the board each:

- **GridGame-reach-5x5**: the picture board (the rendered frame, 160 by 160 pixels).
- **GridGame-reach-5x5-text**: the text board (`P` player, `G` goal, `#` wall, `.` empty cell).

The subject moves a player on a 5 by 5 grid to a goal, one step at a time, in 15 seeded
episodes. The score is the success rate, with the greedy path as the ceiling and the
random-action rate in `attrs` (`random_floor`). The two benchmarks have the same boards,
seeds, instruction, acts, step limit and metric, so two runs of one subject differ only in
the form of the board. A subject that does not take the form is N/A before any step.
`attrs['replies']` keeps the raw reply of every step of every episode.

## What it asks

- Inputs: the board on `vision:image` (picture board) or on `text` (text board); the legal
  acts in `observation`; the instruction (`instruction`) and the reward (`reward`).
- Output: `motor`, one act number per step: 0 up, 1 down, 2 left, 3 right.
- An invalid move leaves the player in its place and counts as an invalid step. The
  result is invalid when more than 10 percent of the steps are invalid or missing.

## A written answer

A model that answers in words plays through `build_api_policy`
(`brainscore/model_helpers/api_behavioral.py`). It reads the form the row holds; its two
prompts differ only in the sentence that names the form. Both prompts ask the model to end
its reply with a line `Action: <number>`. Its one reader, `read_action`, takes these forms,
with case, whitespace, quotes and markdown marks around the act, and end punctuation after it, ignored:

- `Action: <name>`: `Action: right`;
- `Action: <number>`: `Action: 3`;
- a reply that is only an act name: `right`;
- a reply that is only a number in range: `3`.

When an answer has an `Action:` (a word of its own, not `reaction:`), the text after the
last one, to the end of its line, decides alone: it must be exactly one act, else the move
is invalid; no earlier `Action:` and no other text is read. With no `Action:`, a sentence
is an invalid move, even when it names an act. A number is a whole text (`2.5`, `3rd` and
`3x3` name no act), and a number outside the range is no move. An answer in no form is an
invalid move. The reader takes no synonym and no near match.
