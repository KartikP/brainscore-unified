# Grid game benchmark

Registered identifier: **GridGame-reach-5x5**, version 1.

The subject moves a player on a 5 by 5 grid to a goal, one step at a time, in 15 seeded
episodes. The score is the success rate, with the greedy path as the ceiling and the
random-action rate in `attrs` (`random_floor`).

## What it asks

- Inputs: the frame and the text board in `observation`, the instruction (`instruction`)
  and the reward (`reward`).
- Output: `motor`, one act number per step: 0 up, 1 down, 2 left, 3 right.
- An invalid move leaves the player in its place and counts as an invalid step. The
  result is invalid when more than 10 percent of the steps are invalid or missing.

## A written answer

A model that answers in words plays through `api_policy`
(`brainscore/model_helpers/api_behavioral.py`). Its one reader, `read_action`, takes
these forms, with case and surrounding whitespace or punctuation ignored:

- an act name: `right`;
- `Action: <name>`: `Action: right`;
- `Action: <number>`: `Action: 3`;
- a number in range: `3`.

When an answer holds more than one act, the last `Action:` line wins; with no such line,
the last act named. A number on the `Action:` line outside the range is no move. An
answer in no form is an invalid move. The reader takes no synonym and no near match.
