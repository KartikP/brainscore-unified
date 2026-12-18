# Written by Aziz Ktari. Edits are marked `# avbench:`.
"""Verified column definitions from the OSF release's MATLAB code."""

# Python indices (the released MATLAB definitions are one-based).
TRIAL = {
    "trial_number": 0,
    "begin_time": 1,
    "end_time": 2,
    "task": 3,
    "cue_object_id": 4,
    "chosen_target_id": 13,
    "chosen_target_location": 14,
    "chosen_target_x": 15,
    "chosen_target_y": 16,
    "array_onset_time": 22,
    "search_onset_time": 23,
    "reward_time": 26,
    "correct": 28,
    "error_type": 29,
}

STIMULUS = {
    "object_id": 0,
    "location_index": 1,
    "x": 2,
    "y": 3,
    "role": 4,
}

FIXATION = {
    "index": 0,
    "onset": 1,
    "offset": 2,
    "location_index": 3,
    "x": 4,
    "y": 5,
    "object_id": 6,
    "role": 7,
}

CATEGORY_TASK = 5
CORRECT_ERROR_TYPE = 36

# Display bounds in degrees of visual angle, from the released figure code.
DISPLAY_X_RANGE = (-20.0, 20.0)
DISPLAY_Y_RANGE = (-15.0, 15.0)
OBJECT_HALF_SIZE_DEG = 1.2
