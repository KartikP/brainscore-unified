"""Give each CogGym answer a state from CogGym's own parser (a ``textbox``: its scorer), without changing its parse or scores."""
from typing import Any, Sequence


def _native_value(parsed, query, score):
    """Whether CogGym's parser gave this answer a value, or, for a ``textbox``, whether
    CogGym's scorer marks it scorable."""
    if query.type == 'textbox':
        # CogGym's parser keeps the text; its scorer takes the number and decides (scorer.py).
        return isinstance(score, dict) and bool(score.get('scorable'))
    if not isinstance(parsed, dict):
        return False
    if query.type == 'single-slider':
        return parsed.get('value') is not None
    if query.type == 'multi-slider':
        values = parsed.get('values')
        return isinstance(values, dict) and bool(values) and all(v is not None for v in values.values())
    if query.type == 'multi-choice':
        index = parsed.get('selected_index')
        return type(index) is int and 0 <= index < len(query.option)
    if query.type == 'multi-select':
        return len(parsed.get('binary') or []) == len(query.option)
    if query.type == 'ranking':
        return len(parsed.get('ranking') or []) >= len(query.option)
    return False


def validate_responses(trials: Sequence[Any], results: Sequence[dict]) -> dict:
    """Give every requested answer a state; leave native responses and scores untouched.

    Each question of a trial that is not an instruction is one requested answer, counted
    once. Validity is CogGym's own parser: an answer is ``valid`` when CogGym's parse has a
    value for it (Contract Rule 3.9). A value that CogGym clamps to the scale or takes from
    prose is thus valid. For a ``textbox`` CogGym's parser keeps the text and its scorer
    takes the number: the answer is valid when CogGym's scorer marks it scorable (the text has a
    number and the human data of that question is numeric; its fit uses it), so text with no
    number is ``not_read_by_coggym``.

    Limit: a CogGym answer is valid when CogGym's own parser gives it a value (for a `textbox`,
    when CogGym's scorer marks it scorable: the text has a number and the human data of that
    question is numeric), so a value that CogGym clamps to the scale or takes from prose counts as
    valid, and the score carries no mark for it.

    Each other answer is an issue with ``response_state`` ``missing`` (Contract Rule 6.2) and a
    ``reason``: ``no_answer`` for no reply (CogGym's entry of a failed call, whose reason
    Brain-Score's adapter replaces with core's reason), ``not_read_by_coggym`` when its parser
    read no value (a ``textbox``: its scorer does not mark it scorable). CogGym leaves such an answer out of its fit. Whether the result is valid is
    the benchmark's decision.

    A trial with two questions of one tag is refused (``ValueError``): one parsed value
    would stand for both answers.
    """
    by_id = {result.get('trial_id'): result for result in results}
    checked, issues = 0, []
    for trial in trials:
        queries = [query for query in trial.queries if query.type != 'text-instruction']
        tags = [query.tag for query in queries]
        if len(set(tags)) != len(tags):
            raise ValueError(f'CogGym trial {trial.id} has two questions with one tag {tags}: '
                             'one parsed value would stand for both answers')
        result = by_id.get(trial.id)
        replied = isinstance(result, dict) and 'error' not in result
        parsed_answers = result.get('parsed') if replied else None
        parsed_answers = parsed_answers if isinstance(parsed_answers, dict) else {}
        scores = result.get('scores') if replied else None
        scores = scores if isinstance(scores, dict) else {}
        for query in queries:
            checked += 1
            if not replied:
                reason = 'no_answer'
            elif not _native_value(parsed_answers.get(query.tag), query, scores.get(query.tag)):
                reason = 'not_read_by_coggym'
            else:
                continue
            issues.append({'trial_id': trial.id, 'query': query.tag, 'reason': reason,
                           'response_state': 'missing'})
    return {'checked_queries': checked, 'issues': issues}
