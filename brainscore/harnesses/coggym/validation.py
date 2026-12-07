"""Give each CogGym answer a state from CogGym's own parser, without changing its parse or scores."""
from typing import Any, Sequence


def _native_value(parsed, query):
    """Whether CogGym's parser gave this answer a value (CogGym fits only such answers)."""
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
    return bool(str(parsed.get('text') or '').strip())      # textbox


def validate_responses(trials: Sequence[Any], results: Sequence[dict]) -> dict:
    """Give every requested answer a state; leave native responses and scores untouched.

    Each question of a trial that is not an instruction is one requested answer, counted
    once. Validity is CogGym's own parser: an answer is ``valid`` when CogGym's parse has a
    value for it (Contract Rule 3.9). A value that CogGym clamps to the scale or takes from
    prose is thus valid. For a ``textbox`` the value is any text: CogGym's scorer takes a
    number from it and leaves text with no number out of its fit, and that answer counts as
    valid here.

    Limit: a CogGym answer is valid when CogGym's own parser gives it a value, so a value that
    CogGym clamps to the scale or takes from prose counts as valid, and the score carries no
    mark for it.

    Each other answer is an issue with ``response_state`` ``missing`` (Contract Rule 6.2) and a
    ``reason``: ``no_answer`` for no reply (CogGym's entry of a failed call, whose reason
    Brain-Score's adapter replaces with core's reason), ``not_read_by_coggym`` when its parser
    read no value. CogGym leaves such an answer out of its fit. Whether the result is valid is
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
        for query in queries:
            checked += 1
            if not replied:
                reason = 'no_answer'
            elif not _native_value(parsed_answers.get(query.tag), query):
                reason = 'not_read_by_coggym'
            else:
                continue
            issues.append({'trial_id': trial.id, 'query': query.tag, 'reason': reason,
                           'response_state': 'missing'})
    return {'checked_queries': checked, 'issues': issues}
