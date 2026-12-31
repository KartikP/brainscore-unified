"""What the ceiling of a Brain-Score 2.0 benchmark is, stated on the scores that ``brainscore.score`` returns.

A 2.0 benchmark gives a ceiling and does not say how it was estimated. The table below says it, from the code of the
estimator that the benchmark calls, in the same words as the ceiling of a unified benchmark (``_ceilings.py``). Only
attributes are added: no value changes and no interval is made. A benchmark that is not in the table has no statement,
because its estimator is not one of these three.
"""
import re

# identifier pattern -> the statement of its ceiling. Each row was read in the code of the benchmark.
_STATEMENTS = (
    # brainscore_vision InternalConsistency: two halves of the repetitions, with the Spearman-Brown correction.
    (r'(MajajHong2015(public)?\.(V4|IT)-(temporal-)?pls'
     r'|(Sanghavi2020|SanghaviJozwik2020|SanghaviMurty2020)\.(V4|IT)-pls'
     r'|FreemanZiemba2013(public)?\.V[12](\.public)?-pls'
     r'|(tolias\.)?Cadena2017-(pls|mask)'
     r'|Rajalingham2020\.IT-pls'
     r'|Igustibagus2024-ridge'
     r'|Papale2025\.(V1|V4|IT)-ridge(cv)?'
     r'|Gifford2022\.IT-ridge(cv)?'
     r'|Hebart2023_fmri\.(V1|V2|V4|IT)-ridge(cv)?'
     r'|Allen2022_fmri(_surface)?(_4subj)?\.(V1|V2|V4|IT)-ridge(cv)?)',
     {'status': 'unbiased', 'estimator': 'split_half', 'trials': 'repetition'}),
    # brainscore_vision RSACeiling: the upper estimate of Nili et al. 2014, which is no reliability.
    (r'(Allen2022_fmri(_surface)?(_4subj)?|Li2026)\.(V1|V2|V4|IT)-rdm',
     {'status': 'reference', 'reference': 'the mean Spearman correlation of the dissimilarity matrix of each '
                                          'participant with the mean matrix of all participants, that participant '
                                          'included'}),
    # brainscore_language ExtrapolationCeiling: each participant predicted from the others, extrapolated to more people.
    (r'(Blank2014|Fedorenko2016|Pereira2018\.(243|384)sentences)-(ridge|linear)(-shuffle)?',
     {'status': 'lower_bound', 'estimator': 'leave_one_out_prediction', 'trials': 'participant'}),
)


def legacy_statement(benchmark_identifier: str) -> dict:
    """The statement of the ceiling of a 2.0 benchmark, empty when the table has none."""
    for pattern, statement in _STATEMENTS:
        if re.fullmatch(pattern, str(benchmark_identifier)):
            return dict(statement)
    return {}


def state_legacy_ceiling(score, benchmark_identifier: str) -> None:
    """Write the statement on the ceiling of ``score``. The benchmark keeps its own ceiling object as it was."""
    ceiling, statement = score.attrs.get('ceiling'), legacy_statement(benchmark_identifier)
    if not statement or not hasattr(ceiling, 'attrs'):
        return
    stated = ceiling.copy(deep=False)
    stated.attrs = {**ceiling.attrs, **statement}
    score.attrs['ceiling'] = stated
