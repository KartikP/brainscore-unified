"""Active vision: a model searches a scene, or answers a question about it, by choosing where to look.

Closed-loop benchmarks against human eye tracking on five datasets; see README.md and ``benchmark.py``.
"""
from brainscore import benchmark_registry


def _free(*arguments):
    from .benchmark import FreeRunBenchmark
    return FreeRunBenchmark(*arguments)


def _next_fixation(*arguments):
    from .benchmark import HSPBenchmark
    return HSPBenchmark(*arguments)


benchmark_registry['AV.Chen2021.COCOSearch18-multimatch'] = lambda: _free('COCO-Search18', 'multimatch')
benchmark_registry['AV.Chen2021.COCOSearch18-sequence_score'] = lambda: _free('COCO-Search18', 'sequence_score')
benchmark_registry['AV.Chen2021.COCOSearch18-correct_mismatch'] = lambda: _free('COCO-Search18', 'correct_mismatch')
benchmark_registry['AV.Chen2021.COCOSearch18-completed_mismatch'] = lambda: _free('COCO-Search18', 'completed_mismatch')
benchmark_registry['AV.Chen2021.COCOSearch18-saccade_jsd'] = lambda: _free('COCO-Search18', 'saccade_jsd')
benchmark_registry['AV.Chen2021.COCOSearch18-hsp_nss'] = lambda: _next_fixation('COCO-Search18', 'hsp_nss')
benchmark_registry['AV.Chen2021.COCOSearch18-hsp_auc'] = lambda: _next_fixation('COCO-Search18', 'hsp_auc')
benchmark_registry['AV.Chen2021.COCOSearch18-hsp_ll'] = lambda: _next_fixation('COCO-Search18', 'hsp_ll')
benchmark_registry['AV.Chen2021.COCOSearch18-hsp_ig'] = lambda: _next_fixation('COCO-Search18', 'hsp_ig')
benchmark_registry['AV.Zhang2018.NaturalDesign-multimatch'] = lambda: _free('NaturalDesign', 'multimatch')
benchmark_registry['AV.Zhang2018.NaturalDesign-sequence_score'] = lambda: _free('NaturalDesign', 'sequence_score')
benchmark_registry['AV.Zhang2018.NaturalDesign-correct_mismatch'] = lambda: _free('NaturalDesign', 'correct_mismatch')
benchmark_registry['AV.Zhang2018.NaturalDesign-completed_mismatch'] = lambda: _free('NaturalDesign', 'completed_mismatch')
benchmark_registry['AV.Zhang2018.NaturalDesign-saccade_jsd'] = lambda: _free('NaturalDesign', 'saccade_jsd')
benchmark_registry['AV.Zhang2018.NaturalDesign-hsp_nss'] = lambda: _next_fixation('NaturalDesign', 'hsp_nss')
benchmark_registry['AV.Zhang2018.NaturalDesign-hsp_auc'] = lambda: _next_fixation('NaturalDesign', 'hsp_auc')
benchmark_registry['AV.Zhang2018.NaturalDesign-hsp_ll'] = lambda: _next_fixation('NaturalDesign', 'hsp_ll')
benchmark_registry['AV.Zhang2018.NaturalDesign-hsp_ig'] = lambda: _next_fixation('NaturalDesign', 'hsp_ig')
benchmark_registry['AV.Zhang2018.Waldo-multimatch'] = lambda: _free('Waldo', 'multimatch')
benchmark_registry['AV.Zhang2018.Waldo-sequence_score'] = lambda: _free('Waldo', 'sequence_score')
benchmark_registry['AV.Zhang2018.Waldo-correct_mismatch'] = lambda: _free('Waldo', 'correct_mismatch')
benchmark_registry['AV.Zhang2018.Waldo-completed_mismatch'] = lambda: _free('Waldo', 'completed_mismatch')
benchmark_registry['AV.Zhang2018.Waldo-saccade_jsd'] = lambda: _free('Waldo', 'saccade_jsd')
benchmark_registry['AV.Chen2020.AiRD-multimatch'] = lambda: _free('AiR-D', 'multimatch')
benchmark_registry['AV.Chen2020.AiRD-sequence_score'] = lambda: _free('AiR-D', 'sequence_score')
benchmark_registry['AV.Chen2020.AiRD-correct_mismatch'] = lambda: _free('AiR-D', 'correct_mismatch')
benchmark_registry['AV.Chen2020.AiRD-completed_mismatch'] = lambda: _free('AiR-D', 'completed_mismatch')
benchmark_registry['AV.Chen2020.AiRD-saccade_jsd'] = lambda: _free('AiR-D', 'saccade_jsd')
benchmark_registry['AV.Chen2020.AiRD-hsp_nss'] = lambda: _next_fixation('AiR-D', 'hsp_nss')
benchmark_registry['AV.Chen2020.AiRD-hsp_auc'] = lambda: _next_fixation('AiR-D', 'hsp_auc')
benchmark_registry['AV.Chen2020.AiRD-hsp_ll'] = lambda: _next_fixation('AiR-D', 'hsp_ll')
benchmark_registry['AV.Chen2020.AiRD-hsp_ig'] = lambda: _next_fixation('AiR-D', 'hsp_ig')
benchmark_registry['AV.Sood2021.VQAMHUG-multimatch'] = lambda: _free('VQA-MHUG', 'multimatch')
benchmark_registry['AV.Sood2021.VQAMHUG-sequence_score'] = lambda: _free('VQA-MHUG', 'sequence_score')
benchmark_registry['AV.Sood2021.VQAMHUG-correct_mismatch'] = lambda: _free('VQA-MHUG', 'correct_mismatch')
benchmark_registry['AV.Sood2021.VQAMHUG-completed_mismatch'] = lambda: _free('VQA-MHUG', 'completed_mismatch')
benchmark_registry['AV.Sood2021.VQAMHUG-saccade_jsd'] = lambda: _free('VQA-MHUG', 'saccade_jsd')
benchmark_registry['AV.Chen2021.COCOSearch18.fixate-correct_mismatch'] = lambda: _free('COCO-Search18', 'correct_mismatch', 'fixate')
benchmark_registry['AV.Chen2021.COCOSearch18.fixate-saccade_jsd'] = lambda: _free('COCO-Search18', 'saccade_jsd', 'fixate')
