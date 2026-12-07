"""Pin the registered benchmarks and models of the unified package, and what each benchmark builds.

A variant of a benchmark is a registry line (`lambda` or `partial` of a class with
arguments). This file pins the listed identifiers (each must stay registered; a new
one may be added without a line here), and for each benchmark that builds
without local data: the identifier it builds, its version, its trial memory, and
the channels it sends and requests. The Yeatman2021 benchmarks load hosted data
when they are built; here a synthetic ROAR set stands behind their loaders, so
the test needs no network. A change to a registry line that moves one of
these fails here (Contract Rules 10: identifiers are stable and scores do not move).
"""
import functools
import warnings
from types import SimpleNamespace

import pytest

import brainscore
import brainscore.benchmarks  # noqa: F401  (registers the unified benchmarks)
from brainscore_core.compatibility import benchmark_required_input_channels
from brainscore.benchmarks.induced_dyslexia.test import synthetic_roar  # noqa: F401  (fixture)


REGISTERED = [
    'Algonauts2025-friends-sub01',
    'Algonauts2025-friends-sub01-video',
    'Algonauts2025-friends-sub01-video-audio',
    'Algonauts2025-friends-sub02',
    'Algonauts2025-friends-sub03',
    'Algonauts2025-friends-sub05',
    'CogGym.Aboody2025Inferring.exp1',
    'CogGym.Aboody2025Inferring.exp2',
    'CogGym.Bass2022Partial.exp1',
    'CogGym.Chandra2024Cooperative.exp1',
    'CogGym.Fu2025Hierarchical.exp1',
    'CogGym.Hu2023Fine.exp1',
    'CogGym.JaraEttinger2021Quantitative.exp1',
    'CogGym.JaraEttinger2021Quantitative.exp2',
    'CogGym.JaraEttinger2021Quantitative.exp3',
    'CogGym.Levine2020Logic.exp1',
    'CogGym.Levine2020Logic.exp2',
    'CogGym.Levine2020Logic.exp3',
    'CogGym.Levine2020Logic.exp4',
    'CogGym.Levine2020Logic.exp5',
    'CogGym.Levine2020Logic.exp6',
    'CogGym.Tsvilodub2025Nonliteral.exp1',
    'CogGym.Tsvilodub2025Nonliteral.exp3b',
    'CogGym.Yoon2020Polite.exp1',
    'CogGym.Yoon2020Polite.exp2',
    'CogGym.sosa2021Moral.exp1',
    'CogGym.sosa2021Moral.exp2',
    'CogGym.sosa2021Moral.exp3',
    'EWoK-core-1.0-choice',
    'EWoK-core-1.0-logprobs',
    'GridGame-reach-5x5',
    'GridGame-reach-5x5-text',
    'Lahner2024-fMRI-naturalistic',
    'Lahner2024-fMRI-naturalistic-frames',
    'Lahner2024-fMRI-naturalistic-frames-visualROI',
    'Lahner2024-fMRI-naturalistic-multimodal',
    'Lahner2024-fMRI-naturalistic-multimodal-auditoryROI',
    'Lahner2024-fMRI-naturalistic-multimodal-visualROI',
    'Lahner2024-fMRI-naturalistic-visualROI',
    'LeBel2023-UTS03-encoding',
    'LeBel2023-UTS03-encoding-contextwindow',
    'LeBel2023-UTS03-encoding-languagemask',
    'LeBel2023-UTS03-encoding-smoke',
    'Yeatman2021-induced_dyslexia_answer-image',
    'Yeatman2021-induced_dyslexia_answer-text',
    'Yeatman2021-lexical_decision_answer-image',
    'Yeatman2021-lexical_decision_answer-text',
    'Yeatman2021-lexical_decision_readout-image',
    'Yeatman2021-lexical_decision_readout-text',
]

# Registry identifier -> (built identifier, version, trial memory, inputs, outputs). A benchmark that
# needs local data to build is checked by its identifier alone.
BUILT = {
    'Algonauts2025-friends-sub01': (
        'Algonauts2025-friends-sub01', 2, 'none',
        ['vision:image'],
        ['neural:IT', 'neural:V1', 'neural:V4']),
    'Algonauts2025-friends-sub01-video': (
        'Algonauts2025-friends-sub01-video', 2, 'none',
        ['vision:video'],
        ['neural:IT', 'neural:V1', 'neural:V4']),
    'Algonauts2025-friends-sub01-video-audio': (
        'Algonauts2025-friends-sub01-video-audio', 2, 'none',
        ['audio', 'vision:video'],
        ['neural:A1', 'neural:IT', 'neural:V1', 'neural:V4']),
    'Algonauts2025-friends-sub02': (
        'Algonauts2025-friends-sub02', 2, 'none',
        ['vision:image'],
        ['neural:IT', 'neural:V1', 'neural:V4']),
    'Algonauts2025-friends-sub03': (
        'Algonauts2025-friends-sub03', 2, 'none',
        ['vision:image'],
        ['neural:IT', 'neural:V1', 'neural:V4']),
    'Algonauts2025-friends-sub05': (
        'Algonauts2025-friends-sub05', 2, 'none',
        ['vision:image'],
        ['neural:IT', 'neural:V1', 'neural:V4']),
    'GridGame-reach-5x5': (
        'GridGame-reach-5x5', 1, 'none',
        ['instruction', 'observation', 'reward', 'vision:image'],
        ['motor']),
    'GridGame-reach-5x5-text': (
        'GridGame-reach-5x5-text', 1, 'none',
        ['instruction', 'observation', 'reward', 'text'],
        ['motor']),
    'Lahner2024-fMRI-naturalistic': (
        'Lahner2024-fMRI-naturalistic', 2, 'none',
        ['vision:video'],
        ['neural:IT']),
    'Lahner2024-fMRI-naturalistic-frames': (
        'Lahner2024-fMRI-naturalistic-frames', 2, 'none',
        ['vision:image'],
        ['neural:IT']),
    'Lahner2024-fMRI-naturalistic-frames-visualROI': (
        'Lahner2024-fMRI-naturalistic-frames-visualROI', 2, 'none',
        ['vision:image'],
        ['neural:IT']),
    'Lahner2024-fMRI-naturalistic-multimodal': (
        'Lahner2024-fMRI-naturalistic-multimodal', 2, 'none',
        ['audio', 'vision:image', 'vision:video'],
        ['neural:A1', 'neural:IT']),
    'Lahner2024-fMRI-naturalistic-multimodal-auditoryROI': (
        'Lahner2024-fMRI-naturalistic-multimodal-auditoryROI', 2, 'none',
        ['audio', 'vision:image', 'vision:video'],
        ['neural:A1', 'neural:IT']),
    'Lahner2024-fMRI-naturalistic-multimodal-visualROI': (
        'Lahner2024-fMRI-naturalistic-multimodal-visualROI', 2, 'none',
        ['audio', 'vision:image', 'vision:video'],
        ['neural:A1', 'neural:IT']),
    'Lahner2024-fMRI-naturalistic-visualROI': (
        'Lahner2024-fMRI-naturalistic-visualROI', 2, 'none',
        ['vision:video'],
        ['neural:IT']),
    'LeBel2023-UTS03-encoding': (
        'LeBel2023-UTS03-encoding', 1, 'none',
        ['text'],
        ['neural:language_system']),
    'LeBel2023-UTS03-encoding-contextwindow': (
        'LeBel2023-UTS03-encoding-contextwindow', 1, 'none',
        ['text'],
        ['neural:language_system']),
    'LeBel2023-UTS03-encoding-languagemask': (
        'LeBel2023-UTS03-encoding-languagemask', 1, 'none',
        ['text'],
        ['neural:language_system']),
    'LeBel2023-UTS03-encoding-smoke': (
        'LeBel2023-UTS03-encoding-smoke', 1, 'none',
        ['text'],
        ['neural:language_system']),
    'Yeatman2021-induced_dyslexia_answer-image': (
        'Yeatman2021-induced_dyslexia_answer-image', 1, 'none',
        ['instruction', 'lesion', 'vision:image'],
        ['behavior:choice', 'neural:VWFA', 'perturbation']),
    'Yeatman2021-induced_dyslexia_answer-text': (
        'Yeatman2021-induced_dyslexia_answer-text', 1, 'none',
        ['instruction', 'lesion', 'text'],
        ['behavior:choice', 'neural:VWFA', 'perturbation']),
    'Yeatman2021-lexical_decision_answer-image': (
        'Yeatman2021-lexical_decision_answer-image', 1, 'none',
        ['instruction', 'vision:image'],
        ['behavior:choice']),
    'Yeatman2021-lexical_decision_answer-text': (
        'Yeatman2021-lexical_decision_answer-text', 1, 'none',
        ['instruction', 'text'],
        ['behavior:choice']),
    'Yeatman2021-lexical_decision_readout-image': (
        'Yeatman2021-lexical_decision_readout-image', 1, 'none',
        ['vision:image'],
        ['neural:IT']),
    'Yeatman2021-lexical_decision_readout-text': (
        'Yeatman2021-lexical_decision_readout-text', 1, 'none',
        ['text'],
        ['neural:language_system']),
}

def test_the_pinned_identifiers_stay_registered():
    """A listed identifier may not be removed or renamed; a new one may be added."""
    missing = sorted(set(REGISTERED) - set(brainscore.benchmark_registry))
    assert not missing, f'pinned benchmark identifiers are no longer registered: {missing}'



def _build(identifier, request):
    if identifier.startswith('Yeatman2021-'):
        request.getfixturevalue('synthetic_roar')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            return brainscore.benchmark_registry[identifier]()
    except FileNotFoundError:  # includes LocalDataMissing
        return None


@pytest.mark.parametrize('identifier', sorted(BUILT))
def test_a_registry_line_builds_the_pinned_benchmark(identifier, request):
    benchmark = _build(identifier, request)
    if benchmark is None:
        pytest.skip(f'{identifier} needs local data to build')
    built, version, trial_memory, inputs, outputs = BUILT[identifier]
    assert benchmark.identifier == built
    assert benchmark.version == version
    assert benchmark.trial_memory == trial_memory
    assert sorted(benchmark_required_input_channels(benchmark)) == inputs     # as pre-flight reads them
    assert sorted(benchmark.requested_output_channels) == outputs


# The benchmarks that keep the table and task they present; pre-flight reads their inputs from them.
# The others declare: their data loads at the run (LeBel, Lahner, Algonauts), their tables are
# built per batch (EWoK), they send an environment (GridGame) or a lesion (induced dyslexia).
TABLE_AND_TASK = ['Yeatman2021-lexical_decision_answer-image', 'Yeatman2021-lexical_decision_answer-text',
                  'Yeatman2021-lexical_decision_readout-image', 'Yeatman2021-lexical_decision_readout-text']


def test_a_kept_table_and_task_give_the_pinned_inputs_and_a_declaration_equals_them(request):
    kept = []
    for identifier in sorted(BUILT):
        benchmark = _build(identifier, request)
        if benchmark is None or 'stimulus_set' not in vars(benchmark):
            continue
        kept.append(identifier)
        derived = benchmark_required_input_channels(
            SimpleNamespace(stimulus_set=benchmark.stimulus_set, task=getattr(benchmark, 'task', None)))
        assert sorted(derived) == BUILT[identifier][3]
        assert benchmark.required_input_channels is None      # no hand-typed copy of the derived set
    assert set(TABLE_AND_TASK) <= set(kept)     # a new benchmark that keeps its table may join


MODELS = [
    'blip2-opt-2.7b', 'blip2-wav2vec2', 'chance-baseline', 'claude-haiku-behavioral',
    'claude-opus-behavioral', 'clip-random-wav2vec2', 'clip-vit-b-32', 'clip-wav2vec2',
    'deepseek-chat-behavioral', 'deepseek-r1-behavioral', 'gpt-4o-behavioral', 'gpt2-small',
    'llama-3.3-70b-behavioral', 'or-claude-sonnet-behavioral', 'qwen2.5-0.5b-instruct',
    'qwen2.5-vl-3b', 'qwen2.5-vl-3b-bf16', 'qwen2.5-vl-3b-vwfa', 'qwen2.5-vl-7b',
    'qwen2.5-vl-7b-vwfa', 'qwen2.5-vl-wav2vec2', 'qwen3.6-27b', 'random-clip-random-wav2vec2',
    'random-clip-wav2vec2', 'random-vit-b-32', 'random-vjepa1-random-wav2vec2',
    'random-vjepa1-wav2vec2', 'random-wav2vec2-base', 'videomae-base', 'vjepa1-random-wav2vec2',
    'vjepa1-vitl', 'vjepa1-wav2vec2', 'vjepa2-vitl',
]


def test_the_pinned_model_identifiers_stay_registered():
    """A model identifier is stable: removing or renaming one fails here; a new one may be added."""
    missing = sorted(set(MODELS) - set(brainscore.model_registry))
    assert not missing, f'pinned model identifiers are no longer registered: {missing}'



def test_gpt2_is_the_old_language_plugin_and_gpt2_small_the_unified_model(monkeypatch):
    """One name means one model. The unified GPT-2 is registered as ``gpt2-small``; ``gpt2``
    is not in the unified registry, so ``load_model('gpt2')`` reaches the old language
    plugin (folder ``models/gpt``) through its adapter. Nothing is loaded here."""
    import brainscore_language
    import brainscore_vision
    from brainscore_core.plugin_management.import_plugin import ImportPlugin, PluginNotFoundError
    assert 'gpt2-small' in brainscore.model_registry and 'gpt2' not in brainscore.model_registry
    assert ImportPlugin('brainscore_language', 'models', 'gpt2').plugin_dirname == 'gpt'
    with pytest.raises(PluginNotFoundError):
        ImportPlugin('brainscore_vision', 'models', 'gpt2')

    def not_vision(identifier):
        raise PluginNotFoundError(identifier)
    old = object()
    monkeypatch.setattr(brainscore_vision, 'load_model', not_vision)
    monkeypatch.setattr(brainscore_language, 'load_model', lambda identifier: old)
    assert brainscore.load_model('gpt2') is old


def test_the_built_keys_name_the_identifier_they_build():
    """For the keys in ``BUILT`` (Algonauts2025, GridGame, Lahner2024, LeBel2023,
    Yeatman2021), the recorded identifier equals the key; the parametrized test above
    builds each of them and asserts that identifier. Nothing is built here.

    The other pinned keys are not built by this file, because their constructors need
    data or a prepared library: CogGym (its identifier also adds the configured
    settings) and EWoK (its identifier adds the resolved data's hash).
    """
    assert set(BUILT) <= set(REGISTERED)
    assert all(key == built for key, (built, *_rest) in BUILT.items())


# A variant of these families is a registry line that names its identifier; the class builds none.
NAMED = sorted(key for key in REGISTERED if key.startswith(('Algonauts2025-', 'Lahner2024-', 'Yeatman2021-')))


@pytest.mark.parametrize('key', NAMED)
def test_a_registry_line_names_its_key_as_the_identifier(key):
    factory = brainscore.benchmark_registry[key]       # read, not built
    assert isinstance(factory, functools.partial) and factory.keywords['identifier'] == key


def test_the_benchmark_classes_need_an_identifier():
    from brainscore.benchmarks.algonauts2025.benchmark import Algonauts2025
    from brainscore.benchmarks.induced_dyslexia.benchmark import InducedDyslexia
    from brainscore.benchmarks.roar_yeatman2021.benchmark import Yeatman2021LexicalDecision
    for build in (lambda: Algonauts2025(participant=1), InducedDyslexia, Yeatman2021LexicalDecision):
        with pytest.raises(TypeError, match='identifier'):
            build()
