import pytest

from brainscore_core.compatibility import CompatibilityError, ExecutionNotFeasibleError

from brainscore import BrainScoreModel
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet


def test_brainscore_model_gets_channel_identity_from_extractors():
    model = BrainScoreModel(
        identifier="brain-score-model",
        model=None,
        region_layer_map={"IT": "layer4"},
        extractor={"vision": lambda *args, **kwargs: None},
        behavioral_readout_layer="layer4",
    )

    assert model.in_channels == {"vision:image", "control"}   # a vision key takes stills
    # The readout derives behavior:choice; with no statement it is not declared (rule 4.11).
    assert model.out_channels == {"neural:IT", "behavior",
                                  "behavior:probabilities", "behavior:rating", "behavior:rt"}
    assert model.required_channels == set()


def test_region_map_without_extractor_declares_no_neural_output():
    """Rule 2.4: a declared channel must work; a map alone cannot record. A map that no part reads is refused."""
    from brainscore import BrainScoreModel
    with pytest.raises(ValueError, match=r"region_layer_map names \['IT'\], but the model has no extractor"):
        BrainScoreModel('unwired', region_layer_map={'IT': 'layer'})
    # An intervention reads the map: its layers are the targets.
    model = BrainScoreModel('unwired', region_layer_map={'IT': 'layer'}, intervention={'lesion': lambda change: None})
    assert 'neural:IT' not in model.out_channels
    with pytest.raises(ExecutionNotFeasibleError, match=r"does not produce \['neural:IT'\]"):
        model._check_session_support({'neural:IT'})
    wired = BrainScoreModel('wired', region_layer_map={'IT': 'layer'},
                            extractor={'vision': lambda stimuli, layers=None, **k: None})
    assert 'neural:IT' in wired.out_channels


def test_a_text_only_benchmark_asking_for_a_vision_region_is_na_at_preflight():
    """output_inputs: a vision region cannot be answered from text alone."""
    from brainscore import LayerSelector
    from brainscore_core.compatibility import CompatibilityError, check_compatibility

    model = BrainScoreModel(
        identifier="two-towers", model=None,
        region_layer_map={"IT": LayerSelector(name="vision.layer", modality="vision"),
                          "language": LayerSelector(name="text.layer", modality="text")},
        extractor={"vision": lambda *args, **kwargs: None,
                   "text": lambda *args, **kwargs: None})

    class Benchmark:
        identifier = "text-only"
        required_input_channels = {"text"}

    vision_region, text_region = Benchmark(), Benchmark()
    vision_region.requested_output_channels = {"neural:IT"}
    text_region.requested_output_channels = {"neural:language"}
    with pytest.raises(CompatibilityError, match="answers 'neural:IT' only from the inputs"):
        check_compatibility(model, vision_region)
    assert check_compatibility(model, text_region).kind == "full"


def test_generation_declares_instruction_input_for_replay():
    model = BrainScoreModel(identifier='answers', answer=lambda *args: 'yes')
    assert 'instruction' in model.in_channels


def test_generation_inputs_need_no_placeholder_extractors():
    from brainscore_core.contract import TaskContext
    model = BrainScoreModel(
        identifier='output-only', in_channels={'text'},
        answer=lambda stimulus_row, instruction, label_set: label_set[0],
    )
    assert model.in_channels == {'text', 'instruction', 'control'}
    assert model.region_layer_map == {}
    from brainscore_core.streaming_helpers import behavioral_response
    stimuli = StimulusSet({'stimulus_id': ['s0'], 'sentence': ['hello']})
    stimuli.identifier = 'output-only'
    from brainscore_core.responses import Choice
    result = behavioral_response(model, stimuli, TaskContext(instruction='Choose yes.',
                                                             response=Choice(['yes', 'no'])))
    assert result.values.tolist() == [[1.0, 0.0]]
