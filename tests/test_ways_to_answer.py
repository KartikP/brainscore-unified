"""Every registered model builds with stand-in parts, and each kind of answer it declares has a way.

The table tool (``tests/ways_to_answer.py``) runs in its own process, because it replaces
``transformers``, the extractors and the checkpoint loaders for the whole process. The
assertions are subset facts: a new model or a new way does not break them.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

UNIFIED = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def rows():
    result = subprocess.run([sys.executable, '-m', 'tests.ways_to_answer', '--json'], cwd=UNIFIED,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout)


def test_every_registered_model_builds_with_stand_ins(rows):
    assert {identifier: row['error'] for identifier, row in rows.items() if 'error' in row} == {}


def test_every_declared_kind_of_answer_has_a_way(rows):
    for identifier, row in rows.items():
        assert all(row['answers'].values()), identifier


def test_a_qwen25_vl_model_has_writing_likelihood_and_readout(rows):
    row = rows['qwen2.5-vl-3b']
    assert {'writing', 'likelihood', 'readout'} <= set(row['ways'])
    assert {'text': 'writing', 'log_probabilities': 'likelihood'}.items() <= row['answers'].items()


def test_clip_answers_by_its_readout(rows):
    row = rows['clip-vit-b-32']
    assert 'readout' in row['ways']
    assert row['answers']['choice'] == 'readout'
    assert {'V1', 'IT', 'language_system'} <= set(row['regions'])


MADE_UP = '''
import json
import tests.ways_to_answer as table

install = table.install_stand_ins


def install_and_register():
    install()
    from brainscore import model_registry

    def made_up():
        import transformers                 # the stand-in: any class name is a stand-in network
        from brainscore import BrainScoreModel
        from brainscore.model_helpers.text_wrapper import TextWrapper
        from brainscore.model_helpers.vlm_vision_wrapper import VLMVisionWrapper
        network = transformers.MadeUpForConditionalGeneration.from_pretrained('made-up/model')
        # Regions in two input families, named by layer only: the extractors must list real names.
        seen = len(list(network.get_submodule('eye.blocks').children()))
        read = len(list(network.get_submodule('decoder.stack').children()))
        return BrainScoreModel('made-up-model', network, {'IT': f'blocks.{seen - 2}', 'language_system': f'stack.{read // 2}'},
                               extractor={'vision': VLMVisionWrapper(network.get_submodule('eye'), None, identifier='eye'),
                                          'text': TextWrapper(network.get_submodule('decoder'), None, identifier='made-up-model')})
    model_registry['made-up-model'] = made_up


table.install_stand_ins = install_and_register
print(json.dumps(table.build_rows()['made-up-model']))
'''


def test_a_model_of_any_class_gets_its_row():
    """A registration of a class no table names, which reads the blocks of the paths it states,
    builds with the stand-ins: a new model family needs no entry in shared code."""
    result = subprocess.run([sys.executable, '-c', MADE_UP], cwd=UNIFIED, capture_output=True, text=True,
                            timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    row = json.loads(result.stdout.strip().splitlines()[-1])
    assert 'error' not in row and row['regions'] == ['IT', 'language_system'] and {'text', 'vision:image'} <= set(row['inputs'])
