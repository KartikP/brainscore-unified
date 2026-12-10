"""Unit tests for closed-weight API behavioral models — no network, no API key.

Uses a mock callable provider, so these exercise the full closure logic (modality
dispatch, response caching, label parsing) and the registration wiring without
ever hitting a live API.
"""
import json

import pandas as pd
import pytest

from tests.command_stand_ins import pinned_git  # noqa: F401  (a fixture: git reads the checkout as clean)

from brainscore_core.compatibility import ExecutionNotFeasibleError
from brainscore.model_helpers.api_behavioral import build_api_answer, answer_text, _CACHE_FORM
from brainscore.model_helpers.replies import _find_column, row_parts


class TestPureHelpers:
    def test_the_provider_text_is_returned_exactly(self):
        """The answer part does not parse: BrainScoreModel reads the text with Choice.parse."""
        for text in ('REAL', '  Pseudo, not REAL  ', 'The answer is real.'):
            gen = build_api_answer(lambda model, system, messages, settings: text, 'mock')
            assert gen(pd.Series({'sentence': 'florp', 'stimulus_id': 's1'}), 'Real?',
                       ['real', 'pseudo']) == text

    def test_prompt_is_the_instruction_then_core_choice_directive(self):
        assert answer_text('Is this a real word?', ['real', 'pseudo']) == (
            'Is this a real word?\n\nAnswer with exactly one of: real, pseudo.')
        assert answer_text(None, ['real', 'pseudo']) == 'Answer with exactly one of: real, pseudo.'

    def test_find_column_reads_the_catalog_columns_in_order(self):
        row = pd.Series({'image_file_name': '/x.png', 'sentence': 'hi'})
        assert _find_column(row, 'image') == 'image_file_name'
        assert _find_column(pd.Series({'image_path': '/x.png'}), 'image') == 'image_path'
        text_only = pd.Series({'sentence': 'hi'})
        assert _find_column(text_only, 'image') is None
        assert _find_column(text_only, 'text') == 'sentence'
        # a name outside the catalog is not read (stated change: the old lists had it)
        assert _find_column(pd.Series({'filepath': '/x.png', 'word': 'hi'}), 'image') is None

    def test_find_column_skips_nan(self):
        row = pd.Series({'image_file_name': float('nan'), 'sentence': 'hi'})
        assert _find_column(row, 'image') is None  # NaN is not a usable path

    def test_row_parts_names_the_accepted_columns_when_the_row_has_neither(self):
        assert row_parts(pd.Series({'image_path': '/x.png', 'text': 'hi'}), 'part') == ('image_path', 'text')
        with pytest.raises(ValueError, match=r"part: the stimulus row has no image column and no text "
                                             r"column; accepted columns, in order: image \['image_file_name', "
                                             r"'image_path', 'filename', 'image', 'vision'\], text \['sentence', 'text'\]"):
            row_parts(pd.Series({'notes': 'x'}), 'part')


def _turn(messages):
    """The text and the image (or None) of the one user turn an answer or policy part sends."""
    (turn,) = messages
    text = next(part['text'] for part in turn['content'] if part['type'] == 'text')
    images = [(part['media_type'], part['data']) for part in turn['content'] if part['type'] == 'image']
    return text, images[0] if images else None


class TestGenerationClosure:
    def _mock(self, responses=None, counter=None):
        """A provider client that records calls and returns canned responses."""
        responses = responses or {}
        def call(model, system, messages, settings):
            user_text, image = _turn(messages)
            if counter is not None:
                counter.append((model, user_text, image))
            # default: echo a label found in the prompt, else 'real'
            return responses.get('return', 'real')
        return call

    def test_text_row_returns_the_provider_text(self):
        gen = build_api_answer(self._mock({'return': 'pseudo'}), 'mock')
        row = pd.Series({'sentence': 'florp', 'stimulus_id': 's1'})
        out = gen(row, 'Is this a real word?', ['real', 'pseudo'])
        assert out == 'pseudo'

    def test_text_dispatch_includes_stimulus_text(self):
        calls = []
        gen = build_api_answer(self._mock(counter=calls), 'mock')
        row = pd.Series({'sentence': 'florp', 'stimulus_id': 's1'})
        gen(row, 'Is this real?', ['real', 'pseudo'])
        _model, user_text, image = calls[0]
        assert 'florp' in user_text       # the stimulus text is in the prompt
        assert image is None              # text row -> no image payload

    def test_unparseable_returns_raw_for_caller_fallback(self):
        gen = build_api_answer(self._mock({'return': 'I cannot say'}), 'mock')
        row = pd.Series({'sentence': 'x', 'stimulus_id': 's1'})
        out = gen(row, 'Is this real?', ['real', 'pseudo'])
        # raw string passed through; BrainScoreModel records it as an invalid answer
        assert out == 'I cannot say'

    def test_missing_modality_column_raises(self):
        gen = build_api_answer(self._mock(), 'mock')
        row = pd.Series({'unrelated': 7, 'stimulus_id': 's1'})
        with pytest.raises(ValueError, match='no image column and no text column'):
            gen(row, 'Is this real?', ['real', 'pseudo'])

    def test_cache_avoids_resecond_call(self, tmp_path):
        calls = []
        gen = build_api_answer(
            self._mock(counter=calls), 'mock', cache_dir=str(tmp_path))
        row = pd.Series({'sentence': 'florp', 'stimulus_id': 's1'})
        a = gen(row, 'Is this real?', ['real', 'pseudo'])
        b = gen(row, 'Is this real?', ['real', 'pseudo'])
        assert a == b == 'real'
        assert len(calls) == 1            # second call served from disk cache

    def test_the_cache_key_holds_the_prompt_so_an_entry_of_the_old_prompt_is_not_used(self, tmp_path):
        """Stated change: the prompt text changed, so a cached reply of the old prompt misses once."""
        import hashlib, json
        calls = []
        provider = self._mock(counter=calls)
        payload = hashlib.sha256(b'florp').hexdigest()[:16]

        def key(prompt, *form):      # the old key had no form part
            raw = json.dumps([provider.__name__, 'mock', prompt, ['real', 'pseudo'], 's1', payload, None, 16,
                              *form])
            return hashlib.sha256(raw.encode('utf-8')).hexdigest()

        old = ('Is this real?\n\nAnswer with exactly one of: real, pseudo. '
               'Reply with only that word, nothing else.')
        (tmp_path / f'{key(old)}.json').write_text(json.dumps({'response': 'pseudo'}))
        gen = build_api_answer(provider, 'mock', cache_dir=str(tmp_path))
        assert gen(pd.Series({'sentence': 'florp', 'stimulus_id': 's1'}), 'Is this real?',
                   ['real', 'pseudo']) == 'real'
        assert len(calls) == 1
        new = 'Is this real?\n\nAnswer with exactly one of: real, pseudo.'
        assert (tmp_path / f'{key(new, _CACHE_FORM)}.json').exists()

    def test_cache_distinguishes_stimuli(self, tmp_path):
        calls = []
        gen = build_api_answer(
            self._mock(counter=calls), 'mock', cache_dir=str(tmp_path))
        gen(pd.Series({'sentence': 'a', 'stimulus_id': 's1'}),
            'Is this real?', ['real', 'pseudo'])
        gen(pd.Series({'sentence': 'b', 'stimulus_id': 's2'}),
            'Is this real?', ['real', 'pseudo'])
        assert len(calls) == 2            # different stimuli -> separate calls

    def test_image_row_encodes_and_sends_image(self, tmp_path):
        # 1x1 PNG
        png = (b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00'
               b'\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc'
               b'\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82')
        img = tmp_path / 'stim.png'
        img.write_bytes(png)
        calls = []
        gen = build_api_answer(self._mock(counter=calls), 'mock')
        row = pd.Series({'image_file_name': str(img), 'stimulus_id': 's1'})
        gen(row, 'Which object?', ['left', 'right'])
        _model, _text, image = calls[0]
        assert image is not None
        media, b64 = image
        assert media == 'image/png' and len(b64) > 0


class TestGameActionFn:
    """build_api_policy drives the embodied game via process(row)."""

    def _env_step(self, n_actions=3, ascii_board=None):
        """A grid row with the board in one form: the text board when given, else a frame."""
        import numpy as np
        obs = {'instruction': 'reach the goal', 'legal_actions': {i: f'move {i}' for i in range(n_actions)}}
        board = ({'text': ascii_board} if ascii_board is not None
                 else {'vision:image': np.zeros((8, 8, 3), dtype='uint8')})
        return {'observation': obs, 'instruction': 'reach the goal', **board}

    def _mock(self, response='Action: 2', counter=None):
        def call(model, system, messages, settings):
            user_text, image = _turn(messages)
            if counter is not None:
                counter.append((user_text, image))
            return response
        return call

    def test_parses_action_index(self):
        from brainscore.model_helpers.api_behavioral import build_api_policy
        act = build_api_policy(self._mock('Let me think... Action: 2'), 'mock')
        resp = act(self._env_step(n_actions=3))['motor']
        assert resp.channel == 'motor' and resp.meta['valid']
        assert int(resp.payload) == 2

    @pytest.mark.parametrize('reply, move', [
        # the forms: an act name, Action: <name>, Action: <number>, a number in range
        ('right', 3), ('Action: right', 3), ('Action: 3', 3), ('3', 3),
        ('  RIGHT!  ', 3), ('action:left.', 2),         # case, whitespace and punctuation ignored
        ('"right"', 3), ('**3**', 3), ('`left`', 2),    # quotes and markdown marks ignored
        ('Up, then left. Action: down', 1),             # an Action: line decides
        ('Action: 0 ... Action: right', 3),             # the last Action:
        ('Action: 1\nActually, better:\nAction: **3**', 3),
        ('Action: "left"\nNote: right is blocked.', 2),  # only the text after Action:, to the end of its line
        # the non-forms: an invalid move
        ('', None), ('go north', None), ('brightly', None), ('rightward', None),
        ('up, then right', None),                       # no Action: line: a sentence is no move
        ('Action: 7', None),                            # a stated number outside the range
        ('Action: -1', None),                           # a sign is part of the number: not move 1
        ('Action: 7, I mean right', None),
        # the examples of the review: no act is named
        ('The grid is 3x3 and I refuse to move.', None),
        ('I see step2 failed, cannot choose.', None),
        ('My confidence is 0.5, no move.', None),
        ('Distance is 1.5 cells, refusing.', None),
        ('The agent is at (0, 2) and refuses.', None),
        ('Action: 2.5', None), ('Action: 3rd', None),
        ('I give up.', None),
        ('There are no options left.', None),
        ('Please calm down, I cannot tell.', None),
        ('That is not right, I refuse to act.', None),
        ('I cannot decide whether to go left or right.', None),
        ('My reaction: 1 is wrong, no move.', None),   # Action: is a word of its own
        ('The interaction-0 failed.', None),
        ('Action: 0\nWait, actually\nAction: invalid', None),   # the last Action: decides alone
        ('I think we should go left.\nAction: none', None),
        ('I could go up.\nAction: **99**', None),
        # end punctuation is removed after the act only: a leading-dot decimal is no move
        ('Action: .2', None), ('.2', None), ('Action: .0', None), ('Action: ?2', None), ('Action: !2', None),
        ('**right**.', 3), ('Action: "left"!', 2),
    ])
    def test_a_reply_is_read_in_the_stated_forms(self, reply, move):
        from brainscore.harnesses.grid_game import ACTIONS
        from brainscore.model_helpers.api_behavioral import read_action
        assert read_action(reply, len(ACTIONS), ACTIONS) == move

    def test_an_act_name_with_non_word_characters_is_read(self):
        from brainscore.model_helpers.api_behavioral import read_action
        assert read_action('Action: A+', 2, {0: 'A+', 1: 'B'}) == 0
        assert read_action('a+', 2, {0: 'A+', 1: 'B'}) == 0

    def test_a_multi_word_act_name_is_one_act(self):
        from brainscore.model_helpers.api_behavioral import build_api_policy
        resp = build_api_policy(self._mock('Move 2.'), 'mock')(self._env_step(n_actions=3))['motor']
        assert resp.payload == 2 and resp.meta['valid']

    def test_frame_sent_as_image(self):
        from brainscore.model_helpers.api_behavioral import build_api_policy
        calls = []
        act = build_api_policy(self._mock('Action: 1', counter=calls), 'mock')
        act(self._env_step())
        user_text, image = calls[0]
        assert image is not None and image[0] == 'image/png'   # frame -> PNG
        assert 'reach the goal' in user_text                   # mission in prompt

    def test_an_unreadable_reply_gives_no_move_and_is_invalid(self):
        """ADR-0081 decision 6, Contract Rules 6.2: the raw reply is reported, the move is
        invalid, and no random move takes its place. The meta keys are the catalog's."""
        from brainscore_core.io_catalog import RESPONSE_META_KEYS
        from brainscore.model_helpers.api_behavioral import build_api_policy
        resp = build_api_policy(self._mock('no idea'), 'mock')(self._env_step(n_actions=3))['motor']
        assert resp.payload is None
        assert resp.meta['valid'] is False and resp.meta['parse_error']
        assert resp.meta['answer'] == 'no idea'
        assert resp.meta['provenance']['model'] == 'mock'
        assert set(resp.meta) <= set(RESPONSE_META_KEYS)

    def test_action_cache(self, tmp_path):
        from brainscore.model_helpers.api_behavioral import build_api_policy
        calls = []
        act = build_api_policy(self._mock('Action: 0', counter=calls), 'mock',
                                  cache_dir=str(tmp_path))
        s = self._env_step()
        a = act(s)['motor']
        act.reset()                                            # a new episode begins
        b = act(s)['motor']
        assert int(a.payload) == int(b.payload) == 0
        assert len(calls) == 1                                 # identical frame, same step -> cached

    def test_action_cache_keyed_by_step(self, tmp_path):
        from brainscore.model_helpers.api_behavioral import build_api_policy
        calls = []
        act = build_api_policy(self._mock('Action: 0', counter=calls), 'mock',
                                  cache_dir=str(tmp_path))
        s = self._env_step()
        act(s), act(s)
        assert len(calls) == 2                                 # same view, two steps
        act.reset()
        act(s), act(s)
        assert len(calls) == 2                                 # re-run replays from cache

    def test_an_anthropic_policy_reply_is_never_stored(self, monkeypatch, tmp_path):
        """The Anthropic client samples with no seed: each tick asks the provider again."""
        import sys
        import types
        from brainscore.model_helpers.api_behavioral import build_api_policy
        requests = []

        class Messages:
            def create(self, **kwargs):
                requests.append(kwargs)
                return types.SimpleNamespace(content=[types.SimpleNamespace(type='text', text='Action: 0')])
        monkeypatch.setitem(sys.modules, 'anthropic', types.SimpleNamespace(
            Anthropic=lambda: types.SimpleNamespace(messages=Messages())))
        act = build_api_policy('anthropic', 'claude-x', cache_dir=str(tmp_path))
        for _ in range(2):
            act.reset()
            act(self._env_step())
        assert len(requests) == 2

    def test_a_row_with_no_board_raises(self):
        from brainscore.model_helpers.api_behavioral import build_api_policy
        act = build_api_policy(self._mock(), 'mock')
        with pytest.raises(ValueError, match='one form'):
            act({'observation': {'instruction': 'x'}})

    def test_a_text_board_is_sent_as_text_and_a_frame_as_a_picture(self):
        """The policy reads the form the row holds; the two prompts differ only in the sentence that
        names the form, and the text board stands where the picture is."""
        from brainscore.model_helpers.api_behavioral import build_api_policy
        calls = []
        act = build_api_policy(self._mock('Action: 1', counter=calls), 'mock')
        resp = act(self._env_step(n_actions=3, ascii_board='P . .\n. . G'))['motor']
        act(self._env_step(n_actions=3))
        (text_prompt, no_image), (picture_prompt, image) = calls
        assert no_image is None and image is not None
        assert 'P . .' in text_prompt and 'P . .' not in picture_prompt
        assert int(resp.payload) == 1
        text_lines = text_prompt.replace('P . .\n. . G\n\n', '').splitlines()
        picture_lines = picture_prompt.splitlines()
        assert len(text_lines) == len(picture_lines)
        assert sum(a != b for a, b in zip(text_lines, picture_lines)) == 1

    def test_trace_captures_reasoning(self):
        from brainscore.model_helpers.api_behavioral import build_api_policy
        act = build_api_policy(
            self._mock('The goal is below me. Action: 1'), 'mock')
        assert act.trace == []                          # empty before any tick
        act(self._env_step(n_actions=3))
        assert len(act.trace) == 1
        rec = act.trace[0]
        assert rec['action'] == 1 and rec['valid'] is True
        assert 'The goal is below me' in rec['response']  # reasoning preserved
        assert rec['step'] == 0

    def test_an_unreadable_reply_in_a_grid_episode_is_no_random_move(self):
        """Through participate: the policy's move after an unreadable reply reaches the
        environment as no move, marked invalid with the raw reply. The grid game's policy
        (rule 4.12): the agent stays for that step and the episode goes on."""
        from brainscore import BrainScoreModel
        from brainscore.harnesses.grid_game import GridGameEnv, GridGameEnvironment
        from brainscore.model_helpers.api_behavioral import build_api_policy
        from brainscore_core.streaming_helpers import environment_session
        model = BrainScoreModel(identifier='unreadable-api', policy=build_api_policy(
            self._mock('no idea'), 'mock'),
            policy_in_channels=('observation', 'instruction', 'text'))
        session = environment_session(GridGameEnvironment(GridGameEnv(size=3, seed=0), channels=('text',)),
                                      require_specs=True)
        model.participate(session)
        assert session.complete                   # the episode went on to its end
        proposal = session.source.action_events[0]
        assert proposal.payload is None
        assert proposal.meta['valid'] is False and proposal.meta['answer'] == 'no idea'
        assert proposal.meta['parse_error'] and proposal.meta['provenance']['provider']

    def test_trace_flags_an_unreadable_reply(self):
        from brainscore.model_helpers.api_behavioral import build_api_policy
        act = build_api_policy(self._mock('no idea'), 'mock')
        act(self._env_step(n_actions=3))
        assert act.trace[0]['valid'] is False and act.trace[0]['action'] is None

    def test_history_window_zero_omits_history(self):
        from brainscore.model_helpers.api_behavioral import build_api_policy
        calls = []
        act = build_api_policy(self._mock('Action: 2', counter=calls), 'mock')
        act(self._env_step(n_actions=3)); act(self._env_step(n_actions=3))
        assert 'recent moves' not in calls[1][0].lower()   # memoryless by default

    def test_history_window_includes_recent_moves(self):
        from brainscore.model_helpers.api_behavioral import build_api_policy
        calls = []
        act = build_api_policy(self._mock('Action: 2', counter=calls), 'mock',
                                  history_window=8)
        act(self._env_step(n_actions=3))                   # tick 0: no history yet
        assert 'recent moves' not in calls[0][0].lower()
        act(self._env_step(n_actions=3))                   # tick 1: history present
        assert 'recent moves' in calls[1][0].lower()
        assert 'move 2' in calls[1][0]                     # the prior action's label

    def test_history_flags_noop_when_view_unchanged(self):
        from brainscore.model_helpers.api_behavioral import build_api_policy
        calls = []
        act = build_api_policy(self._mock('Action: 2', counter=calls), 'mock', history_window=8)
        board = 'P . .\n. . G'
        act(self._env_step(n_actions=3, ascii_board=board))
        act(self._env_step(n_actions=3, ascii_board=board))   # identical board
        assert 'did NOT change' in calls[1][0]                # blocked/no-op flagged

    def test_history_flags_repeated_action(self):
        from brainscore.model_helpers.api_behavioral import build_api_policy
        calls = []
        act = build_api_policy(self._mock('Action: 2', counter=calls), 'mock', history_window=8)
        # three identical ticks -> 4th prompt warns about the repeated action
        for board in ('a', 'b', 'c', 'd'):
            act(self._env_step(n_actions=3, ascii_board=board))
        assert 'times in a row' in calls[3][0]


class TestRegistration:
    def test_deepseek_is_text_only(self):
        # DeepSeek's API has no vision; it must declare text only so a vision
        # benchmark doesn't route to it at the compatibility check.
        from brainscore.models.api_closed.model import get_model
        m = get_model('deepseek-r1-behavioral')
        assert 'text' in m.in_channels and 'vision:image' not in m.in_channels
        assert callable(m._answer)

    def test_deepseek_provider_is_openai_compatible(self):
        # The DeepSeek provider is the OpenAI-compatible adapter pointed at a
        # different base_url — same wire protocol.
        from brainscore.model_helpers.api_behavioral import PROVIDERS
        assert 'deepseek' in PROVIDERS
        assert PROVIDERS['deepseek'].__name__ == '_call_deepseek'

    def test_text_only_model_sent_image_gives_actionable_error(self, monkeypatch):
        # A text-only OpenAI-compatible model (DeepSeek-V3, Llama) sent an image
        # returns a provider 404; the adapter must re-raise with the real fix.
        from brainscore.model_helpers import api_behavioral as ab

        class _FakeNotFound(Exception):
            pass

        class _FakeClient:
            def __init__(self, *a, **k):
                self.chat = self
                self.completions = self

            def create(self, **kwargs):
                raise _FakeNotFound(
                    "Error code: 404 - No endpoints found that support image input")

        import sys, types
        fake_openai = types.SimpleNamespace(OpenAI=_FakeClient)
        monkeypatch.setitem(sys.modules, 'openai', fake_openai)
        call = ab._make_openai_compatible(
            base_url='https://api.deepseek.com', label='deepseek')
        with pytest.raises(RuntimeError, match="has no image-input endpoint"):
            call('deepseek-chat', None, [{'role': 'user', 'content': [
                {'type': 'text', 'text': 'hi'},
                {'type': 'image', 'media_type': 'image/png', 'data': 'Zm9v'}]}], {'max_tokens': 16})

    def test_openrouter_provider_and_registration(self):
        # OpenRouter is the same OpenAI-compatible gateway, pointed at hundreds
        # of models. The provider exists and example models register.
        import brainscore
        from brainscore.model_helpers.api_behavioral import PROVIDERS
        from brainscore.models.api_closed.model import get_model
        assert PROVIDERS['openrouter'].__name__ == '_call_openrouter'
        assert 'llama-3.3-70b-behavioral' in brainscore.model_registry
        # an OpenRouter model that IS multimodal can declare vision
        m = get_model('or-claude-sonnet-behavioral')
        assert {'vision:image', 'text'} <= m.in_channels
        # a text-only OpenRouter model declares text only
        assert 'vision:image' not in get_model('llama-3.3-70b-behavioral').in_channels

    def test_get_model_wiring_no_api_call(self):
        # Building the model must NOT require an API key — the closure is lazy.
        from brainscore.models.api_closed.model import get_model
        m = get_model('claude-opus-behavioral')
        assert {'vision:image', 'text'} <= m.in_channels
        assert callable(m._answer)
        assert dict(m.extractor) == {}

    def test_neural_extraction_raises_clear_error(self):
        from brainscore.models.api_closed.model import get_model
        m = get_model('claude-opus-behavioral')
        from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
        from brainscore_core.compatibility import ExecutionNotFeasibleError
        from brainscore_core.streaming_helpers import neural_response
        stimuli = StimulusSet({'image_path': ['unused.png'], 'stimulus_id': ['s0']})
        stimuli.identifier = 'behavioral-only'
        # A behavioral-only model declares no neural output: a session for one is refused.
        with pytest.raises(ExecutionNotFeasibleError, match="does not produce \\['neural:IT'\\]"):
            neural_response(m, stimuli, ['neural:IT'])

    def test_unknown_identifier_raises(self):
        from brainscore.models.api_closed.model import get_model
        with pytest.raises(ValueError, match='unknown closed-API model'):
            get_model('claude-not-a-real-model')


# ── reply part: written answers under the task's settings ──────────────

PIXEL = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGNgAAAAAgABSK+kcQAAAABJRU5ErkJggg=='


def _recording_provider(answer='42'):
    calls = []

    def provider(model, system, messages, settings):
        calls.append(dict(model=model, system=system, messages=messages, settings=settings))
        return answer
    return provider, calls


class TestApiReply:
    def test_parts_in_order_instruction_as_system_and_settings(self, tmp_path):
        import base64
        from brainscore.model_helpers.api_behavioral import build_api_reply
        from brainscore_core.responses import Prompt, Text
        image = tmp_path / 'p.png'
        image.write_bytes(base64.b64decode(PIXEL))
        provider, calls = _recording_provider()
        reply = build_api_reply(provider, 'm-1')
        prompt = Prompt((('text', 'Rate it.'), ('text', 'first'), ('image', str(image)), ('text', 'second')),
                        names=('instruction', 'text', 'image_path', 'text_2'),
                        response=Text(max_tokens=512, temperature=1.0, seed=3))
        assert reply(prompt) == '42'
        call = calls[0]
        assert call['system'] == 'Rate it.'
        assert call['messages'] == [{'role': 'user', 'content': [
            {'type': 'text', 'text': 'first'},
            {'type': 'image', 'media_type': 'image/png', 'data': PIXEL},
            {'type': 'text', 'text': 'second'}]}]
        assert call['settings'] == {'max_tokens': 512, 'temperature': 1.0, 'seed': 3}

    def test_no_settings_uses_its_own_length_and_a_fixed_temperature(self):
        from brainscore.model_helpers.api_behavioral import build_api_reply
        from brainscore_core.responses import Choice, Prompt
        provider, calls = _recording_provider()
        reply = build_api_reply(provider, 'm-1', max_tokens=64)
        reply(Prompt((('text', 'x'),), response=Choice(['a', 'b'])))
        assert calls[0]['settings'] == {'max_tokens': 64, 'temperature': 0}

    def test_history_becomes_earlier_turns(self):
        from brainscore.model_helpers.api_behavioral import build_api_reply
        from brainscore_core.responses import Prompt
        provider, calls = _recording_provider()
        reply = build_api_reply(provider, 'm-1')
        earlier = Prompt((('text', 'one'),))
        reply(Prompt((('text', 'two'),), history=((earlier, 'yes'),)))
        assert [m['role'] for m in calls[0]['messages']] == ['user', 'assistant', 'user']

    def test_cache_is_keyed_on_the_settings(self, tmp_path):
        from brainscore.model_helpers.api_behavioral import build_api_reply
        from brainscore_core.responses import Prompt, Text
        provider, calls = _recording_provider()
        reply = build_api_reply(provider, 'm-1', cache_dir=tmp_path)
        shown = (('text', 'x'),)
        for response in (Text(temperature=1.0, seed=1), Text(temperature=1.0, seed=1),
                         Text(temperature=0.5, seed=1), Text(temperature=1.0, seed=1, max_tokens=8)):
            reply(Prompt(shown, response=response))
        # The repeated request is served from the cache; each new setting is a new request.
        assert len(calls) == 3

    def test_a_sampled_call_without_a_seed_is_not_cached(self, tmp_path):
        from brainscore.model_helpers.api_behavioral import build_api_reply
        from brainscore_core.responses import Prompt, Text
        calls = []

        def provider(model, system, messages, settings):
            calls.append(1)
            return f'answer {len(calls)}'
        reply = build_api_reply(provider, 'm-1', cache_dir=tmp_path)
        shown = (('text', 'x'),)
        sampled = [reply(Prompt(shown, response=Text(temperature=1.0))) for _ in range(5)]
        assert len(calls) == 5 and len(set(sampled)) == 5
        for response in (Text(temperature=1.0, seed=2), Text(temperature=0.0), Text()):
            first = reply(Prompt(shown, response=response))
            assert reply(Prompt(shown, response=response)) == first
        assert len(calls) == 8

    @pytest.mark.parametrize('settings', [{'temperature': 0.5}, {'temperature': 1.0, 'top_p': 0.9},
                                          {'seed': 1}])
    def test_anthropic_refuses_unsupported_settings_before_any_request(self, settings, monkeypatch):
        import sys
        from brainscore.model_helpers.api_behavioral import build_api_reply
        from brainscore_core.responses import Prompt, Text
        monkeypatch.setitem(sys.modules, 'anthropic', None)   # a request would fail differently
        reply = build_api_reply('anthropic', 'claude-x')
        with pytest.raises(ExecutionNotFeasibleError, match="'claude-x' refuses"):
            reply(Prompt((('text', 'x'),), response=Text(**settings)))

    def test_a_bedrock_model_that_refuses_a_temperature_is_named_with_the_remedy(self):
        from brainscore.model_helpers.api_behavioral import build_api_reply
        from brainscore_core.responses import Prompt, Text
        reply = build_api_reply('bedrock', 'us.moonshotai.kimi-k3.1')
        with pytest.raises(ExecutionNotFeasibleError, match='kimi-k3.1') as error:
            reply(Prompt((('text', 'x'),), response=Text(temperature=0.0)))
        assert 'Anthropic' not in str(error.value) and 'temperature=None' in str(error.value)

    def test_anthropic_default_temperature_is_not_sent(self, monkeypatch):
        import sys
        import types
        from brainscore.model_helpers.api_behavioral import build_api_reply
        from brainscore_core.responses import Prompt, Text
        sent = {}

        class Messages:
            def create(self, **kwargs):
                sent.update(kwargs)
                return types.SimpleNamespace(content=[types.SimpleNamespace(type='text', text=' ok ')])
        fake = types.SimpleNamespace(Anthropic=lambda: types.SimpleNamespace(messages=Messages()))
        monkeypatch.setitem(sys.modules, 'anthropic', fake)
        reply = build_api_reply('anthropic', 'claude-x')
        assert reply(Prompt((('text', 'Do it.'), ('text', 'x')), names=('instruction', 'text'),
                            response=Text(max_tokens=512, temperature=1.0))) == ' ok '   # the provider's text exactly
        assert sent == {'model': 'claude-x', 'max_tokens': 512, 'system': 'Do it.',
                        'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'x'}]}]}

    def test_anthropic_reply_returns_reasoning_and_token_usage_as_extra_data(self, monkeypatch, tmp_path):
        import sys
        import types
        from brainscore.model_helpers.api_behavioral import build_api_reply
        from brainscore_core.responses import Prompt, Text
        from brainscore_core.streaming import StreamEvent
        requests = []

        class Messages:
            def create(self, **kwargs):
                requests.append(kwargs)
                return types.SimpleNamespace(
                    content=[types.SimpleNamespace(type='thinking', thinking='Add them.'),
                             types.SimpleNamespace(type='text', text=' 4 ')],
                    usage=types.SimpleNamespace(input_tokens=7, output_tokens=2))
        fake = types.SimpleNamespace(Anthropic=lambda: types.SimpleNamespace(messages=Messages()))
        monkeypatch.setitem(sys.modules, 'anthropic', fake)
        reply = build_api_reply('anthropic', 'claude-x', cache_dir=tmp_path)
        prompt = Prompt((('text', '2 + 2?'),), response=Text())
        for _ in range(2):   # sampled at the API's default with no seed: never stored
            answer = reply(prompt)
            assert isinstance(answer, StreamEvent) and answer.payload == ' 4 '   # exactly as given
            assert answer.meta == {'reasoning': 'Add them.',
                                   'token_usage': {'input_tokens': 7, 'output_tokens': 2}}
        assert len(requests) == 2

    def test_openai_reply_returns_reasoning_and_token_usage_as_extra_data(self, monkeypatch):
        import sys
        import types
        from brainscore.model_helpers.api_behavioral import _make_openai_compatible
        from brainscore_core.responses import Prompt, Text
        message = types.SimpleNamespace(content=' 4 ', reasoning_content='Add them.')
        response = types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=message)],
            usage=types.SimpleNamespace(prompt_tokens=7, completion_tokens=2))
        client = types.SimpleNamespace(chat=types.SimpleNamespace(
            completions=types.SimpleNamespace(create=lambda **kwargs: response)))
        monkeypatch.setitem(sys.modules, 'openai', types.SimpleNamespace(OpenAI=lambda **kwargs: client))
        answer = _make_openai_compatible()('m', None, [{'role': 'user', 'content': []}], {'max_tokens': 8})
        assert answer.payload == ' 4 '   # exactly as given
        assert answer.meta == {'reasoning': 'Add them.',
                               'token_usage': {'input_tokens': 7, 'output_tokens': 2}}

    def test_video_parts_are_refused(self):
        from brainscore.model_helpers.api_behavioral import build_api_reply
        from brainscore_core.responses import Prompt
        provider, calls = _recording_provider()
        with pytest.raises(ExecutionNotFeasibleError, match='video'):
            build_api_reply(provider, 'm-1')(Prompt((('video', '/clip.mp4'),)))
        assert calls == []

    def test_each_api_model_has_one_identifier_with_both_parts(self):
        import brainscore
        from brainscore.models.api_closed.model import REGISTRY, get_model
        assert set(REGISTRY) <= set(brainscore.model_registry)
        assert not any(identifier.endswith('-reply') for identifier in brainscore.model_registry)
        model = get_model('claude-opus-behavioral')
        assert callable(model._answer) and callable(model._reply)
        assert 'behavior:text' in model.out_channels
        assert {'vision:image', 'text'} <= model.in_channels

    def test_an_api_model_answers_text_through_its_reply_and_a_plain_choice_through_its_answer(
            self, tmp_path, monkeypatch):
        """No network: a fake adapter stands in for the provider."""
        from brainscore.model_helpers import api_behavioral
        from brainscore.models.api_closed import model as api_closed
        from brainscore_core.contract import TaskContext
        from brainscore_core.responses import Choice, Text
        from brainscore_core.streaming_helpers import stimulus_session
        from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
        provider, calls = _recording_provider('long')

        monkeypatch.setitem(api_behavioral.PROVIDERS, 'openai', provider)
        monkeypatch.setattr(api_closed, '_CACHE_ROOT', str(tmp_path))
        model = api_closed.get_model('gpt-4o-behavioral')
        stimuli = StimulusSet({'stimulus_id': ['a'], 'sentence': ['xyz']})
        stimuli.identifier = 'api-one-identifier'
        for response, channel in ((Text(max_tokens=8), 'behavior:text'),
                                  (Choice(['short', 'long']), 'behavior:choice')):
            session = stimulus_session(stimuli, [channel], TaskContext(response=response))
            model.participate(session)
            answer = session.collect(channel)
            assert list(answer['raw_answer'].values if channel == 'behavior:choice'
                        else answer.values) == ['long']
        assert [call['model'] for call in calls] == ['gpt-4o-2024-08-06'] * 2
        assert calls[0]['settings'] == {'max_tokens': 8, 'temperature': 0}
        # A plain Choice goes to the answer part, which phrases its own prompt.
        assert calls[1]['messages'][0]['content'][-1] == {
            'type': 'text',
            'text': 'xyz\n\nAnswer with exactly one of: short, long.'}

    def test_an_api_reply_model_runs_coggym(self, tmp_path, monkeypatch, pinned_git):
        """API models run CogGym: the settings reach the provider call."""
        from brainscore import BrainScoreModel
        from brainscore.harnesses import coggym
        from brainscore.model_helpers.api_behavioral import build_api_reply
        from brainscore.experiments import Experiment
        import json
        from tests.coggym_stand_in import write_ready_folder
        # One trial, asked with CogGym's call: the stand-in evaluator runs in its own process.
        write_ready_folder(tmp_path, cli='''
TRIALS = ['trial-0']


def build_messages(trial, experiment):
    return 'system', [{'role': 'user', 'content': 'q'}]
''')
        provider, calls = _recording_provider('{"answer": 3}')
        model = BrainScoreModel('api-fixture', in_channels={'text'},
                                reply=build_api_reply(provider, 'm-1'))
        runner = coggym.CogGymRunner(tmp_path, model='m-1')
        Experiment(subject=model, protocol=runner.protocol(reset=lambda repetition: None),
                   output_dir=tmp_path / 'run').run()
        assert calls[0]['system'] == 'system'
        assert calls[0]['settings'] == {'max_tokens': 512, 'temperature': 1.0}
        saved = json.loads((tmp_path / 'run/coggym/run-001.json').read_text())
        assert saved['trials'][0]['response'] == '{"answer": 3}'


# ── every registered API model states its temperature ───────────────────

@pytest.mark.parametrize('identifier', sorted(__import__(
    'brainscore.models.api_closed.model', fromlist=['REGISTRY']).REGISTRY))
def test_every_request_of_a_registered_api_model_states_its_temperature(identifier, tmp_path,
                                                                        monkeypatch):
    """A provider that takes a temperature gets the stated one in every request, for every response
    kind (a registration may state none: the provider's default); the Anthropic client takes none (its default is sampling), so its sampled
    reply with no seed is never stored. A new model, provider or path is covered here."""
    import sys
    import types
    from brainscore.models.api_closed.model import REGISTRY, get_model
    from brainscore_core.contract import TaskContext
    from brainscore_core.responses import Choice, Text
    from brainscore_core.streaming_helpers import stimulus_session
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        text = types.SimpleNamespace(type='text', text='yes')
        message = types.SimpleNamespace(content='yes')
        return types.SimpleNamespace(content=[text], choices=[types.SimpleNamespace(message=message)])
    client = types.SimpleNamespace(create=create)
    client.messages = client.completions = client.chat = client
    monkeypatch.setitem(sys.modules, 'anthropic', types.SimpleNamespace(Anthropic=lambda: client))
    monkeypatch.setitem(sys.modules, 'openai', types.SimpleNamespace(OpenAI=lambda **k: client))
    bedrock = types.SimpleNamespace(meta=types.SimpleNamespace(region_name='us-east-2'),
                                    converse=lambda **k: requests.append(k['inferenceConfig']) or {
                                        'output': {'message': {'content': [{'text': 'yes'}]}}})
    from brainscore.model_helpers.api_behavioral import _bedrock_client
    _bedrock_client.cache_clear()
    monkeypatch.setitem(sys.modules, 'boto3', types.SimpleNamespace(client=lambda *a, **k: bedrock))
    monkeypatch.setitem(sys.modules, 'botocore', types.SimpleNamespace(exceptions=types.SimpleNamespace(
        NoCredentialsError=type('NoCredentialsError', (Exception,), {}))))
    monkeypatch.setitem(sys.modules, 'botocore.exceptions', sys.modules['botocore'].exceptions)
    monkeypatch.setenv('HOME', str(tmp_path))   # the response store is under the home folder
    stimuli = StimulusSet({'stimulus_id': ['s0'], 'sentence': ['The sky is blue.']})
    stimuli.identifier = 'temperature-stated'
    tasks = {'behavior:choice': [Choice(['yes', 'no']), Choice(['yes', 'no'], verbatim=True)],
             'behavior:text': [Text()]}
    sent = {}
    for output, responses in tasks.items():
        for index, response in enumerate(responses):
            before = len(requests)
            for _ in range(2):   # the second run reads the store where a reply is fixed
                get_model(identifier).participate(stimulus_session(
                    stimuli, [output], TaskContext(instruction=None if index else 'Answer.', response=response)))
            sent[output, index] = len(requests) - before
    from brainscore.model_helpers.api_behavioral import PROVIDERS, _samples_only
    if _samples_only(PROVIDERS[REGISTRY[identifier]['provider']], REGISTRY[identifier]['model']):
        # Sampled with no seed, by the answer part and the reply part: asked again each time.
        assert all(count == 2 for count in sent.values()), sent
    else:
        # The answer part sends 0; the reply part the registration's temperature (None: none sent, the
        # provider's own sampling, so the reply is asked again each time).
        cfg = REGISTRY[identifier]
        stated = cfg.get('temperature', None if cfg.get('request_fields') else 0)
        assert requests and all(r.get('temperature') in (0, stated) for r in requests)
        if stated is None:
            assert sent['behavior:text', 0] == 2, sent


class TestBedrock:
    """The bedrock provider with a stand-in at the boto3 client boundary (no AWS call)."""

    def _boto3(self, monkeypatch, calls, stop='end_turn', blocks=None):
        import sys
        import types

        class Client:
            meta = types.SimpleNamespace(region_name='us-east-2')

            def converse(self, **request):
                calls.append(request)
                return {'output': {'message': {'content': [{'text': 'press Space'}] if blocks is None else blocks}},
                        'usage': {'inputTokens': 12, 'outputTokens': 3}, 'stopReason': stop}
        botocore = types.ModuleType('botocore')
        botocore.exceptions = types.SimpleNamespace(NoCredentialsError=type('NoCredentialsError', (Exception,), {}))
        monkeypatch.setitem(sys.modules, 'botocore', botocore)
        monkeypatch.setitem(sys.modules, 'botocore.exceptions', botocore.exceptions)
        monkeypatch.setitem(sys.modules, 'boto3', types.SimpleNamespace(client=lambda service, region_name=None, **settings: Client()))
        from brainscore.model_helpers.api_behavioral import _bedrock_client
        _bedrock_client.cache_clear()

    def test_an_empty_earlier_answer_is_sent_as_stated_text_and_other_requests_do_not_change(self):
        from brainscore_core.responses import Prompt, Text
        from brainscore.model_helpers.api_behavioral import build_api_reply
        sent = []

        def provider(model, system, messages, settings):
            sent.append(messages)
            return 'ok'
        reply = build_api_reply(provider, 'stand-in', temperature=0)

        def prompt(*answers):
            history = tuple((Prompt(parts=(('text', f'turn {n}'),), names=('turn',)), said) for n, said in enumerate(answers))
            return Prompt(parts=(('text', 'You take part.'), ('text', 'now')), names=('instruction', 'turn'),
                          response=Text(max_tokens=8), history=history)
        reply(prompt('a', '', '  '))
        answers = [m['content'][0]['text'] for m in sent[0] if m['role'] == 'assistant']
        assert answers[0] == 'a' and answers[1] == answers[2] != '' and answers[1].strip()
        # A request with no empty earlier answer is the same, byte for byte, as the builder made it before.
        reply(prompt('a', 'b'))
        turn = lambda text: [{'type': 'text', 'text': text}]
        assert json.dumps(sent[1]) == json.dumps([
            {'role': 'user', 'content': turn('turn 0')}, {'role': 'assistant', 'content': turn('a')},
            {'role': 'user', 'content': turn('turn 1')}, {'role': 'assistant', 'content': turn('b')},
            {'role': 'user', 'content': turn('now')}])

    @pytest.mark.parametrize('stop, blocks, kept', [
        ('content_filtered', [], {'stop_reason': 'content_filtered'}),
        ('tool_use', [{'toolUse': {'toolUseId': 't1', 'name': 'x', 'input': {}}}],
         {'stop_reason': 'tool_use', 'dropped_blocks': ['toolUse']}),
        ('end_turn', None, {}),
    ])
    def test_a_provider_stop_that_is_not_a_normal_end_reaches_the_meta_and_the_reason(self, monkeypatch, stop,
                                                                                   blocks, kept):
        import numpy as np
        from brainscore_core.responses import Prompt, Text
        from brainscore.model_helpers.api_behavioral import build_api_reply
        from brainscore.model_helpers.screen import build_act_policy
        from tests.act_stand_ins import in_session
        self._boto3(monkeypatch, [], stop=stop, blocks=blocks)
        reply = build_api_reply('bedrock', 'qwen.qwen3-vl-235b-a22b')
        answer = reply(Prompt(parts=(('text', 'Answer.'),), names=('turn',), response=Text(max_tokens=8)))
        meta = answer.meta if hasattr(answer, 'meta') else {}
        # A normal end keeps the meta as before: no stop reason, no dropped part.
        assert {key: meta[key] for key in ('stop_reason', 'dropped_blocks') if key in meta} == kept
        row = {'vision:image': np.zeros((4, 4, 3), np.uint8), 'instruction': 'Press a key.', 'observation': {}}
        ((event,),) = [answer.values() for answer in in_session(build_act_policy(reply), [row])]
        if kept:                       # no act in the reply: the reason and the record name the provider's stop
            assert event.payload is None and stop in event.meta['parse_error']
            assert event.meta['stop_reason'] == stop
        else:                          # 'press Space' holds no JSON act: the reason names no stop
            assert 'stop_reason' not in event.meta and 'stop reason' not in event.meta['parse_error']

    def test_a_reply_cut_at_the_token_limit_keeps_its_stop_reason(self, monkeypatch):
        from brainscore_core.responses import Prompt, Text
        from brainscore.model_helpers.api_behavioral import build_api_reply
        prompt = Prompt(parts=(('text', 'Answer.'),), names=('turn',), response=Text(max_tokens=8))
        self._boto3(monkeypatch, [], stop='max_tokens')
        assert build_api_reply('bedrock', 'qwen.qwen3-vl-235b-a22b')(prompt).meta['stop_reason'] == 'max_tokens'
        self._boto3(monkeypatch, [])
        assert 'stop_reason' not in build_api_reply('bedrock', 'qwen.qwen3-vl-235b-a22b')(prompt).meta

    def test_a_claude_reply_on_bedrock_obeys_the_anthropic_settings(self, monkeypatch, tmp_path):
        from PIL import Image
        from brainscore_core.responses import Prompt, Text
        from brainscore_core.streaming import StreamEvent
        from brainscore.model_helpers.api_behavioral import build_api_reply
        calls = []
        self._boto3(monkeypatch, calls)
        Image.new('RGB', (4, 4)).save(tmp_path / 'screen.png')
        reply = build_api_reply('bedrock', 'us.anthropic.claude-sonnet-5-5')
        answer = reply(Prompt(parts=(('text', 'You take part.'), ('text', 'Now:'), ('image', str(tmp_path / 'screen.png'))),
                              names=('instruction', 'turn', 'screen'), response=Text(max_tokens=64)))
        assert isinstance(answer, StreamEvent) and answer.payload == 'press Space'
        assert answer.meta['token_usage'] == {'input_tokens': 12, 'output_tokens': 3, 'cache_read_tokens': 0,
                                              'cache_write_tokens': 0}
        request = calls[0]
        assert request['system'] == [{'text': 'You take part.'}, {'cachePoint': {'type': 'default'}}]
        assert request['inferenceConfig'] == {'maxTokens': 64}                 # no temperature for Claude
        assert request['messages'][0]['content'][1]['image']['format'] == 'png'
        with pytest.raises(Exception, match='temperature'):
            reply(Prompt(parts=(('text', 'x'),), names=('turn',), response=Text(max_tokens=8, temperature=0.5)))

    def test_another_bedrock_model_gets_the_task_temperature(self, monkeypatch):
        from brainscore_core.responses import Prompt, Text
        from brainscore.model_helpers.api_behavioral import build_api_reply
        calls = []
        self._boto3(monkeypatch, calls)
        build_api_reply('bedrock', 'meta.llama3-70b')(Prompt(parts=(('text', 'x'),), names=('turn',),
                                                             response=Text(max_tokens=8)))
        assert calls[0]['inferenceConfig'] == {'maxTokens': 8, 'temperature': 0}

    def test_request_fields_go_by_their_provider_names_and_a_registration_may_send_no_temperature(self, monkeypatch):
        from brainscore_core.responses import Prompt, Text
        from brainscore.model_helpers.api_behavioral import build_api_reply
        calls = []
        self._boto3(monkeypatch, calls)
        prompt = Prompt(parts=(('text', 'x'),), names=('turn',), response=Text(max_tokens=8))
        build_api_reply('bedrock', 'moonshotai.kimi-k2.5', request_fields={'reasoning_config': 'high'},
                        temperature=None)(prompt)
        assert calls[0]['additionalModelRequestFields'] == {'reasoning_config': 'high'}
        assert calls[0]['inferenceConfig'] == {'maxTokens': 8}                 # the provider's own temperature


def test_an_api_model_takes_frames_only_for_a_task_on_a_screen():
    from brainscore.models.api_closed.model import get_model
    subject = get_model('claude-opus-5-5-bedrock')
    assert 'vision:video' not in subject.output_inputs['behavior:text']
    assert {'motor:key', 'motor:pointer'} <= subject.out_channels


def test_a_bedrock_model_that_refuses_a_temperature_gets_none():
    from brainscore.model_helpers.api_behavioral import _call_bedrock, _samples_only
    assert _samples_only(_call_bedrock, 'us.moonshotai.kimi-k3.1') and _samples_only(_call_bedrock, 'us.anthropic.x')
    assert not _samples_only(_call_bedrock, 'moonshotai.kimi-k2.5')


def test_an_api_registration_states_its_reasoning_fields():
    from brainscore.models.api_closed.model import REGISTRY
    assert REGISTRY['claude-opus-5-5-bedrock']['request_fields']['output_config'] == {'effort': 'medium'}
    assert REGISTRY['kimi-k2.5-bedrock']['request_fields'] == {'reasoning_config': 'high'}


def test_the_bedrock_client_waits_for_a_reasoning_model(monkeypatch):
    import sys
    import types
    from brainscore.model_helpers import api_behavioral
    made = {}
    monkeypatch.setitem(sys.modules, 'boto3', types.SimpleNamespace(client=lambda *a, **k: made.update(k) or 'client'))
    api_behavioral._bedrock_client.cache_clear()
    try:
        api_behavioral._bedrock_client('us-east-1')
    finally:
        api_behavioral._bedrock_client.cache_clear()
    assert made['config'].read_timeout >= 300
