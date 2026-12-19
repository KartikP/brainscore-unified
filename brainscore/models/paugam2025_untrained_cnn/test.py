import numpy as np
import pytest

pytestmark = pytest.mark.unit


@pytest.mark.skipif(__import__('shutil').which('ffmpeg') is None, reason='ffmpeg is needed')
def test_a_clip_gives_one_answer_per_layer_of_cortex_through_participate(tmp_path):
    import subprocess
    import pandas as pd
    from brainscore import load_model
    from brainscore_core.streaming_helpers import neural_response
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    clip = tmp_path / 'clip.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=240x224:rate=60:duration=1.49',
                    str(clip)], check=True)
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': ['a', 'b'], 'video_path': [str(clip)] * 2}))
    stimuli.identifier = 'made-up-mario-clip'
    response = neural_response(load_model('paugam2025-untrained-cnn'), stimuli, ['neural:cortex'])
    layers = np.asarray(response['layer'].values).astype(str)
    assert sorted(set(layers)) == ['base.conv2', 'base.conv3', 'base.conv4', 'base.linear']
    assert (layers == 'base.linear').sum() == 512
    values = np.asarray(response.values).reshape(2, -1)
    assert np.allclose(values[0], values[1])          # the same clip, the same answer: no state, fixed weights


def test_the_weights_are_drawn_once_and_the_same_each_time():
    from brainscore.models.paugam2025_untrained_cnn.model import build_network
    first, second = build_network(), build_network()
    assert all(np.array_equal(a.detach().numpy(), b.detach().numpy())
               for a, b in zip(first.parameters(), second.parameters()))


def test_the_input_is_the_papers_stack_of_four_grey_frames():
    from brainscore.models.paugam2025_untrained_cnn.model import preprocess
    frames = [np.full((224, 240, 3), value, np.uint8) for value in range(16)]
    stack = preprocess(frames)
    assert tuple(stack.shape) == (1, 4, 84, 84)
    assert stack[0, :, 0, 0].tolist() == pytest.approx([v / 255 for v in (3, 7, 11, 15)])


@pytest.mark.parametrize('workers', [0, 2])
def test_its_own_sampler_runs_ahead_with_the_values_of_the_present_loop(tmp_path, monkeypatch, workers):
    """The sampler and the preprocessing carry ``rowwise``, so the clips are prepared in worker threads; the values
    are those of the same functions without the mark, bit for bit, also with a last batch that is not full."""
    import cv2
    from brainscore.model_helpers.video_wrapper import VideoWrapper
    from brainscore.models.paugam2025_untrained_cnn.model import (
        FRAMES, build_network, middle_frames, one_step, preprocess)
    monkeypatch.setattr('brainscore.model_helpers._ahead.default_workers', lambda: workers)
    generator, paths = np.random.default_rng(0), []
    for clip in range(5):
        paths.append(str(tmp_path / f'clip{clip}.mp4'))
        writer = cv2.VideoWriter(paths[-1], cv2.VideoWriter_fourcc(*'mp4v'), 60.0, (96, 96))
        if not writer.isOpened():
            pytest.skip('cv2 VideoWriter could not open the mp4v codec')
        for _ in range(20):
            writer.write(generator.integers(0, 256, (96, 96, 3), dtype=np.uint8))
        writer.release()

    def values(sampler, preprocessing):
        extractor = VideoWrapper(model=build_network(), preprocessing=preprocessing, num_frames=FRAMES,
                                 frame_sampler=sampler, post_hook_fn=one_step, batch_size=2, device='cpu')
        return extractor._from_paths(paths, ['base.conv2', 'base.linear']).values
    marked = values(middle_frames, preprocess)
    unmarked = values(lambda path, num_frames: middle_frames(path, num_frames), lambda frames: preprocess(frames))
    assert marked.tobytes() == unmarked.tobytes() and marked.shape == unmarked.shape
