"""TODO: one-line description of the model and what it can be scored on.

A model that takes sound. It is ONE BrainScoreModel construction; the optional parts are those of the image template
(``answer``, ``reply``, ``policy``, ``intervention``: docs/class_map.md).

**This file runs as-is.** It registers a small network with random weights, so the whole path works offline. Swap in
your real backbone a piece at a time and keep the tests green. The random weights are scaffolding, not a scientific
claim: a real registration loads pretrained weights here.
"""
from brainscore import BrainScoreModel

IDENTIFIER = 'your-model'


class Processor:
    """TODO: delete this stand-in and give AudioWrapper the processor of your network, for example
    transformers.AutoFeatureExtractor.from_pretrained('<model>'). It gets a list of
    waveforms of one length and gives the network's inputs."""
    sampling_rate = 16000                          # the wrapper loads each file at this rate

    def __call__(self, audio, sampling_rate, return_tensors='pt', **_):
        import numpy as np
        import torch
        return {'input_values': torch.as_tensor(np.stack(audio), dtype=torch.float32)}


def load_wav(path, sampling_rate):
    """One wav file as a mono waveform in [-1, 1]. AudioWrapper has a loader of its own that also resamples and reads
    other formats; it needs torchaudio or librosa, which the install does not have. This one needs neither."""
    import numpy as np
    from scipy.io import wavfile
    rate, wave = wavfile.read(path)
    if rate != sampling_rate:
        raise ValueError(f'{path} has {rate} samples per second and the model takes {sampling_rate}: resample the file, '
                         'or remove audio_loader= and install torchaudio or librosa.')
    # Sample type: (the value of silence, the largest distance from it). An 8-bit file is unsigned.
    ranges = {'uint8': (128, 128), 'int16': (0, 2 ** 15 - 1), 'int32': (0, 2 ** 31 - 1), 'float32': (0, 1)}
    if wave.dtype.name not in ranges:
        raise ValueError(f'{path} has samples of type {wave.dtype.name}; this loader reads {", ".join(ranges)}. '
                         'Convert the file, or remove audio_loader= and install torchaudio or librosa.')
    silence, largest = ranges[wave.dtype.name]
    wave = (wave.astype(np.float32) - silence) / np.float32(largest)
    return wave.mean(axis=-1) if wave.ndim > 1 else wave


def get_model() -> BrainScoreModel:
    # Heavy imports stay inside get_model: __init__.py imports this file, and a registration loads none.
    import torch.nn as nn
    from brainscore.model_helpers.audio_wrapper import AudioWrapper

    class Backbone(nn.Module):
        """TODO: your network, for example transformers.AutoModel.from_pretrained('<model>').eval()."""

        def __init__(self):
            super().__init__()
            self.features = nn.Conv1d(1, 16, kernel_size=400, stride=320)      # 50 steps for each second
            self.encoder = nn.Linear(16, 16)       # <- recorded below: (batch, time, features)

        def forward(self, input_values):
            return self.encoder(self.features(input_values[:, None]).transpose(1, 2))

    backbone = Backbone().eval()
    audio_extractor = AudioWrapper(
        model=backbone, processor=Processor(), identifier=IDENTIFIER,
        layer_aggregation='mean',      # one vector for each clip; 'sequence' keeps the time steps
        audio_loader=load_wav)

    return BrainScoreModel(
        identifier=IDENTIFIER,
        model=backbone,
        region_layer_map={'A1': 'encoder'},   # brain region -> layer to record. TODO: yours.
        extractor={'audio': audio_extractor},
    )
