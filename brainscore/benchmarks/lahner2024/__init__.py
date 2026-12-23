from functools import partial

from brainscore import benchmark_registry
from .auditory_roi import build_auditory_mask
from .benchmark import Lahner2024BOLDMoments, _visual_benchmark


# One registry line per variant: the builder, the full identifier (the registry key) and the parts
# that make the variant. Every variant fits GLM betas (one estimate per clip). The four visual-only
# variants are `VoxelBenchmark`s (`benchmark._visual_benchmark`); the three multimodal variants are the
# class `Lahner2024BOLDMoments`.
# The parts:
# - `form` (visual-only variants, one input form each, Contract Rule 5.1): `'clips'` shows the clips on
#   vision:video; `'frames'` (`-frames`) shows 3 frames of each clip on vision:image and averages them;
# - `channels` (multimodal variants): the visual stream and the sound track (records
#   neural:IT and neural:A1);
# - the voxels: all, `reliability_threshold=0.3` (`-visualROI`: reliability of
#   the participant mean at least 0.3, chosen by reliability anywhere on the cortex, not by
#   an atlas), or `voxel_mask_fn=build_auditory_mask` (`-auditoryROI`: early
#   auditory cortex, lateral STG and the planum, Destrieux atlas on fsaverage5).
# Every variant follows the protocol of the data set: one fit on the
# 933 training-set videos of the assembly, the correlation on the 93 test-set videos
# (id above 1000), and the mask from the reliability on the training-set videos.
# Only the three visual-ROI variants normalize by a measured ceiling:
# per voxel, the reliability of the participant mean on the videos they score (the 93
# test-set videos, each shown 10 times to a participant), a lower bound; the other variants return
# the raw correlation. Every line is version 2 (see the module docstring of
# `benchmark.py` for what changed from version 1).
_AUDIOVISUAL = ('vision:image', 'vision:video', 'audio')

benchmark_registry['Lahner2024-fMRI-naturalistic'] = partial(
    _visual_benchmark, form='clips', identifier='Lahner2024-fMRI-naturalistic')
benchmark_registry['Lahner2024-fMRI-naturalistic-visualROI'] = partial(
    _visual_benchmark, form='clips', reliability_threshold=0.3, identifier='Lahner2024-fMRI-naturalistic-visualROI')
benchmark_registry['Lahner2024-fMRI-naturalistic-frames'] = partial(
    _visual_benchmark, form='frames', identifier='Lahner2024-fMRI-naturalistic-frames')
benchmark_registry['Lahner2024-fMRI-naturalistic-frames-visualROI'] = partial(
    _visual_benchmark, form='frames', reliability_threshold=0.3,
    identifier='Lahner2024-fMRI-naturalistic-frames-visualROI')
benchmark_registry['Lahner2024-fMRI-naturalistic-multimodal'] = partial(
    Lahner2024BOLDMoments, channels=_AUDIOVISUAL, identifier='Lahner2024-fMRI-naturalistic-multimodal')
benchmark_registry['Lahner2024-fMRI-naturalistic-multimodal-visualROI'] = partial(
    Lahner2024BOLDMoments, channels=_AUDIOVISUAL, reliability_threshold=0.3,
    identifier='Lahner2024-fMRI-naturalistic-multimodal-visualROI')
benchmark_registry['Lahner2024-fMRI-naturalistic-multimodal-auditoryROI'] = partial(
    Lahner2024BOLDMoments, channels=_AUDIOVISUAL, voxel_mask_fn=build_auditory_mask,
    identifier='Lahner2024-fMRI-naturalistic-multimodal-auditoryROI')

# The TR time-series class (`benchmark_timeresolved.Lahner2024BOLDMoments_timeresolved`) is not registered.
# It does not separate a trained model from the same model with random weights: of
# the seven variants that were registered, none scored more than 0.016 above its
# random-weight floor and two variants scored below the floor (measured 2026-11-16 on
# the hosted data with this code, models clip-vit-b-32, videomae-base, vjepa1-vitl,
# clip-wav2vec2 and vjepa1-wav2vec2 and their random-weight floors).
# To use it, build it directly, for example
# `Lahner2024BOLDMoments_timeresolved(folds=RunBlocks(40), reliability_threshold=0.3,
# identifier='...')`; its docstring lists the parts. A time-resolved variant that
# follows the data set's own analysis is planned.
