from functools import partial

from brainscore import benchmark_registry
from .benchmark import StLaurent2026Things


# One line per region, the participants pooled (sub-01, 02, 03: the participants with their own pRF and
# fLoc localizer masks). V4 is the human homolog hV4 (pRF mask). See benchmark.py.
benchmark_registry['StLaurent2026-fMRI-things-V1'] = partial(
    StLaurent2026Things, region='V1', identifier='StLaurent2026-fMRI-things-V1')
benchmark_registry['StLaurent2026-fMRI-things-V2'] = partial(
    StLaurent2026Things, region='V2', identifier='StLaurent2026-fMRI-things-V2')
benchmark_registry['StLaurent2026-fMRI-things-V3'] = partial(
    StLaurent2026Things, region='V3', identifier='StLaurent2026-fMRI-things-V3')
benchmark_registry['StLaurent2026-fMRI-things-V4'] = partial(
    StLaurent2026Things, region='V4', identifier='StLaurent2026-fMRI-things-V4')
benchmark_registry['StLaurent2026-fMRI-things-FFA'] = partial(
    StLaurent2026Things, region='FFA', identifier='StLaurent2026-fMRI-things-FFA')
benchmark_registry['StLaurent2026-fMRI-things-OFA'] = partial(
    StLaurent2026Things, region='OFA', identifier='StLaurent2026-fMRI-things-OFA')
benchmark_registry['StLaurent2026-fMRI-things-pSTS'] = partial(
    StLaurent2026Things, region='pSTS', identifier='StLaurent2026-fMRI-things-pSTS')
benchmark_registry['StLaurent2026-fMRI-things-PPA'] = partial(
    StLaurent2026Things, region='PPA', identifier='StLaurent2026-fMRI-things-PPA')
benchmark_registry['StLaurent2026-fMRI-things-OPA'] = partial(
    StLaurent2026Things, region='OPA', identifier='StLaurent2026-fMRI-things-OPA')
benchmark_registry['StLaurent2026-fMRI-things-MPA'] = partial(
    StLaurent2026Things, region='MPA', identifier='StLaurent2026-fMRI-things-MPA')
benchmark_registry['StLaurent2026-fMRI-things-EBA'] = partial(
    StLaurent2026Things, region='EBA', identifier='StLaurent2026-fMRI-things-EBA')
# The cortex form: the cortical voxels of each participant's fMRIPrep segmentation, sub-06 too.
benchmark_registry['StLaurent2026-fMRI-things-cortex'] = partial(
    StLaurent2026Things, region='cortex', participants=('sub-01', 'sub-02', 'sub-03', 'sub-06'),
    identifier='StLaurent2026-fMRI-things-cortex')
