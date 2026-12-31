"""A plugin imports the shared parts it uses from their public homes, never from a private module path.

The homes (decision sheet 1, groups C and H): the score helpers from ``brainscore.benchmarks``; the download
pre-flight from ``brainscore.model_helpers.downloads``; the clip helpers ``fit_frames`` and
``tubelet_spatial_mean`` from ``brainscore.model_helpers.video_wrapper``.

Static: files are parsed, never imported.
"""
import pytest

from tests.architecture_support import imports, module_name, package_root

pytestmark = pytest.mark.unit

ROOT = package_root('brainscore')
MOVED = {'brainscore.benchmarks._score': None, 'brainscore.models._downloads': None,
         'brainscore.models._shared': {'fit_frames', 'tubelet_spatial_mean'}}


def _private_paths():
    for kind in ('benchmarks', 'models'):
        for path in sorted((ROOT / kind).glob('*/**/*.py')):
            relative = path.relative_to(ROOT).as_posix()
            for imported, names in imports(path.read_text(encoding='utf-8'), module_name('brainscore', relative)):
                if imported == 'brainscore.models' and '_downloads' in names:
                    imported, names = 'brainscore.models._downloads', []
                if imported in MOVED and (MOVED[imported] is None or MOVED[imported] & set(names)):
                    yield f'{relative} | {imported}'


def test_plugins_import_shared_parts_from_their_public_homes():
    assert list(_private_paths()) == []


def test_the_public_homes_offer_the_parts():
    from brainscore.benchmarks import across_trial_variance, benchmark_score, not_estimated, voxel_score  # noqa: F401
    from brainscore.model_helpers.downloads import ModelDownloadRequired, file_preflight, hf_preflight  # noqa: F401
    from brainscore.model_helpers.video_wrapper import fit_frames, tubelet_spatial_mean  # noqa: F401


def test_the_ready_made_builders_follow_the_build_part_rule():
    """Group H: a function that builds a part is called ``build_<part>``; the two selection helpers are private."""
    import brainscore
    from brainscore.model_helpers import api_behavioral, intervention
    from brainscore.model_helpers.api_behavioral import build_api_answer, build_api_policy  # noqa: F401
    from brainscore.model_helpers.intervention import build_pytorch_intervention  # noqa: F401
    gone = {api_behavioral: ('api_answer', 'api_policy'), intervention: ('pytorch_intervention',),
            brainscore: ('selection_coordinates', 'selection_unit_indices')}
    assert [f'{module.__name__}.{name}' for module, names in gone.items() for name in names
            if name in vars(module)] == []
