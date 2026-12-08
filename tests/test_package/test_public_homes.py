"""A plugin imports the shared parts it uses from their public homes, never from a private module path.

The homes (decision sheet 1, group C): the score helpers from ``brainscore.benchmarks``; the download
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
    from brainscore.benchmarks import benchmark_score, noise_ceiling, not_estimated, voxel_score  # noqa: F401
    from brainscore.model_helpers.downloads import ModelDownloadRequired, file_preflight, hf_preflight  # noqa: F401
    from brainscore.model_helpers.video_wrapper import fit_frames, tubelet_spatial_mean  # noqa: F401
