"""The installed Algonauts 2027 plugin: its three registered benchmarks and its README files. No data is read."""
import re
from importlib.resources import files
from pathlib import Path

import pytest

import brainscore
from brainscore.benchmarks.algonauts2027.benchmark import REFERENCE

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('identifier', ['Algonauts2027-fMRI-mario-cortex', 'Algonauts2027-fMRI-mario3-cortex',
                                        'Algonauts2027-fMRI-shinobi-cortex'])
def test_each_score_states_the_reference_of_the_raw_score(identifier, tmp_path, monkeypatch):
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path))
    benchmark = brainscore.load_benchmark(identifier)
    assert benchmark.identifier == identifier
    assert benchmark.ceiling.attrs['reference'] == REFERENCE
    assert not any(tmp_path.iterdir())


def test_the_benchmark_readme_that_the_data_guide_links_is_installed():
    """The data guide links the benchmark README: both files come with the installed plugin."""
    guide = Path(str(files('brainscore.data.algonauts2027') / 'README.md'))
    links = re.findall(r'\]\((\.\./\.\./benchmarks/algonauts2027/README\.md)\)', guide.read_text(encoding='utf-8'))
    assert links and (guide.parent / links[0]).resolve().is_file()
    assert Path(str(files('brainscore.benchmarks.algonauts2027') / 'README.md')).is_file()
