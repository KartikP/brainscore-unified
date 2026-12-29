"""The version of the package is the same text in each file that states it."""
import re
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


def test_the_version_is_equal_in_each_place():
    version = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']['version']
    partner = tomllib.loads((ROOT / 'examples' / 'partner_tool' / 'pyproject.toml').read_text())['project']
    newest = re.search(r'^## (\d\S*) \(\d{4}-\d\d-\d\d\)$', (ROOT / 'CHANGELOG.md').read_text(), flags=re.M).group(1)
    assert f'brainscore=={version}' in partner['dependencies']
    assert newest == version
