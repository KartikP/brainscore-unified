"""The table of reserved column names in ``docs/guides/add_data.md`` is the catalog of core."""
import re
from pathlib import Path

import pytest

from brainscore_core.io_catalog import stimulus_columns

pytestmark = pytest.mark.unit

PAGE = Path(__file__).resolve().parents[2] / 'docs' / 'guides' / 'add_data.md'


def test_the_page_names_each_column_that_feeds_an_input():
    rows = re.findall(r'^\| \w+ \(`([\w:]+)`\) \| (.+) \|$', PAGE.read_text(encoding='utf-8'), re.MULTILINE)
    shown = {column: channel for channel, columns in rows for column in re.findall(r'`(\w+)`', columns)}
    # a test or a package of this process can have added columns of its own channels
    assert shown == {column: channel for column, channel in stimulus_columns().items() if channel in set(shown.values())}
    assert set(shown.values()) == {'vision:image', 'vision:video', 'text', 'audio'}
