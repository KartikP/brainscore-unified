"""A rule that no check reads is stated as a limit where its check would live (Contract Rules 3.6 and 4.2)."""
import re

import pytest

from tests.architecture_support import package_root

pytestmark = pytest.mark.unit

ROOT = package_root('brainscore')     # the checkout, or the installed package
PLACES = {'validation/benchmark_parity.py': 'Contract Rule 3.6', 'harnesses/__init__.py': 'Contract Rule 4.2'}


@pytest.mark.parametrize('place, rule', PLACES.items())
def test_the_limit_is_stated_where_the_check_would_live(place, rule):
    stated = re.search(r'Limit:[^.]*' + re.escape(rule), (ROOT / place).read_text(encoding='utf-8'))
    assert stated, f'state in {place}: "Limit: no check reads ... ({rule}) ..."'
