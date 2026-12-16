"""``docs/reference/rules.md`` names each rule that the code cites by number, and each rule of the linter."""
import re
from pathlib import Path

import pytest

from brainscore import lint

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / 'docs' / 'reference' / 'rules.md'
# "Contract Rules 5.1, 5.2 and 5.12", "rule 2.5", "Communication Rule 2.4", "Rule R18"; a citation can go over a line.
NUMBER = r'(?:\d+\.\d+|[A-Z]\d+)'
CITATION = re.compile(rf'(?i:(communication\s+)?\brules?)\s+({NUMBER}(?:(?:,\s*|\s+and\s+){NUMBER})*)')


def citations(text):
    """``{(section, number)}`` of the rules that ``text`` cites; section None for a contract rule or a check."""
    found = set()
    for match in CITATION.finditer(re.sub(r'\n\s*(#\s*)?', ' ', text)):
        section = 'Communication rules' if match.group(1) else None
        found |= {(section, number) for number in re.findall(NUMBER, match.group(2))}
    return found


def cited():
    """``{(section, number)}`` of each rule that a file of ``brainscore/`` cites, and of each rule of the linter."""
    found = {(None, key.split()[0]) for key in lint._REMEDY if re.match(NUMBER, key)}
    for path in (ROOT / 'brainscore').rglob('*'):
        if path.suffix in ('.py', '.md'):
            found |= citations(path.read_text(encoding='utf-8'))
    return found


def page():
    """``{section: {rule}}`` of the tables of the page."""
    sections, section = {}, None
    for line in PAGE.read_text(encoding='utf-8').splitlines():
        if line.startswith('## '):
            section = line[3:]
        elif match := re.match(r'\| (\S+) \|', line):
            sections.setdefault(section, set()).add(match.group(1))
    return sections


def test_each_rule_that_the_code_cites_is_on_the_page():
    sections = page()
    others = sections['Contract rules'] | sections['Names of checks']
    missing = sorted(f'{section or "Contract rules"} {number}' for section, number in cited()
                     if number not in (sections[section] if section else others))
    assert cited() and missing == [], f'not on {PAGE.relative_to(ROOT)}: {missing}'


def test_the_check_reads_a_citation_over_two_lines_and_a_communication_rule():
    assert citations('# (Contract Rules 4.12,\n    # 5.12 and 7.4; Communication Rule 2.4; rule R18)') == {
        (None, '4.12'), (None, '5.12'), (None, '7.4'), ('Communication rules', '2.4'), (None, 'R18')}
