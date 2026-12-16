"""``docs/reference/rules.md`` names each rule that the code cites by number, and each rule of the linter."""
import ast
import re
from pathlib import Path

import pytest

from brainscore import lint
from brainscore.validation import source_checks

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / 'docs' / 'reference' / 'rules.md'
# "Contract Rules 5.1, 5.2 and 5.12", "rule 5.1a", "Communication Rule 2.4", "Rule R18"; a citation can go over a line.
# A letter after the number is part of it: 5.1a is another rule than 5.1.
NUMBER = r'(?:\d+\.\d+[a-z]?(?![a-z])|[A-Z]\d+)'
CITATION = re.compile(rf'(?i:(communication\s+)?\brules?)\s+({NUMBER}(?:(?:,\s*|\s+and\s+){NUMBER})*)')


def citations(text):
    """``{(section, number)}`` of the rules that ``text`` cites; section None for a contract rule or a check."""
    found = set()
    for match in CITATION.finditer(re.sub(r'\n\s*(#\s*)?', ' ', text)):
        section = 'Communication rules' if match.group(1) else None
        found |= {(section, number) for number in re.findall(NUMBER, match.group(2))}
    return found


def linter_rules():
    """Each rule id that ``python -m brainscore.lint`` can print: the first word of each key of its remedies and
    of the responsibilities of ``source_checks``, and each text in ``lint.py`` that is a rule id."""
    keys = [*lint._REMEDY, *source_checks.RESPONSIBILITIES]
    keys += [node.value for node in ast.walk(ast.parse(Path(lint.__file__).read_text(encoding='utf-8')))
             if isinstance(node, ast.Constant) and isinstance(node.value, str)]
    return {key.split()[0] for key in keys if key.split() and re.fullmatch(NUMBER, key.split()[0])}


def cited():
    """``{(section, number)}`` of each rule that a file of ``brainscore/`` cites, and of each rule of the linter."""
    found = {(None, number) for number in linter_rules()}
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


def missing(citations_, sections):
    """The cited rules that are not rows of the page."""
    others = sections['Contract rules'] | sections['Names of checks']
    return sorted(f'{section or "Contract rules or Names of checks"} {number}' for section, number in citations_
                  if number not in (sections[section] if section else others))


def test_each_rule_that_the_code_cites_is_on_the_page():
    assert cited() and missing(cited(), page()) == [], f'not on {PAGE.relative_to(ROOT)}: {missing(cited(), page())}'


def test_a_rule_with_a_letter_is_not_the_rule_without_it():
    assert citations('(Contract Rule 5.1a), rule 5.1 and rule 4.10 b') == {(None, '5.1a'), (None, '5.1'), (None, '4.10')}
    rows = {'Contract rules': {'5.1'}, 'Names of checks': set(), 'Communication rules': set()}
    assert missing({(None, '5.1a')}, rows) == ['Contract rules or Names of checks 5.1a']


def test_the_check_reads_a_citation_over_two_lines_and_a_communication_rule():
    assert citations('# (Contract Rules 4.12,\n    # 5.12 and 7.4; Communication Rule 2.4; rule R18)') == {
        (None, '4.12'), (None, '5.12'), (None, '7.4'), ('Communication rules', '2.4'), (None, 'R18')}


def test_the_check_takes_each_rule_that_the_linter_prints():
    """Written out by reading lint.py and source_checks.py: a new rule id of the linter must also come here."""
    assert linter_rules() == {'1.3', '2.2', '3.7', '3.8', '4.12', '5.1', '5.12', '7.4', '11.4', 'E3', 'G5',
                              'R1', 'R2', 'R4', 'R6', 'R7', 'R9', 'R11', 'R12', 'R14', 'R15', 'R17', 'R18', 'R20'}
