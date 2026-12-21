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
# "Contract Rules 5.1, 5.2 and 5.12", "rule 5.1a", "Communication Rule C2.4", "Rule R18"; a citation can go over a line.
# A letter after the number is part of it: 5.1a is another rule than 5.1.
NUMBER = r'(?:C?\d+\.\d+[a-z]?(?![a-z])|[A-Z]\d+(?!\.?\d))'
CITATION = re.compile(rf'(?i:\brules?)\s+({NUMBER}(?:(?:,\s*|\s+and\s+){NUMBER})*)')


def citations(text):
    """The numbers of the rules that ``text`` cites."""
    found = set()
    for match in CITATION.finditer(re.sub(r'\n\s*(#\s*)?', ' ', text)):
        found |= set(re.findall(NUMBER, match.group(1)))
    return found


def linter_rules():
    """Each rule id that ``python -m brainscore.lint`` can print: the first word of each key of its remedies and
    of the responsibilities of ``source_checks``, and each text in ``lint.py`` that is a rule id."""
    keys = [*lint._REMEDY, *source_checks.RESPONSIBILITIES]
    keys += [node.value for node in ast.walk(ast.parse(Path(lint.__file__).read_text(encoding='utf-8')))
             if isinstance(node, ast.Constant) and isinstance(node.value, str)]
    return {key.split()[0] for key in keys if key.split() and re.fullmatch(NUMBER, key.split()[0])}


def cited():
    """The number of each rule that a file of ``brainscore/`` cites, and of each rule of the linter."""
    found = linter_rules()
    for path in (ROOT / 'brainscore').rglob('*'):
        if path.suffix in ('.py', '.md'):
            found |= citations(path.read_text(encoding='utf-8'))
    return found


def page():
    """The rule number of each row of the page, in order."""
    return re.findall(rf'^\| ({NUMBER}) \|', PAGE.read_text(encoding='utf-8'), re.MULTILINE)


def test_each_rule_that_the_code_cites_is_on_the_page():
    missing = sorted(cited() - set(page()))
    assert cited() and missing == [], f'not on {PAGE.relative_to(ROOT)}: {missing}'


def test_each_number_on_the_page_names_one_rule():
    assert {'2.3', 'C2.3', 'E3', 'R1'} <= set(page())
    assert sorted(page()) == sorted(set(page()))


def test_a_communication_rule_is_cited_with_its_letter():
    """Without the C, the number is that of another rule, a contract rule."""
    wrong = [path.relative_to(ROOT).as_posix() for folder in ('brainscore', 'docs') for path in (ROOT / folder).rglob('*')
             if path.suffix in ('.py', '.md') and re.search(r'(?i)communication\s+rules?\s+\d', path.read_text(encoding='utf-8'))]
    assert wrong == []


def test_a_rule_with_a_letter_is_not_the_rule_without_it():
    assert citations('(Contract Rule 5.1a), rule 5.1 and rule 4.10 b') == {'5.1a', '5.1', '4.10'}


def test_the_check_reads_a_citation_over_two_lines_and_a_communication_rule():
    assert citations('# (Contract Rules 4.12,\n    # 5.12 and 7.4; Communication Rule C2.4; rule R18)') == {
        '4.12', '5.12', '7.4', 'C2.4', 'R18'}


def test_the_check_takes_each_rule_that_the_linter_prints():
    """Written out by reading lint.py and source_checks.py: a new rule id of the linter must also come here."""
    assert linter_rules() == {'1.3', '2.2', '3.7', '3.8', '4.12', '5.1', '5.12', '5.13', '7.4', '11.4', 'E3', 'G5',
                              'R1', 'R2', 'R4', 'R6', 'R7', 'R9', 'R11', 'R12', 'R14', 'R15', 'R17', 'R18', 'R20'}
