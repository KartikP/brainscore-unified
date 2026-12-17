"""The skills for coding agents in ``.agents/skills/<name>/SKILL.md``: the front matter names the folder, Claude Code
reads each through a relative link ``.claude/skills/<name>``, each page stays short, and each ``python -m`` module and
each repository path that a page names exists; each shell block passes the check of the shell blocks of the manual.
``test_document_links.py`` checks the links. The installed copy of the tests holds no ``.agents``: nothing to check."""
import importlib.util
import os
import re
from pathlib import Path

from tests.test_package.test_build_commands_in_texts import shell_blocks, shell_problems

ROOT = Path(__file__).resolve().parents[2]
SKILLS = sorted(path.parent for path in (ROOT / '.agents' / 'skills').glob('*/SKILL.md'))
PAGES = [ROOT / 'AGENTS.md', *(folder / 'SKILL.md' for folder in SKILLS)] if SKILLS else []
FRONT = re.compile(r'\A---\nname: (\S+)\ndescription: (.+)\n---\n')
MODULE = re.compile(r'python -m (brainscore[\w.]*)')
PATH = re.compile(r'(?<![\w/.<-])((?:brainscore|tests|docs|templates|\.github)/[\w./<>-]*)')


def test_a_checkout_has_the_skills_and_the_files_that_import_agents_md():
    if not (ROOT / '.git').exists():
        return
    assert [folder.name for folder in SKILLS] == ['submit-benchmark', 'submit-data', 'submit-metric-or-tool',
                                                  'submit-model']
    for name in ('CLAUDE.md', 'GEMINI.md'):
        assert (ROOT / name).read_text() == '@AGENTS.md\n'


def test_the_front_matter_names_the_folder_and_says_when_to_use_it():
    for folder in SKILLS:
        match = FRONT.match((folder / 'SKILL.md').read_text())
        assert match and match.group(1) == folder.name, folder
        assert 'Use when' in match.group(2), folder


def test_claude_code_reads_each_skill_through_a_relative_link():
    for folder in SKILLS:
        link = ROOT / '.claude' / 'skills' / folder.name
        assert link.is_symlink() and os.readlink(link) == f'../../.agents/skills/{folder.name}', link


def test_each_page_is_short():
    for page in PAGES:
        assert len(page.read_text().splitlines()) <= (30 if page.name == 'AGENTS.md' else 80), page


def test_each_module_shell_block_and_repository_path_that_a_page_names_exists():
    missing = []
    for page in PAGES:
        text = page.read_text()
        missing += [problem for number, block in shell_blocks(text)
                    for problem in shell_problems(f'{page.relative_to(ROOT)}:{number}', block)]
        missing += [f'{page.name}: python -m {module}' for module in MODULE.findall(text)
                    if importlib.util.find_spec(module) is None
                    or (importlib.util.find_spec(module).submodule_search_locations
                        and importlib.util.find_spec(f'{module}.__main__') is None)]
        missing += [f'{page.relative_to(ROOT)}: {path}' for path in PATH.findall(text)    # a placeholder: its folder
                    if not (ROOT / (path.split('<')[0].rsplit('/', 1)[0] if '<' in path else path)).exists()]
    assert not missing, '\n'.join(missing)
