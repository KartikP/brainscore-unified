"""Every relative link of every tracked Markdown file and notebook leads to a file that exists, and every
anchor (``page.md#heading``, ``#heading``) to a heading of that page. No network: links with a scheme
(``https:``, ``mailto:``) are not followed. A link is read in its paragraph, so a label or a target may run over
two lines. In a checkout with ``.git``, the target must also be tracked: a file that exists only on this computer
is not a target that a reader has.

The documents are the tracked files of the checkout (``git ls-files``; without ``.git``, every file under the
root). A copy of the tests that holds only some top-level folders (the installed profile stages ``docs``,
``examples``, ``notebooks``, ``templates`` and a few files, not ``brainscore/``) checks the links into the
folders it holds; a link into a folder that the copy does not hold is checked only in a full checkout.
"""
import json
import re
import subprocess
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[2]
FULL_CHECKOUT = (ROOT / 'brainscore' / '__init__.py').is_file()
SKIPPED_FOLDERS = {'.git', '.venv', 'venv', 'node_modules', 'build', 'dist', '__pycache__', '.pytest_cache'}

FENCE = re.compile(r'^\s*(```|~~~)')
INLINE_CODE = re.compile(r'(`+)(?:(?!\1).)+?\1')
# [text](target) and ![alt](target); the target may be in <...> and may have a "title".
INLINE_LINK = re.compile(r'!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*(<[^>]*>|[^\s()]*(?:\([^\s()]*\)[^\s()]*)*)'
                         r'(?:\s+"[^"]*"|\s+\'[^\']*\')?\s*\)')
REFERENCE = re.compile(r'^\s{0,3}\[[^\]]+\]:\s*(<[^>]*>|\S+)', re.MULTILINE)
HTML_LINK = re.compile(r'<(?:a|img)\s[^>]*?(?:href|src)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')', re.IGNORECASE)
HTML_ANCHOR = re.compile(r'<a\s[^>]*?(?:name|id)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')', re.IGNORECASE)
HEADING = re.compile(r'^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$')


def documents() -> list:
    """The tracked Markdown files and notebooks, relative to the root."""
    if (ROOT / '.git').exists():
        listed = subprocess.run(['git', 'ls-files', '-z', '--', '*.md', '*.ipynb'], cwd=ROOT, check=True,
                                capture_output=True, text=True).stdout.split('\0')
        return sorted(Path(name) for name in listed if name and (ROOT / name).is_file())
    return sorted(path.relative_to(ROOT) for pattern in ('*.md', '*.ipynb') for path in ROOT.rglob(pattern)
                  if not SKIPPED_FOLDERS & set(path.relative_to(ROOT).parts))


@lru_cache(maxsize=None)
def tracked(root: Path):
    """The tracked files of ``root`` and the folders that hold them, or None without ``.git``."""
    if not (root / '.git').exists():
        return None
    listed = subprocess.run(['git', 'ls-files', '-z'], cwd=root, check=True,
                            capture_output=True, text=True).stdout.split('\0')
    paths = {Path(name) for name in listed if name}
    return frozenset(paths | {parent for path in paths for parent in path.parents})


def markdown_text(path: Path) -> str:
    """The Markdown of a page; for a notebook, its Markdown cells, one after another."""
    text = path.read_text(encoding='utf-8')
    if path.suffix != '.ipynb':
        return text
    cells = json.loads(text).get('cells', [])
    return '\n\n'.join(''.join(cell.get('source', [])) for cell in cells if cell.get('cell_type') == 'markdown')


def paragraphs(text: str):
    """``(first line number, text)`` of each run of non-blank lines outside fenced code blocks, with inline
    code removed."""
    fence, start, block = None, None, []
    for number, line in enumerate(text.splitlines(), 1):
        match = FENCE.match(line)
        if match:
            if fence is None:
                fence = match.group(1)
            elif match.group(1) == fence:
                fence = None
        if match or fence is not None or not line.strip():
            if block:
                yield start, '\n'.join(block)
            start, block = None, []
            continue
        start = number if start is None else start
        block.append(INLINE_CODE.sub('', line))
    if block:
        yield start, '\n'.join(block)


def slug(heading: str) -> str:
    """The anchor that GitHub gives a heading: lower case, punctuation removed, spaces made hyphens."""
    text = re.sub(r'!?\[([^\]]*)\]\([^)]*\)', r'\1', heading)          # a link in a heading keeps its text
    text = re.sub(r'<[^>]+>', '', text).lower()
    kept = ''.join(char for char in text
                   if char in ' -_' or unicodedata.category(char)[0] in 'LN')
    return kept.replace(' ', '-')


@lru_cache(maxsize=None)
def anchors(path: Path) -> frozenset:
    """The anchors of a page: one for each heading (a repeated heading gets ``-1``, ``-2``, ...), and each
    ``<a name>`` or ``<a id>``."""
    text = markdown_text(path)
    found, seen = set(), {}
    fence = None
    for line in text.splitlines():
        match = FENCE.match(line)
        if match:
            fence = match.group(1) if fence is None else (None if match.group(1) == fence else fence)
            continue
        if fence is not None:
            continue
        found.update(double or single for double, single in HTML_ANCHOR.findall(line))
        heading = HEADING.match(line)
        if heading:
            base = slug(heading.group(2).replace('`', ''))
            count = seen.get(base, 0)
            seen[base] = count + 1
            found.add(base if count == 0 else f'{base}-{count}')
    return frozenset(found)


def links(path: Path):
    """``(line number, target)`` of every link of a page."""
    for start, text in paragraphs(markdown_text(path)):
        for pattern in (INLINE_LINK, REFERENCE, HTML_LINK):
            for match in pattern.finditer(text):
                target = next((group for group in match.groups() if group is not None), '')
                yield start + text.count('\n', 0, match.start()), target.strip('<>')


def problem(page: Path, target: str):
    """What is wrong with one relative link of ``page``, or None."""
    if not target or re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', target) or target.startswith('//'):
        return None                                           # a URL with a scheme: not followed
    location, _, anchor = target.partition('#')
    location = unquote(location.split('?')[0])
    if location.startswith('/'):
        return f'{target}: a link from the root of the site; write it relative to the page'
    destination = (ROOT / page).parent / location if location else ROOT / page
    try:
        inside = destination.resolve().relative_to(ROOT)
    except ValueError:
        return f'{target}: leads outside the repository'
    if not FULL_CHECKOUT and inside.parts and not (ROOT / inside.parts[0]).exists():
        return None                                           # a folder that this copy of the tests does not hold
    if not destination.exists():
        return f'{target}: no such file or folder'
    paths = tracked(ROOT)
    if paths is not None and inside.parts and inside not in paths:
        return f'{target}: not a tracked file or folder; it exists only in this copy'
    if anchor and destination.suffix in ('.md', '.ipynb') and unquote(anchor) not in anchors(destination.resolve()):
        return f'{target}: no heading of {inside} has the anchor #{anchor}'
    return None


def test_the_check_finds_documents():
    pages = documents()
    assert Path('README.md') in pages and any(page.suffix == '.ipynb' for page in pages)


@pytest.mark.parametrize('page', documents(), ids=str)
def test_relative_links_resolve(page):
    problems = [f'{page}:{number}: {message}' for number, target in links(ROOT / page)
                if (message := problem(page, target))]
    assert not problems, '\n'.join(problems)


@pytest.mark.parametrize('heading,anchor', [
    ('### Seam 1 — a new model', 'seam-1--a-new-model'),
    ('### `extractor`: one per input type', 'extractor-one-per-input-type'),
    ('## 6. Compatibility', '6-compatibility'),
    ('## Checksums (sub-01, session 1; `--part sub-01/ses-01`)', 'checksums-sub-01-session-1---part-sub-01ses-01'),
])
def test_anchor_of_a_heading(heading, anchor, tmp_path):
    page = tmp_path / 'page.md'
    page.write_text(f'{heading}\n\n```python\n# not a heading\n```\n\n{heading}\n', encoding='utf-8')
    assert anchors(page) == {anchor, f'{anchor}-1'}


def test_a_broken_link_is_found(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], 'ROOT', tmp_path)
    (tmp_path / 'docs').mkdir()
    (tmp_path / 'docs' / 'a.md').write_text('# Title\n', encoding='utf-8')
    page = Path('docs/b.md')
    (tmp_path / page).write_text('[ok](a.md#title) [anchor](a.md#missing) [file](c.md) `[code](d.md)` '
                                 '[web](https://example.org/x.md)\n', encoding='utf-8')
    found = [problem(page, target) for _, target in links(tmp_path / page)]
    assert [message is None for message in found] == [True, False, False, True]


def test_a_link_over_two_lines_and_a_single_quoted_href_are_read(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], 'ROOT', tmp_path)
    page = Path('b.md')
    (tmp_path / page).write_text("# Title\n\nA [label over\ntwo lines](missing.md) and\n"
                                 "<a href='gone.md'>a link</a> and <a id='here'></a>.\n", encoding='utf-8')
    assert list(links(tmp_path / page)) == [(3, 'missing.md'), (5, 'gone.md')]
    assert 'here' in anchors(tmp_path / page)


def test_an_untracked_target_is_found(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], 'ROOT', tmp_path)
    subprocess.run(['git', 'init', '-q'], cwd=tmp_path, check=True)
    (tmp_path / 'a.md').write_text('# Title\n', encoding='utf-8')
    (tmp_path / 'local.md').write_text('# Only here\n', encoding='utf-8')
    (tmp_path / 'b.md').write_text('[ok](a.md) [local](local.md)\n', encoding='utf-8')
    subprocess.run(['git', 'add', 'a.md', 'b.md'], cwd=tmp_path, check=True)
    found = [problem(Path('b.md'), target) for _, target in links(tmp_path / 'b.md')]
    assert found[0] is None and 'not a tracked' in found[1]
