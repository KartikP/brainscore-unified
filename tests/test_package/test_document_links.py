"""Every relative link of every tracked Markdown file and notebook leads to a file that exists, and every
anchor (``page.md#heading``, ``#heading``) to a heading of that page. No network: links with a scheme
(``https:``, ``mailto:``) are not followed. A link is read in its paragraph, so a label or a target may run over
two lines. In a checkout with ``.git``, the target must also be tracked: a file that exists only on this computer
is not a target that a reader has.

The documents are the tracked files of the checkout (``git ls-files``). Without a git index (the installed
profile copies ``tests``, ``docs``, ``examples``, ``notebooks``, ``templates`` and some top-level files, not the
``brainscore/`` source), the documents are the files that the copy holds, and a link whose first path part is a
top-level folder that the copy does not hold is not checked; every other link is checked. The copy holds one
installed file under ``brainscore/`` (for the LIBERO evaluator), so ``brainscore/`` counts as held only with
its ``__init__.py``. Text in code blocks, in code spans and in HTML comments holds no links.
"""
import json
import os
import re
import subprocess
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[2]
SKIPPED_FOLDERS = {'.git', '.venv', 'venv', 'node_modules', 'build', 'dist', '__pycache__', '.pytest_cache'}

FENCE = re.compile(r'^\s*(```|~~~)')
INLINE_CODE = re.compile(r'(`+)(?:(?!\1).)+?\1')
# [text](target) and ![alt](target); the text may hold escaped or nested brackets, the target may be in <...>,
# and a title may follow in "...", '...' or (...).
INLINE_LINK = re.compile(r'!?\[(?:\\.|[^\[\]\\]|\[(?:\\.|[^\[\]\\])*\])*\]'
                         r'\(\s*(<[^>]*>|[^\s()]*(?:\([^\s()]*\)[^\s()]*)*)'
                         r'(?:\s+"[^"]*"|\s+\'[^\']*\'|\s+\([^()]*\))?\s*\)')
# A ``](`` that no form above reads: the check cannot see its target, so it fails in place of a silent pass.
UNREAD_LINK = re.compile(r'(?<!\\)\]\(')
REFERENCE = re.compile(r'^\s{0,3}\[[^\]]+\]:\s*(<[^>]*>|\S+)', re.MULTILINE)
HTML_LINK = re.compile(r'<(?:a|img)\s[^>]*?(?:href|src)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')', re.IGNORECASE)
HTML_ANCHOR = re.compile(r'<a\s[^>]*?(?:name|id)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')', re.IGNORECASE)
HEADING = re.compile(r'^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$')
COMMENT = re.compile(r'<!--.*?-->', re.DOTALL)
INDENTED = re.compile(r'^(?: {4}|\t)')
LIST_ITEM = re.compile(r'^\s{0,3}(?:[-*+]|\d+[.)])(?:\s|$)')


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
    """The Markdown of a page; for a notebook, its Markdown cells, one after another. An HTML comment becomes
    the line breaks it held."""
    text = path.read_text(encoding='utf-8')
    if path.suffix == '.ipynb':
        cells = json.loads(text).get('cells', [])
        text = '\n\n'.join(''.join(cell.get('source', [])) for cell in cells if cell.get('cell_type') == 'markdown')
    return COMMENT.sub(lambda match: '\n' * match.group().count('\n'), text)


def paragraphs(text: str):
    """``(first line number, text)`` of each run of non-blank lines outside fenced and indented code blocks, with
    inline code removed. A line indented by four spaces is code when it does not continue a paragraph or a list."""
    fence, start, block, in_list, code = None, None, [], False, False
    for number, line in enumerate(text.splitlines(), 1):
        match = FENCE.match(line)
        if match:
            if fence is None:
                fence = match.group(1)
            elif match.group(1) == fence:
                fence = None
        elif fence is None and line.strip():
            indented = bool(INDENTED.match(line))
            code = indented and (code or not (block or in_list))
            if LIST_ITEM.match(line) and not indented:
                in_list = True
            elif not line[0].isspace() and not block:
                in_list = False
        if match or fence is not None or not line.strip() or code:
            if block:
                yield start, '\n'.join(block)
            start, block = None, []
            continue
        start = number if start is None else start
        block.append(INLINE_CODE.sub('', line))
    if block:
        yield start, '\n'.join(block)


def slug(heading: str) -> str:
    """The anchor that GitHub gives a heading: lower case, punctuation removed, spaces made hyphens. The text
    of a code span counts as it is written, also when it looks like HTML."""
    spans = []
    text = INLINE_CODE.sub(lambda match: f'\0{spans.append(match.group().strip("`")) or len(spans) - 1}\0', heading)
    text = re.sub(r'!?\[([^\]]*)\]\([^)]*\)', r'\1', text)          # a link in a heading keeps its visible text
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\0(\d+)\0', lambda match: spans[int(match.group(1))], text).lower()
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
        found.update(double or single for double, single in HTML_ANCHOR.findall(INLINE_CODE.sub('', line)))
        heading = HEADING.match(line)
        if heading:
            base = slug(heading.group(2))
            count = seen.get(base, 0)
            seen[base] = count + 1
            found.add(base if count == 0 else f'{base}-{count}')
    return frozenset(found)


def links(path: Path):
    """``(line number, target)`` of every link of a page, an image inside the text of a link included. A ``](``
    that is not part of a link that the check reads gives the target None."""
    for start, text in paragraphs(markdown_text(path)):
        read = []
        for pattern in (INLINE_LINK, REFERENCE, HTML_LINK):
            for outer in pattern.finditer(text):
                inner = (INLINE_LINK.finditer(text, outer.start() + 1, text.rfind('](', 0, outer.start(1)))
                         if pattern is INLINE_LINK else ())
                for match in (outer, *inner):
                    read.append(match.span())
                    target = next((group for group in match.groups() if group is not None), '')
                    yield start + text.count('\n', 0, match.start()), target.strip('<>')
        for match in UNREAD_LINK.finditer(text):
            if not any(begin <= match.start() < end for begin, end in read):
                yield start + text.count('\n', 0, match.start()), None


def held(folder: str) -> bool:
    """Whether this copy holds the top-level ``folder``; ``brainscore/`` only with its ``__init__.py``."""
    return (ROOT / folder / '__init__.py').is_file() if folder == 'brainscore' else (ROOT / folder).is_dir()


def problem(page: Path, target: str):
    """What is wrong with one relative link of ``page``, or None."""
    if target is None:
        return 'a link in a form that this check does not read; write it as [text](target)'
    if not target or re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', target) or target.startswith('//'):
        return None                                           # a URL with a scheme: not followed
    location, _, anchor = target.partition('#')
    location = unquote(location.split('?')[0])
    if location.startswith('/'):
        return f'{target}: a link from the root of the site; write it relative to the page'
    destination = (ROOT / page).parent / location if location else ROOT / page
    written = Path(os.path.normpath(page.parent / location if location else page))   # the path as the page names it
    try:
        inside = destination.resolve().relative_to(ROOT.resolve())
    except ValueError:
        return f'{target}: leads outside the repository'
    if written.parts[:1] == ('..',):
        return f'{target}: leads outside the repository'
    paths = tracked(ROOT)
    if paths is None and len(inside.parts) > 1 and not held(inside.parts[0]):
        return None                                           # a folder that this copy of the tests does not hold
    if not destination.exists():
        return f'{target}: no such file or folder'
    if paths is not None and inside.parts and inside not in paths:
        return f'{target}: not a tracked file or folder; it exists only in this copy'
    if paths is not None and written.parts and written not in paths:
        return f'{target}: {written} is not a tracked file or folder, though it leads to one in this copy'
    if anchor and destination.suffix in ('.md', '.ipynb') and unquote(anchor) not in anchors(destination.resolve()):
        return f'{target}: no heading of {inside} has the anchor #{anchor}'
    return None


def test_the_check_finds_documents():
    pages = documents()
    assert Path('README.md') in pages and any(page.suffix == '.ipynb' for page in pages)
    if (ROOT / '.git').exists():                              # the pages for coding agents, and their skills
        assert Path('AGENTS.md') in pages and Path('.agents/skills/submit-data/SKILL.md') in pages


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
    ('## [`Model`](a.md)', 'model'),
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


def test_an_untracked_symbolic_link_to_a_tracked_file_is_found(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], 'ROOT', tmp_path)
    subprocess.run(['git', 'init', '-q'], cwd=tmp_path, check=True)
    (tmp_path / 'a.md').write_text('# Title\n', encoding='utf-8')
    (tmp_path / 'local.md').symlink_to('a.md')
    (tmp_path / 'b.md').write_text('[ok](a.md#title) [local](local.md) [anchor](local.md#title)\n', encoding='utf-8')
    subprocess.run(['git', 'add', 'a.md', 'b.md'], cwd=tmp_path, check=True)
    found = [problem(Path('b.md'), target) for _, target in links(tmp_path / 'b.md')]
    assert found[0] is None and all('local.md is not a tracked' in message for message in found[1:])


@pytest.mark.parametrize('title', ['(title)', '"title"', "'title'"])
def test_a_link_with_a_title_gives_its_target(title, tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], 'ROOT', tmp_path)
    (tmp_path / 'b.md').write_text(f'[x](gone.md {title})\n', encoding='utf-8')
    assert list(links(tmp_path / 'b.md')) == [(1, 'gone.md')]
    assert 'no such file' in problem(Path('b.md'), 'gone.md')


def test_an_html_anchor_in_code_is_not_an_anchor(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], 'ROOT', tmp_path)
    page = Path('b.md')
    (tmp_path / page).write_text("Example: `<a id='fake'></a>`\n\n```html\n<a id='fenced'></a>\n```\n\n"
                                 "## The `<a id='x'>` tag\n\n[x](#fake) [y](#fenced) [z](#the-a-idx-tag)\n",
                                 encoding='utf-8')
    found = [problem(page, target) for _, target in links(tmp_path / page)]
    assert [message is None for message in found] == [False, False, True]


def test_a_link_that_the_check_cannot_read_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], 'ROOT', tmp_path)
    (tmp_path / 'b.md').write_text('[a [b [c]]](gone.md)\n', encoding='utf-8')
    found = [problem(Path('b.md'), target) for _, target in links(tmp_path / 'b.md')]
    assert len(found) == 1 and 'does not read' in found[0]


def test_text_in_code_blocks_and_comments_is_not_a_link(tmp_path):
    (tmp_path / 'b.md').write_text('Text\n\n    [sample](gone.md)\n\n<!-- [Draft](gone.md)\n[Two](gone.md) -->\n\n'
                                   '- item\n\n    [kept](a.md)\n', encoding='utf-8')
    assert list(links(tmp_path / 'b.md')) == [(10, 'a.md')]


def test_an_image_inside_a_link_gives_both_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], 'ROOT', tmp_path)
    (tmp_path / 'a.md').write_text('# Title\n', encoding='utf-8')
    (tmp_path / 'b.md').write_text('[![Diagram](gone.png)](a.md)\n', encoding='utf-8')
    found = {target: problem(Path('b.md'), target) for _, target in links(tmp_path / 'b.md')}
    assert found.keys() == {'a.md', 'gone.png'} and found['a.md'] is None and 'no such' in found['gone.png']


def test_without_an_index_a_folder_that_the_copy_does_not_hold_is_not_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], 'ROOT', tmp_path)
    (tmp_path / 'docs').mkdir()
    (tmp_path / 'brainscore' / 'helper').mkdir(parents=True)          # one staged file, not the source
    (tmp_path / 'brainscore' / 'helper' / 'x.py').write_text('', encoding='utf-8')
    (tmp_path / 'b.md').write_text('[a](brainscore/x.py) [b](absent/x.md) [c](gone.md) [d](docs/gone.md)\n',
                                   encoding='utf-8')
    found = [problem(Path('b.md'), target) for _, target in links(tmp_path / 'b.md')]
    assert found[:2] == [None, None] and all('no such' in message for message in found[2:])
