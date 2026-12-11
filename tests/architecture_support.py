"""Shared helpers for the architecture enforcement checks (E3, E4, E5).

Each check reads source with ``ast`` and never imports the code it reads. A
check collects a set of findings and compares it with an allow-list of
today's known violations: a new finding fails, and an allow-list entry that
is no longer found fails too, so the allow-list can only shrink.
"""
from brainscore.validation.source_checks import (  # noqa: F401  the finders' helpers, one definition
    imports, is_private, module_name, package_root, plugin_test, python_files)


def compare(found, allowed, what, remedies=None):
    """Fail on a finding that is not allowed and on an allowed entry not found.

    ``remedies`` maps the first element of a finding to what the author must do;
    the message prints it for each rule that a new finding fails on.
    """
    new = sorted(set(found) - set(allowed))
    stale = sorted(set(allowed) - set(found))
    hints = ''.join(f'\n  {rule}: {remedies[rule]}' for rule in sorted({n[0] for n in new})
                    if remedies and rule in remedies)
    assert not new, f'new {what}: {new}{hints}'
    assert not stale, f'allow-list entries that no longer violate; remove them: {stale}'
