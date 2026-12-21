# the following import is needed to configure pytest for `generic_plugin_tests`
# noinspection PyUnresolvedReferences
try:
    from brainscore_core.plugin_management.generic_plugin_tests_helper import pytest_addoption  # noqa: F401
except ModuleNotFoundError as absent:
    if absent.name != 'pytest_check':
        raise

    def pytest_addoption(parser):
        """The option of the command, so that the checks are skipped with their reason and not refused."""
        parser.addoption('--plugin_directory', default=None)

    def pytest_report_header():
        return ("the checks that every model gets are skipped: they need pytest-check, which the `test` extra installs "
                "(CONTRIBUTING.md, 'Before a pull request')")
