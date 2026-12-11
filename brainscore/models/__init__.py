"""Unified Brain-Score model registrations.

Each plugin folder here (a sub-package whose name does not start with ``_``) adds
its entries to ``brainscore.model_registry``. A folder is imported when one of its
identifiers is asked for; ``_shared`` is a helper module, not a plugin.
"""

__all__ = []
