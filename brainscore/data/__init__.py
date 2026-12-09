"""Unified-owned data plugins.

A plugin folder here (a sub-package whose name does not start with ``_``) is
imported when one of its identifiers is asked for, and registers factories, local
assets and its ``DataBuilder``; ``local``, ``packaging`` and ``__main__`` are modules,
not plugins. Actual data I/O stays deferred until ``brainscore.load_dataset``,
``brainscore.load_stimulus_set`` or ``package_data`` is called.
"""

from brainscore.data.packaging import DataBuilder, package_data

__all__ = ['DataBuilder', 'package_data']
