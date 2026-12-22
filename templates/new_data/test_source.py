"""A tiny made-up source for each build of this plugin: file names and layout of the real source, a few made-up values.

The packaging test of the repository (``tests/test_data/test_data_packaging.py``) finds this file in
``brainscore/data/<your_name>/``. It runs ``python -m brainscore.data package your-measurements`` on each source named in
``SOURCES``, with no network, and it fails while a build has no source. No other file changes.

The example data are generated, so this plugin has no build yet. When you give the ``DataBuilder`` in ``__init__.py`` a
``build=``, change the function below to write what your script reads, and name it in ``SOURCES``. Put no real data
here. The plugin does not import this file when it loads; a test of your script can import it too.
"""
import pandas as pd


def made_up_source(tmp_path, monkeypatch, offline):
    """Write the source and return its folder, or return None when your script fetches the source itself.

    ``tmp_path`` is a new empty folder. ``monkeypatch`` is that of pytest. ``offline`` holds what a script that fetches
    gets in place of the network: ``offline.objects`` (S3 key: bytes) and ``offline.programs`` (program name, such as
    ``aws``: a function that takes the command line as a list).
    """
    source = tmp_path / 'your_name'
    source.mkdir()
    pd.DataFrame({'stimulus_id': ['stim000', 'stim001'], 'response': [0.1, 0.2]}).to_csv(
        source / 'responses.csv', index=False)
    return source


# One entry for each build, under one of its data identifiers; builds that read the same files can share a function.
# TODO: with a build, SOURCES is {'your-measurements': made_up_source}
SOURCES = {}
