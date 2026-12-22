"""A tiny made-up source of your build, so that a test runs the build with no download and no network.

``tests/test_data/test_data_packaging.py`` reads ``SOURCES`` of each data plugin. While the builder in ``__init__.py``
states no ``build=``, nothing runs. When it states one, the test runs
``python -m brainscore.data package your-measurements``
on this source, and it fails while ``SOURCES`` has no data identifier of the build. The plugin never imports this file.
"""


def make_source(tmp_path, monkeypatch, offline):
    """TODO: write a few made-up values in the layout of your source (``layout=`` of the builder), never real data.

    Write under ``tmp_path`` and return the folder, or return nothing when your script fetches its source.
    ``monkeypatch`` and ``offline`` (docs/guides/add_data.md, "The made-up source") replace checksums and downloads.
    """
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'responses.csv').write_text('stimulus_id,neuroid_id,response\nstim000,n000,0.5\nstim001,n000,-0.5\n')
    return source


SOURCES = {'your-measurements': make_source}       # one data identifier of each build
