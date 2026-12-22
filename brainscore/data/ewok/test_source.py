"""The made-up source of the EWoK build: one made-up item, no EWoK sentence."""
import pandas as pd


def ewok_source(tmp_path, monkeypatch, offline):
    source = tmp_path / 'ewok'
    source.mkdir()
    pd.DataFrame([dict(Domain='synthetic', MetaTemplateID='1', TemplateID='0', Version='0',
                       Context1='context A', Context2='context B', Target1='target A', Target2='target B')]
                 ).to_csv(source / 'native.csv', index=False)
    return source


SOURCES = {'EWoK-core-1.0': ewok_source}
