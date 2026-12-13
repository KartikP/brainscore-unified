"""The failure message of the tests that keep ``import brainscore`` and the loaders light."""


def heavy_import_message(what: str, output: str) -> str:
    return (f'{what} imported a heavy library (the output below names it). A plugin package '
            'imports its heavy code inside its factory, not at module top, as '
            'templates/new_model/model.py does (inside get_model).\n'
            + output)
