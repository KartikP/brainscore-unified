"""The made-up source of the LeBel2023 build: a pickle of one story of 6 scans and 4 voxels."""
import pickle
import types

import numpy as np


def lebel_source(tmp_path, monkeypatch, offline):
    n_tr = 6
    story = types.SimpleNamespace(brain_data=np.arange(n_tr * 4, dtype=np.float32).reshape(n_tr, 4),
                                  tr_times=np.arange(n_tr + 15) * 2.0, words=['one', 'two', 'three'],
                                  data_times=[21.0, 23.0, 25.0])
    source = tmp_path / 'lebel'
    source.mkdir()
    (source / 'assembly_lebel_uts03.pkl').write_bytes(
        pickle.dumps(types.SimpleNamespace(stories=['story'], story_data={'story': story})))
    return source


SOURCES = {'LeBel2023-UTS03': lebel_source}
