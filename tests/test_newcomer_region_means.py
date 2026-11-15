import os
import tempfile

os.environ.setdefault("RESULTCACHING_DISABLE", "1")
os.environ.setdefault("BRAINSCORE_HOME", tempfile.mkdtemp(prefix="newcomer-home-"))

import brainscore
import brainscore.data.newcomer_exercise  # noqa: F401
import brainscore.models.newcomer_cnn  # noqa: F401
import brainscore.tools.newcomer_region_means as tool
from brainscore.tools import load_tool


def test_tool_loads_by_identifier_and_returns_one_mean_per_region():
    assert type(load_tool('newcomer-region-means')).__name__ == 'RegionMeans'
    model = brainscore.load_model('newcomer-cnn')
    means = tool.region_means(model, brainscore.load_stimulus_set('newcomer-stimuli'))
    assert sorted(means) == ['IT', 'V1']
