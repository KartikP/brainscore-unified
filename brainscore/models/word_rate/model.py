"""Word rate: a floor with no content for a story that a benchmark presents one word at a time.

The subject gives the same value, 1.0, on one unit for every text row it is shown. It reads no
text, so two stories with the same words at the same times and with other words at those times
give the same response. What it can know is only that a row was presented.

What it measures. ``LeBel2023-UTS03-encoding`` (and its ``-smoke`` and ``-languagemask`` variants)
presents one row per spoken word and resamples each answer onto the scans with a Lanczos filter at
the word onset times. A response of 1.0 for every word then becomes the word rate of each scan (the
``wordrate`` feature of the Huth lab: the Lanczos sum of ones at the word times). Its score is how much
of the benchmark's value comes from the timing of the words alone, with no word content.

Limit: on a benchmark that presents one row per scan, sentence or clip (``LeBel2023-UTS03-encoding-
contextwindow``, a sentence benchmark), the response is the same for every row and carries no
information; the run there is an error, since a constant response gives no correlation.

Word rate counts every row of the word table, the empty words included, as the Huth lab does;
LITcoder counts only the words that are not empty, in bins of one scan.
"""
import numpy as np

from brainscore_core.contract import Subject
from brainscore_core.streaming import StreamEvent
from brainscore_core.streaming_helpers import drain_session_inputs
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly

LAYER = 'word_count'


class WordRate(Subject):
    identifier = 'word-rate'
    in_channels = {'text'}
    out_channels = {'neural:language_system'}
    region_layer_map = {'language_system': LAYER}

    def participate(self, session) -> None:
        if set(session.outputs or ()) != {'neural:language_system'}:
            from brainscore_core.compatibility import ExecutionNotFeasibleError
            raise ExecutionNotFeasibleError(
                f"word-rate answers only neural:language_system; got {sorted(session.outputs or ())}.",
                channels=set(session.outputs or ()) - {'neural:language_system'})
        ids = [event.meta['stimulus_id'] for event in drain_session_inputs(session)]
        response = NeuroidAssembly(
            np.ones((len(ids), 1), dtype=np.float32), dims=['presentation', 'neuroid'],
            coords={'stimulus_id': ('presentation', ids),
                    'stimulus_index': ('presentation', np.arange(len(ids))),
                    'neuroid_id': ('neuroid', [LAYER]),
                    'layer': ('neuroid', [LAYER]),
                    'region': ('neuroid', ['language_system'])})
        session.respond(StreamEvent('neural:language_system', response, None, {}))
