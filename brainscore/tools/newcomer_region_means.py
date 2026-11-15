"""Exercise tool: the mean response of each recorded region (here one layer per region)."""
import numpy as np

from brainscore.experiments import Experiment, TaskProtocol, Tool
from brainscore.tools import register_tool
from brainscore_core import TaskContext


class RegionMeans(Tool):
    name = 'region_means'

    def __init__(self, regions=('V1', 'IT')):
        self.requested_output_channels = frozenset(f'neural:{region}' for region in regions)
        self.means = {}

    def on_event(self, event):
        if event['kind'] != 'output' or not event['payload'].channel.startswith('neural:'):
            return
        region = event['payload'].channel.split(':', 1)[1]
        self.means[region] = float(np.asarray(event['payload'].payload.values, dtype=float).mean())

    def describe(self):
        return {'regions': sorted(c.split(':', 1)[1] for c in self.requested_output_channels)}


def region_means(subject, stimuli, regions=('V1', 'IT')) -> dict:
    tool = RegionMeans(regions)
    protocol = TaskProtocol(stimuli, TaskContext(task_type='passive'), identifier='newcomer-region-means',
                            conditions=['intact'], repetitions=[0])
    Experiment(subject=subject, protocol=protocol, tools=[tool]).run()
    return dict(tool.means)


register_tool('newcomer-region-means', RegionMeans)
