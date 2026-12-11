"""Connect a caller-supplied OpenPI-style policy to the UMI policy part."""
import numpy as np

from brainscore_core.streaming import StreamEvent
from brainscore.harnesses.robotics import validate_cameras


__all__ = ['DroidPolicy']


class DroidPolicy:
    """Map DROID rows to ``policy.infer(request)['actions']``.

    A row carries named cameras on ``vision:image`` (``exterior_1``,
    ``exterior_2``, ``wrist``), body state on ``proprioception`` and the task text
    on ``instruction``; construct the model with ``policy_in_channels=DroidPolicy.inputs``.
    The model calls ``reset()`` when an episode begins.

    No weights, network client, hardware, or image transforms are created here.
    The supplied policy owns preprocessing and inference. ``reset_policy`` must
    restore the state required by the experiment, including RNG state if exact
    paired comparisons are intended. ``action_spec`` describes the eight policy
    outputs; its units and bounds must match the checkpoint and chosen protocol.
    """

    inputs = ('vision:image', 'proprioception', 'instruction')

    def __init__(self, policy, *, action_spec, reset_policy, external_camera='exterior_1',
                 action_horizon=1):
        if external_camera not in ('exterior_1', 'exterior_2'):
            raise ValueError('Choose exterior_1 or exterior_2 explicitly')
        if type(action_horizon) is not int or action_horizon < 1:
            raise ValueError('action_horizon must be a positive integer')
        if len(action_spec.names) != 8:
            raise ValueError('DROID policy requires seven joint commands and one gripper command')
        if not callable(reset_policy):
            raise TypeError('Provide an explicit policy reset callback')
        if not callable(getattr(policy, 'infer', None)):
            raise TypeError('Policy must expose infer(request)')
        self.policy = policy
        self.action_spec = action_spec
        self.reset_policy = reset_policy
        self.external_camera = external_camera
        self.action_horizon = action_horizon
        self._pending = []
        self._step_num = 0
        self._chunk_id = -1
        self._chunk_index = 0
        self._prediction_horizon = None

    def reset(self):
        self._pending.clear()
        self._step_num = 0
        self._chunk_id = -1
        self._chunk_index = 0
        self._prediction_horizon = None
        self.reset_policy()

    def __call__(self, row):
        if not self._pending:
            cameras = row['vision:image']
            validate_cameras(cameras)
            body = row['proprioception']
            request = {
                'observation/exterior_image_1_left': np.array(cameras[self.external_camera], copy=True),
                'observation/wrist_image_left': np.array(cameras['wrist'], copy=True),
                'observation/joint_position': np.array(body['joint_position'], copy=True),
                'observation/gripper_position': np.array(body['gripper_position'], copy=True),
                'prompt': row.get('instruction') or '',
            }
            try:
                actions = np.asarray(self.policy.infer(request)['actions'])
                if actions.ndim != 2 or actions.shape[1] != 8 or len(actions) < self.action_horizon:
                    raise ValueError('Expected an action chunk of shape (horizon, 8) covering action_horizon')
                checked = [self.action_spec.validate(action) for action in actions]
            except BaseException:
                self._pending.clear()
                raise
            self._pending = checked[:self.action_horizon]
            self._prediction_horizon = len(checked)
            self._chunk_id += 1
            self._chunk_index = 0
        response = StreamEvent('motor', self._pending.pop(0), None, {
            'action_horizon': self.action_horizon, 'external_camera': self.external_camera,
            'step_num': self._step_num, 'action_transform': 'none',
            'prediction_horizon': self._prediction_horizon,
            'execution_horizon': self.action_horizon,
            'chunk_id': self._chunk_id, 'chunk_index': self._chunk_index,
            'scheduler': 'policy_adapter', 'action_kind': 'single',
            'control_period_ms': self.action_spec.period_ms})
        self._chunk_index += 1
        self._step_num += 1
        return {'motor': response}
