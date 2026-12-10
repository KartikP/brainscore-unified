"""Environments, policies, a human subject and adapters for external libraries.

Device specifics stay out of ``core``; they live here. ``robotics`` holds the
DROID-shaped embodied rows and the helpers that pack and validate them;
``grid_game`` and ``gymnasium_harness`` are environments with a closed-loop
driver; ``multi_agent`` passes outputs between subjects; ``droid_policy`` and
``libero_policy`` are ready-made policies; ``human`` and ``human_replay`` are a
prototype human subject; ``adapter``, ``coggym`` and ``ewok`` adapt external
experiment libraries to the common channels.

Limit: no check reads a harness for a step counter given as time (Contract Rule 4.2); each
harness states its own clock in its info (``time_source``, ``time_inferred``), and a reviewer
reads that statement.
"""
from . import robotics
from . import human
from . import grid_game
from . import multi_agent

__all__ = ['robotics', 'human', 'grid_game', 'multi_agent']
