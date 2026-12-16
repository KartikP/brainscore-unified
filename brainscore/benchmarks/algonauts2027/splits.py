"""The fixed visits of the three Algonauts 2027 within-game benchmarks.

A visit is one session (``ses-NNN``) of one participant. Each packaged visit of a game has exactly one role:
``fit`` (the ridge fit and its penalty search), ``validation`` or ``test``. The lists were selected once from the
packaged data (Mario 76/20/23, Mario 3 55/15/19, Shinobi III 23/6/6 visits, 243 in all) and never change: a new
selection is a new benchmark version. A score fits on the ``fit`` visits and evaluates one other role.
"""
from types import MappingProxyType
from typing import Mapping, Tuple

GAMES = ('mario', 'mario3', 'shinobi')
ROLES = ('fit', 'validation', 'test')
EVALUATION_ROLES = ('validation', 'test')
PARTICIPANT_COUNTS = MappingProxyType({'mario': 5, 'mario3': 5, 'shinobi': 3})

# game -> participant -> role -> session numbers
_SESSIONS = {
    'mario': {
        'sub-01': {'fit': (1, 2, 5, 6, 7, 8, 10, 12, 13, 15, 16, 17, 20, 21), 'validation': (4, 11, 18),
                   'test': (3, 9, 14, 19)},
        'sub-02': {'fit': (2, 3, 6, 7, 8, 9, 12, 13, 14, 17, 18, 19, 22, 23), 'validation': (5, 11, 15, 20),
                   'test': (4, 10, 16, 21)},
        'sub-03': {'fit': (1, 2, 4, 6, 9, 10, 11, 12, 15, 16, 17, 20, 21, 22, 25, 26, 27, 30),
                   'validation': (5, 14, 19, 24, 29), 'test': (3, 7, 13, 18, 23, 28)},
        'sub-05': {'fit': (1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 17, 18, 19, 22), 'validation': (5, 10, 15, 21),
                   'test': (4, 11, 16, 20)},
        'sub-06': {'fit': (1, 2, 5, 6, 7, 8, 11, 12, 13, 15, 17, 19, 20, 21, 24, 25), 'validation': (3, 10, 16, 22),
                   'test': (4, 9, 14, 18, 23)},
    },
    'mario3': {
        'sub-01': {'fit': (2, 3, 5, 6, 7, 8, 12, 16, 17, 18, 20, 21, 22, 23), 'validation': (4, 13, 15, 24),
                   'test': (1, 11, 14, 19, 25)},
        'sub-02': {'fit': (3, 4, 5, 6, 7, 10, 11, 13, 14, 15, 18, 19), 'validation': (1, 8, 16),
                   'test': (2, 9, 12, 17)},
        'sub-03': {'fit': (2, 4, 5, 6, 8, 9, 10, 12, 15, 16, 17, 18), 'validation': (1, 11, 14),
                   'test': (3, 7, 13, 19)},
        'sub-05': {'fit': (3, 4, 5, 6, 8, 10), 'validation': (1, 7), 'test': (2, 9)},
        'sub-06': {'fit': (1, 2, 4, 6, 8, 9, 12, 13, 15, 16, 17), 'validation': (5, 10, 14),
                   'test': (3, 7, 11, 18)},
    },
    'shinobi': {
        'sub-01': {'fit': (2, 5, 6, 7, 8, 9, 10, 11), 'validation': (3, 12), 'test': (4, 13)},
        'sub-02': {'fit': (2, 6, 7, 9, 12, 13, 14, 15), 'validation': (5, 10), 'test': (8, 11)},
        'sub-06': {'fit': (3, 4, 5, 7, 10, 11, 13), 'validation': (6, 12), 'test': (1, 8)},
    },
}


def validate_visits(sessions: Mapping, counts: Mapping = PARTICIPANT_COUNTS) -> None:
    """Raise ``ValueError`` unless ``sessions`` (game -> participant -> role -> session numbers) names exactly the
    games of ``counts`` with their number of participants, gives each participant every role, each role at least
    one visit in increasing order, and each visit one role only."""
    if set(sessions) != set(counts):
        raise ValueError(f'the games are {sorted(sessions)}, not {sorted(counts)}')
    for game, people in sessions.items():
        if len(people) != counts[game]:
            raise ValueError(f'{game} has {len(people)} participants, not {counts[game]}')
        for participant, roles in people.items():
            where = f'{game} {participant}'
            if set(roles) != set(ROLES):
                raise ValueError(f'{where}: roles {sorted(roles)}, not {list(ROLES)}')
            seen = {}
            for role in ROLES:
                numbers = tuple(roles[role])
                if not numbers or list(numbers) != sorted(set(numbers)) or not all(
                        isinstance(n, int) and n > 0 for n in numbers):
                    raise ValueError(f'{where} {role}: {numbers} is not a non-empty increasing list of sessions')
                for number in numbers:
                    if number in seen:
                        raise ValueError(f'{where}: ses-{number:03d} is in {seen[number]} and in {role}')
                    seen[number] = role


validate_visits(_SESSIONS)
VISITS = MappingProxyType({game: MappingProxyType({participant: MappingProxyType({
    role: tuple(f'ses-{n:03d}' for n in numbers) for role, numbers in roles.items()})
    for participant, roles in people.items()}) for game, people in _SESSIONS.items()})
del _SESSIONS


def participants(game: str) -> Tuple[str, ...]:
    """The participants of ``game`` (``'sub-01'``), in order."""
    if game not in VISITS:
        raise ValueError(f'{game!r} is not an Algonauts 2027 benchmark game: {", ".join(GAMES)}')
    return tuple(sorted(VISITS[game]))


def visits(game: str, participant: str, role: str) -> Tuple[str, ...]:
    """The sessions (``'ses-004'``) of one role of ``participant`` in ``game``, in increasing order."""
    if participant not in participants(game):
        raise ValueError(f'{participant!r} is not a participant of {game}: {", ".join(participants(game))}')
    if role not in ROLES:
        raise ValueError(f'{role!r} is not a role: {", ".join(ROLES)}')
    return VISITS[game][participant][role]
