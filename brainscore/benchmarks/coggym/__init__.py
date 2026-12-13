"""Public CogGym experiments, evaluated by the pinned upstream runner."""
from functools import partial

from brainscore import benchmark_registry

# Matches CogGym a1cd9df1118fec80eba7463de237d1497d77e041's public manifest.
EXPERIMENTS = {
    **{f'Levine2020Logic/exp{i}': 'text' for i in range(1, 7)},
    'Yoon2020Polite/exp1': 'text',
    'Yoon2020Polite/exp2': 'text',
    'Tsvilodub2025Nonliteral/exp1': 'text',
    'Tsvilodub2025Nonliteral/exp3b': 'text',
    'Hu2023Fine/exp1': 'text',
    'Aboody2025Inferring/exp1': 'image',
    'Aboody2025Inferring/exp2': 'image',
    'JaraEttinger2021Quantitative/exp1': 'image',
    'JaraEttinger2021Quantitative/exp2': 'image',
    'JaraEttinger2021Quantitative/exp3': 'image',
    'Chandra2024Cooperative/exp1': 'image',
    'Bass2022Partial/exp1': 'video',
    'Fu2025Hierarchical/exp1': 'video',
    'Fu2025Hierarchical/exp2': 'video',
    'sosa2021Moral/exp1': 'video',
    'sosa2021Moral/exp2': 'video',
    'sosa2021Moral/exp3': 'video',
}

from .benchmark import CogGymBenchmark  # noqa: E402  (benchmark.py reads EXPERIMENTS)

# One line for each experiment of EXPERIMENTS: the identifier and the experiment it runs.
benchmark_registry['CogGym.Levine2020Logic.exp1'] = partial(CogGymBenchmark, 'Levine2020Logic/exp1')
benchmark_registry['CogGym.Levine2020Logic.exp2'] = partial(CogGymBenchmark, 'Levine2020Logic/exp2')
benchmark_registry['CogGym.Levine2020Logic.exp3'] = partial(CogGymBenchmark, 'Levine2020Logic/exp3')
benchmark_registry['CogGym.Levine2020Logic.exp4'] = partial(CogGymBenchmark, 'Levine2020Logic/exp4')
benchmark_registry['CogGym.Levine2020Logic.exp5'] = partial(CogGymBenchmark, 'Levine2020Logic/exp5')
benchmark_registry['CogGym.Levine2020Logic.exp6'] = partial(CogGymBenchmark, 'Levine2020Logic/exp6')
benchmark_registry['CogGym.Yoon2020Polite.exp1'] = partial(CogGymBenchmark, 'Yoon2020Polite/exp1')
benchmark_registry['CogGym.Yoon2020Polite.exp2'] = partial(CogGymBenchmark, 'Yoon2020Polite/exp2')
benchmark_registry['CogGym.Tsvilodub2025Nonliteral.exp1'] = partial(CogGymBenchmark, 'Tsvilodub2025Nonliteral/exp1')
benchmark_registry['CogGym.Tsvilodub2025Nonliteral.exp3b'] = partial(CogGymBenchmark, 'Tsvilodub2025Nonliteral/exp3b')
benchmark_registry['CogGym.Hu2023Fine.exp1'] = partial(CogGymBenchmark, 'Hu2023Fine/exp1')
benchmark_registry['CogGym.Aboody2025Inferring.exp1'] = partial(CogGymBenchmark, 'Aboody2025Inferring/exp1')
benchmark_registry['CogGym.Aboody2025Inferring.exp2'] = partial(CogGymBenchmark, 'Aboody2025Inferring/exp2')
benchmark_registry['CogGym.JaraEttinger2021Quantitative.exp1'] = partial(
    CogGymBenchmark, 'JaraEttinger2021Quantitative/exp1')
benchmark_registry['CogGym.JaraEttinger2021Quantitative.exp2'] = partial(
    CogGymBenchmark, 'JaraEttinger2021Quantitative/exp2')
benchmark_registry['CogGym.JaraEttinger2021Quantitative.exp3'] = partial(
    CogGymBenchmark, 'JaraEttinger2021Quantitative/exp3')
benchmark_registry['CogGym.Chandra2024Cooperative.exp1'] = partial(CogGymBenchmark, 'Chandra2024Cooperative/exp1')
benchmark_registry['CogGym.Bass2022Partial.exp1'] = partial(CogGymBenchmark, 'Bass2022Partial/exp1')
benchmark_registry['CogGym.Fu2025Hierarchical.exp1'] = partial(CogGymBenchmark, 'Fu2025Hierarchical/exp1')
# Fu2025Hierarchical/exp2 is not registered: CogGym's scorer matches 0 of its 99 trial ids (they end in _exN).
benchmark_registry['CogGym.sosa2021Moral.exp1'] = partial(CogGymBenchmark, 'sosa2021Moral/exp1')
benchmark_registry['CogGym.sosa2021Moral.exp2'] = partial(CogGymBenchmark, 'sosa2021Moral/exp2')
benchmark_registry['CogGym.sosa2021Moral.exp3'] = partial(CogGymBenchmark, 'sosa2021Moral/exp3')
