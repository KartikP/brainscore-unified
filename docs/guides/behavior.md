# Behavior

Behavioral benchmarks compare answers instead of activity. A `TaskContext` says what the subject is asked to do; its `response` says what form the answer takes. Each response, part and record, and the rules of each, are in [Answers](../reference/answers.md).

The code on this page runs as written with these stand-ins: a few words as stimuli, and a model whose `reply` part always answers "real". Replace them with your stimuli and your model:

```python
import pandas as pd
from brainscore import BrainScoreModel
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet


# Words shown as text, with their correct labels
def word_table(words, labels):
    return StimulusSet(pd.DataFrame({'stimulus_id': words, 'sentence': words, 'label': labels}))


train_stimuli = word_table(['house', 'blick', 'table', 'florp'], ['real', 'pseudo', 'real', 'pseudo'])
test_stimuli = word_table(['river', 'snarp'], ['real', 'pseudo'])
model = BrainScoreModel(identifier='always-real', in_channels={'text'},
                        reply=lambda prompt: 'real')   # a reply part: always answers 'real'
```

```python
from brainscore_core import TaskContext
from brainscore_core.responses import Choice, Scale, Text

task = TaskContext(
    instruction='Is this a real word?',
    response=Choice(['real', 'pseudo']),   # the form of the answer
    fitting_stimuli=train_stimuli,         # labeled examples, for a readout
)
```

The responses (`Choice`, `Scale`, `Text`, `Segments`) and the channel of each are in [Responses](../reference/answers.md#responses).

**The order of a trial.** A model that replies receives a `Prompt`: the instruction, the stimulus, then the response's directive. When a stimulus has several parts (a sentence and a clip), say the order people saw them in with `present`:

```python
TaskContext(instruction='Which way does the ball move?', present=('text', 'video'),
            response=Choice(['left', 'right', 'up', 'down']))
```

Run the task through a session, or attach `RecordBehavior` in an [experiment](experiments.md):

```python
from brainscore_core.streaming_helpers import stimulus_session

# Session: stimuli, requested outputs, task
session = stimulus_session(test_stimuli, ['behavior:choice'], task)
model.participate(session)
choices = session.collect('behavior:choice')   # BehavioralAssembly: presentation x choice
model.reset()
print(choices.values.tolist())   # [[1.0, 0.0], [1.0, 0.0]]: 'real' for both words
```

## Which part answers

Each kind of answer (choice, rating, probabilities, reaction time, text, log probabilities) comes from one named part of the model: writing (`reply`), a fixed-choice answer (`answer`), the likelihood of the options (`likelihood`) or a trained readout (`behavioral_readout_layer`). A part gives a kind directly or converts another kind (the [table of paths](../reference/answers.md#how-an-answer-was-given)). When two parts could give it, the registration says which one, in `behavior_map={...}` (the code calls this line a statement, and the chosen part the owner); a kind that a part only converts is given only when that line names it, for example `('likelihood', 'softmax')` for the probabilities. A session that asks for a kind the model has no part for stops before any compute:

```python
def answer(stimulus_row, instruction, label_set):   # answers a plain Choice
    return 'real'


def likelihood(prompt, candidates):                 # the log probability of each option
    return {candidate: 0.0 if candidate == 'real' else -2.0 for candidate in candidates}


owned = BrainScoreModel(
    identifier='owned-parts', in_channels={'text'},
    answer=answer, reply=lambda prompt: 'real', likelihood=likelihood,
    behavior_map={
        'behavior:probabilities': ('likelihood', 'softmax')})   # derived from the log scores

choice = stimulus_session(test_stimuli, ['behavior:choice', 'behavior:probabilities'], TaskContext(
    instruction='Is this a real word?', response=Choice(['real', 'pseudo'])))
owned.participate(choice)
print(choice.collect('behavior:choice').attrs['response']['method'],   # generation (answer)
      choice.collect('behavior:probabilities').attrs['response']['method'])   # likelihood
```

When one part gives a kind directly, the registration names nothing; a converted kind it does not name is not given:

```python
# Reply and likelihood parts, nothing named
plain = BrainScoreModel(identifier='plain-parts', in_channels={'text'},
                        reply=lambda prompt: 'real', likelihood=likelihood)
choice = stimulus_session(test_stimuli, ['behavior:choice'], TaskContext(
    instruction='Is this a real word?', response=Choice(['real', 'pseudo'])))
plain.participate(choice)
print(choice.collect('behavior:choice').attrs['response']['method'],   # generation (reply)
      'behavior:probabilities' in plain.out_channels)                  # False: no conversion named
```

The rules of the parts, and each refusal: [Which part answers](../reference/answers.md#which-part-answers). How a Brain-Score 2.0 benchmark asks its tasks: [Brain-Score 2.0 task types](../reference/answers.md#brain-score-20-task-types). A model that answers through a hosted API: [Hosted models](../reference/answers.md#hosted-models).

See [Lesson 6](../../notebooks/lessons/06_behavior.ipynb) and [Lesson 5](../../notebooks/lessons/05_layers_and_regions.ipynb).
