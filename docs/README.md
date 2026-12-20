# Brain-Score UMI manual

In a neuroscience or psychology experiment, an experimenter presents stimuli to a participant, records what the participant does or what their neurons do, and compares the measurements with data from people and animals. The Unified Model Interface (UMI, a working name) runs such an experiment with a model in the participant's place. A **benchmark** is an experiment with its data and a metric; its score says how close the model's answers, or the activity of the layers that stand for the brain regions it names, come to what was measured.

Two kinds of users meet here, and each does their part once:

- **An experimenter** writes a procedure once: the stimuli, the task, the outputs to record, the data and the metric. It then runs on every model that fits.
- **A modeler** adapts a model once, as a subject. It then takes part in every experiment that fits.

Both use the instruments of a lab: recording of answers and of internal activity, localizers, interventions that can be undone, and saved records to analyze again. Every Brain-Score vision and language model and benchmark keeps working. UMI adds any kind of input (images, text, sound, video), tasks in which the model acts in a game or a robot environment, interventions, and several regions or conditions in one run.

```mermaid
flowchart LR
    subgraph Experiment["Experiment or benchmark (the experimenter)"]
        S[Stimuli or environment]
        M[Brain or behavior data, and a metric]
    end
    subgraph Subj["Subject (the participant)"]
        P["participate(session)"]
        MOD[Model: network, policy, API, ...]
    end
    S -- "input events on channels<br/>(vision:image, text, audio, observation, lesion)" --> P
    P <--> MOD
    P -- "response events on channels<br/>(behavior:choice, neural:IT, motor)" --> M
    M --> SC[Score with its reference, or a saved record]
```

The experiment sends inputs to the subject on named channels; the subject answers on output channels; the benchmark compares the answers with the data.

## Do

- [Install](guides/install.md): install the four packages and check the install.
- [Score a model](guides/score_a_model.md): score a model on a benchmark.
- [Add a model](guides/wrap_your_model.md): add your own model, from one command to a score.
- [Add a benchmark](guides/write_a_benchmark.md): add your own benchmark, from one command to a score.
- [Whole-brain benchmarks](guides/whole_brain.md): score a model on every point of the cortex, see the accuracy on the brain, and add your own.

## Go further

**Run and change a model**

- [Behavior](guides/behavior.md): get choices or answers from a model.
- [Closed loop](guides/closed_loop.md): run a game, simulator or robot task.
- [Experiments](guides/experiments.md): compare conditions, record activity, replay a run.
- [Perturb and select units](guides/perturb_and_select_units.md): silence or change units, or choose units by function.
- [Existing models](guides/existing_models.md): use a model already in Brain-Score.
- [Laptop](guides/laptop.md): the pairs that run on 16 GB with no GPU, with measured time and memory.

**Add data, a metric or an output**

- [Data](guides/data.md): load a dataset, the data sets of the unified package, and the access that each plugin needs.
- [Add a data plugin](guides/add_data.md): add a dataset of your own.
- [The metric template](../templates/new_metric/README.md): add a metric.
- [A new kind of output](guides/new_output.md): get a new kind of output from a subject (an action, a measurement).

**Build your own**

- [Extend UMI](guides/extend.md): add your own channel, tool or capability.
- [Your own package](guides/your_own_package.md): extend Brain-Score from a package of your own.
- [External libraries](guides/external_libraries.md): run the experiments of your library on every model that fits.

## Understand

- [Core concepts](concepts.md): the words that every other page uses, what each one is responsible for and how they connect, then the other terms, one line each.
- [Lessons](../notebooks/README.md#lessons): one concept per notebook, starting with [your first subject](../notebooks/lessons/01_your_first_subject.ipynb); then the [experiments](../notebooks/README.md#experiments), worked studies that use them.
- [Example scripts](../examples/README.md): scripts that show a tool or test the tools on real models.

## Look up

- [Class map](class_map.md): which class to use and which method to call.
- [Feature status](reference/features.md): what is core, what is advanced, and what is still experimental.
- [Answers](reference/answers.md): each response and its channels, how an answer is given and recorded, and the parts of a model that answer.
- [How a score is made and recorded](reference/scores.md): the steps inside `score`, the memory check, how each metric makes one number, and the record of each score.
- [Activation caching](reference/caching.md): what the activation cache key holds and does not hold, when nothing is stored, its limits, and how to turn it off.
- [Large model downloads](reference/model_downloads.md): the download check of the large checkpoints and how to allow the download.
- [Tools](reference/tools.md): each tool of an experiment and which ones change the model; linear probe, LEACE, contrastive steering, and attribution and activation patching.
- [Rules that the code cites](reference/rules.md): each rule that the linter, an error or a comment names by number, and where it is checked.
- [How code in this package is written](reference/code_style.md): where code goes, how functions, arguments and errors are written, what a change keeps, and the test that keeps each rule.
- [Plugin kinds](guides/extend.md#kinds-of-plugin): every kind of plugin, where it goes and its template, in one table.
