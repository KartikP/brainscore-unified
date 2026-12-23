"""The ``answer`` part of a picture network with its own ImageNet classifier: ``build_imagenet_answer``.

The network's output (the ``logits`` layer of its picture extractor, 1000 ImageNet classes)
answers a choice among labels, as brainscore_vision's ``LabelBehavior`` does for a Brain-Score 2.0
model: for ImageNet synsets (all 1000 or some, in any order), the synset of the largest logit among
them; for other labels, the mean softmax probability of the ImageNet classes of each label
(``LabelToImagenetIndices``, from Geirhos et al. 2021), then the label of the largest mean. The
softmax is shifted by the largest logit (``LabelBehavior`` is not: a logit above 88 in float32, or
above 11 in float16, gives it NaN and the first label); a logit that is not a number is refused.

A registration that wires this part states ``behavior_map={'behavior:choice': 'classifier'}``: the
record's method is then ``classifier`` (rule 4.11), and the part reads no instruction. It also states
``output_inputs={'behavior:choice': {'vision:image'}}``: the part answers only a trial with an image, so a
choice task with no image is N/A before any compute.

Its subject declares the trait ``choice:imagenet_labels`` and not ``choice:any_labels`` (rule 5.10): a
benchmark whose labels are its own choice lists ``choice:any_labels``, so the pair is N/A from the
declarations, before any compute.

Limit: a registration that wires this part gives it every ``behavior:choice``, also in a task with
fitting stimuli: the fitted readout does not answer it. On a benchmark that does not list
``choice:any_labels``, labels with no ImageNet classes fail with ``ExecutionNotFeasibleError``, and labels
that name ImageNet classes are answered by the classifier, not by a fit. ``behavior:probabilities``
stays with the readout.

Limit: the labels are checked at the first answer, not in the session plan: a session that also asks
``behavior:probabilities`` or ``behavior:rt`` for a task with fitting stimuli fits the readout first and
then refuses the labels.
"""
from pathlib import Path
from typing import Callable, List

import numpy as np
from brainscore_core.compatibility import ExecutionNotFeasibleError

__all__ = ['build_imagenet_answer']

_CLASSES = 1000


def _synsets() -> List[str]:
    import brainscore_vision.model_helpers.brain_transformation as transformation
    return (Path(transformation.__file__).parent / 'imagenet_classes.txt').read_text().splitlines()


def build_imagenet_answer(extractor) -> Callable:
    """The ``answer`` part: ``answer(stimulus_row, instruction, label_set) -> label``.

    ``extractor``: the picture extractor of the registration (a ``PytorchWrapper`` of the whole
    network, so that its ``logits`` layer is the classifier output). The labels are checked before
    any forward pass: a label with no ImageNet classes is refused. A network whose output does not
    have 1000 values is refused at its first answer.
    """
    from brainscore_vision.model_helpers.brain_transformation.behavior import LabelToImagenetIndices
    from brainscore.model_helpers.replies import row_parts


    synset_index = {synset: index for index, synset in enumerate(_synsets())}

    def classes_of(label_set: List[str]):
        """``(synset logits, None)`` for labels that are all synsets, else ``(None, classes of each label)``."""
        if all(str(label) in synset_index for label in label_set):
            return [synset_index[str(label)] for label in label_set], None
        classes = []
        for label in label_set:
            try:
                classes.append(LabelToImagenetIndices.label_to_indices(str(label)))
            except AttributeError:
                fault = ('is a synset in a label set with labels that are not synsets'
                         if str(label) in synset_index else 'has no ImageNet classes')
                raise ExecutionNotFeasibleError(
                    f'build_imagenet_answer: the label {str(label)!r} {fault}; the classifier answers a label set of '
                    f'ImageNet synsets only or of LabelToImagenetIndices labels only.',
                    channels={'behavior:choice'}) from None
        return None, classes

    def answer(stimulus_row, instruction, label_set: List[str]) -> str:
        synsets, classes = classes_of(label_set)
        image_column, _ = row_parts(stimulus_row, 'build_imagenet_answer')
        if image_column is None:
            raise ValueError('build_imagenet_answer: the stimulus row has no image.')
        logits = np.asarray(extractor([str(stimulus_row[image_column])], layers=['logits']).values,
                            dtype=np.float32).reshape(1, -1)
        if logits.shape[1] != _CLASSES:
            raise ValueError(f'build_imagenet_answer: the output of {extractor.identifier} has {logits.shape[1]} '
                             f'values, not the {_CLASSES} ImageNet classes; this network has no ImageNet classifier.')
        if not np.isfinite(logits).all():
            raise ValueError(f'build_imagenet_answer: the output of {extractor.identifier} has a value that is not a '
                             'number; no label can be read from it.')
        if synsets is not None:
            return label_set[int(np.argmax(logits[0, synsets]))]
        shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities = shifted / shifted.sum(axis=1, keepdims=True)
        means = [np.mean(np.take(probabilities[0], indices)) for indices in classes]
        return label_set[int(np.argmax(means))]

    return answer
