"""The ``answer`` part of a picture network with its own ImageNet classifier: ``imagenet_answer``.

The network's output (the ``logits`` layer of its picture extractor, 1000 ImageNet classes)
answers a choice among labels, as brainscore_vision's ``LabelBehavior`` does for a Brain-Score 2.0
model: for the 1000 ImageNet synsets, the synset of the largest logit; for other labels, the mean
softmax probability of the ImageNet classes of each label (``LabelToImagenetIndices``, from
Geirhos et al. 2021), then the label of the largest mean.
"""
from pathlib import Path
from typing import Callable, List

import numpy as np

_CLASSES = 1000


def _synsets() -> List[str]:
    import brainscore_vision.model_helpers.brain_transformation as transformation
    return (Path(transformation.__file__).parent / 'imagenet_classes.txt').read_text().splitlines()


def imagenet_answer(extractor) -> Callable:
    """The ``answer`` part: ``answer(stimulus_row, instruction, label_set) -> label``.

    ``extractor``: the picture extractor of the registration (a ``PytorchWrapper`` of the whole
    network, so that its ``logits`` layer is the classifier output). The labels are checked before
    any forward pass: a label with no ImageNet classes is refused. A network whose output does not
    have 1000 values is refused at its first answer.
    """
    from brainscore_vision.model_helpers.brain_transformation.behavior import LabelToImagenetIndices
    from brainscore.model_helpers.api_behavioral import row_parts

    synsets = _synsets()

    def classes_of(label_set: List[str]):
        """The ImageNet classes of each label; ``None`` for the 1000 synsets themselves."""
        if list(label_set) == synsets:
            return None
        classes = []
        for label in label_set:
            try:
                classes.append(LabelToImagenetIndices.label_to_indices(str(label)))
            except AttributeError:
                raise ValueError(f'imagenet_answer: the label {label!r} has no ImageNet classes; the classifier '
                                 f'answers the 1000 ImageNet synsets or the labels of LabelToImagenetIndices.') from None
        return classes

    def answer(stimulus_row, instruction, label_set: List[str]) -> str:
        classes = classes_of(label_set)
        image_column, _ = row_parts(stimulus_row, 'imagenet_answer')
        if image_column is None:
            raise ValueError('imagenet_answer: the stimulus row has no image.')
        logits = np.asarray(extractor([str(stimulus_row[image_column])], layers=['logits']).values,
                            dtype=np.float32).reshape(1, -1)
        if logits.shape[1] != _CLASSES:
            raise ValueError(f'imagenet_answer: the output of {extractor.identifier} has {logits.shape[1]} values, '
                             f'not the {_CLASSES} ImageNet classes; this network has no ImageNet classifier.')
        if classes is None:
            return label_set[int(logits[0].argmax())]
        probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)    # as LabelBehavior
        means = [np.mean(np.take(probabilities[0], indices)) for indices in classes]
        return label_set[int(np.argmax(means))]

    return answer
