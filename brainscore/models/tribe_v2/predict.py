"""TRIBE v2 on clips, in the environment of the model: ``python predict.py <request.json> <prediction.npy>``.

The request: ``{"clips": [[stimulus_id, path], ...], "checkpoint": ..., "revision": ..., "cache": ...}``. Downloads the
configuration and the checkpoint file at the full commit ``revision`` and loads the model from that local folder. Writes
the prediction (clips x 20,484, float32, in clip order) and ``prediction.json`` (the versions and the revision). Each
clip is one timeline with one video event
and no sound or word event, so the model drops its text and sound extractors; its transcription path is never called.
The value of a clip is the mean of the predicted seconds that hold the clip. Imports nothing of Brain-Score.
"""
import json
import re
import sys

VERTICES = 20484
CHECKPOINT_FILES = ('config.yaml', 'best.ckpt')     # the configuration and the weights, as the model reads its folder
_PACKAGES = ('tribev2', 'neuralset', 'neuraltrain', 'exca', 'torch', 'numpy', 'transformers')


def _timeline(segment) -> str:
    """The timeline (the clip) of one predicted segment."""
    timeline = getattr(segment, 'timeline', None)
    if isinstance(timeline, str):
        return timeline
    events = segment.ns_events
    names = (set(events['timeline']) if hasattr(events, 'columns') else
             {getattr(event, 'timeline', None) for event in events})
    names.discard(None)
    if len(names) != 1:
        raise ValueError(f'a segment of the prediction holds the timelines {sorted(map(str, names))}; one expected')
    return str(names.pop())


def _load(request: dict):
    """The model from a local folder of the checkpoint files at the revision of the request; never the Hub id."""
    from huggingface_hub import snapshot_download
    from tribev2 import TribeModel
    revision = request.get('revision')
    if not isinstance(revision, str) or not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError(f'the request must name the full commit of the checkpoint (40 hexadecimal digits) as '
                         f'"revision", not {revision!r}: a branch or no revision loads what the Hub serves at the time')
    folder = snapshot_download(request['checkpoint'], revision=revision, allow_patterns=list(CHECKPOINT_FILES),
                               cache_dir=request['cache'])
    return TribeModel.from_pretrained(folder, checkpoint_name=CHECKPOINT_FILES[1], cache_folder=request['cache'],
                                      config_update=request.get('config_update'))


def _versions(checkpoint: str, revision: str) -> dict:
    from importlib import metadata
    versions = {'python': sys.version.split()[0], 'checkpoint': checkpoint, 'revision': revision}
    for package in _PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = 'not installed'
    try:        # the commit of a package installed from git (PEP 610)
        direct = json.loads(metadata.distribution('tribev2').read_text('direct_url.json') or '{}')
        versions['tribev2_commit'] = direct.get('vcs_info', {}).get('commit_id', 'not stated')
    except metadata.PackageNotFoundError:
        pass
    return versions


def main(request_path: str, output_path: str) -> None:
    import numpy as np
    import pandas as pd

    request = json.loads(open(request_path).read())
    clips = [(str(stimulus_id), str(path)) for stimulus_id, path in request['clips']]
    if len({stimulus_id for stimulus_id, _ in clips}) != len(clips):
        raise ValueError('each clip is one timeline: the stimulus identifiers must differ')
    model = _load(request)
    events = pd.DataFrame([{'type': 'Video', 'filepath': path, 'start': 0.0, 'timeline': stimulus_id,
                            'subject': 'default'} for stimulus_id, path in clips])
    predictions, segments = model.predict(events, verbose=False)
    seconds = {}
    for values, segment in zip(predictions, segments):
        seconds.setdefault(_timeline(segment), []).append(np.asarray(values, dtype=np.float64))
    missing = [stimulus_id for stimulus_id, _ in clips if stimulus_id not in seconds]
    if missing:
        raise ValueError(f'the model gave no second for {len(missing)} clips (for example {missing[0]})')
    values = np.stack([np.mean(seconds[stimulus_id], axis=0) for stimulus_id, _ in clips]).astype(np.float32)
    if values.shape[1] != VERTICES or not np.isfinite(values).all():
        raise ValueError(f'the prediction has the shape {values.shape} or a value that is not a number')
    np.save(output_path, values)
    with open(output_path.rsplit('.', 1)[0] + '.json', 'w') as file:      # prediction.npy -> prediction.json
        json.dump(dict(_versions(request['checkpoint'], request['revision']),
                       seconds_per_clip=sorted({len(v) for v in seconds.values()})), file)


if __name__ == '__main__':
    main(*sys.argv[1:3])
