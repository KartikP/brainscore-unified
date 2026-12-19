"""TRIBE v2 on clips, in the environment of the model: ``python predict.py <request.json> <prediction.npy>``.

The request: ``{"clips": [[stimulus_id, path], ...], "checkpoint": ..., "cache": ...}``. Writes the prediction (clips x
20,484, float32, in clip order) and ``prediction.json`` (the versions). Each clip is one timeline with one video event
and no sound or word event, so the model drops its text and sound extractors; its transcription path is never called.
The value of a clip is the mean of the predicted seconds that hold the clip. Imports nothing of Brain-Score.
"""
import json
import sys

VERTICES = 20484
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


def _versions(checkpoint: str) -> dict:
    from importlib import metadata
    versions = {'python': sys.version.split()[0], 'checkpoint': checkpoint}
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
    from tribev2 import TribeModel

    request = json.loads(open(request_path).read())
    clips = [(str(stimulus_id), str(path)) for stimulus_id, path in request['clips']]
    if len({stimulus_id for stimulus_id, _ in clips}) != len(clips):
        raise ValueError('each clip is one timeline: the stimulus identifiers must differ')
    model = TribeModel.from_pretrained(request['checkpoint'], cache_folder=request['cache'],
                                       config_update=request.get('config_update'))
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
        json.dump(dict(_versions(request['checkpoint']), seconds_per_clip=sorted({len(v) for v in seconds.values()})),
                  file)


if __name__ == '__main__':
    main(*sys.argv[1:3])
