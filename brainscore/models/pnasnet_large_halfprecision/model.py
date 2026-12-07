import functools

from brainscore import CompositeSelector

BIBTEX = """@misc{liu2018progressive,
              title={Progressive Neural Architecture Search},
              author={Chenxi Liu and Barret Zoph and Maxim Neumann and Jonathon Shlens and Wei Hua and Li-Jia Li and Li Fei-Fei and Alan Yuille and Jonathan Huang and Kevin Murphy},
              year={2018},
              eprint={1712.00559},
              archivePrefix={arXiv},
              primaryClass={cs.CV}
            }
            """

# The output of each cell: the two stem cells and the twelve cells, first to last.
LAYERS = ['cell_stem_0', 'cell_stem_1'] + [f'cell_{i}' for i in range(12)]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'cell_0',
    'V2': 'cell_4',
    'V4': 'cell_2',
    'IT': 'cell_8',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
# The last layer of the legacy layer list.
BEHAVIORAL_READOUT_LAYER = 'global_pool'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import ssl
    import timm
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    # Half precision (FP16), as in the brainscore_vision plugin; see https://huggingface.co/timm/pnasnet5large.tf_in1k
    # No certificate check for this one download, as in the brainscore_vision plugin.
    checked = ssl._create_default_https_context
    ssl._create_default_https_context = ssl._create_unverified_context
    try:
        model = timm.create_model('pnasnet5large.tf_in1k', pretrained=True).half()
    finally:
        ssl._create_default_https_context = checked
    preprocessing = functools.partial(load_preprocess_images, image_size=331, preprocess_type='inception')
    wrapper = PytorchWrapper(identifier='pnasnet_large_half', model=model, preprocessing=preprocessing, batch_size=8)
    # Each layer has the same values recorded alone or with others: PytorchWrapper runs the network in eval
    # mode with no gradient on every call, and nothing in the network keeps a state between calls.
    wrapper.independent_layers = True
    wrapper.image_size = 331
    return wrapper
