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
# Limit: the network's ImageNet classifier is not wired, so a choice without fitting stimuli (an ImageNet label
# task) is not applicable; legacy/pnasnet_large_halfPrecision answers it.
# The last layer of the legacy layer list.
BEHAVIORAL_READOUT_LAYER = 'global_pool'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file when brainscore is imported.
    import ssl
    import timm
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    ssl._create_default_https_context = ssl._create_unverified_context
    # Half precision (FP16), as in the brainscore_vision plugin; see https://huggingface.co/timm/pnasnet5large.tf_in1k
    model = timm.create_model('pnasnet5large.tf_in1k', pretrained=True).half()
    preprocessing = functools.partial(load_preprocess_images, image_size=331, preprocess_type='inception')
    wrapper = PytorchWrapper(identifier='pnasnet_large_half', model=model, preprocessing=preprocessing, batch_size=8)
    wrapper.image_size = 331
    return wrapper
