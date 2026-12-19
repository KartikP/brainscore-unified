"""The picture loader of the HuggingFace picture extractors of clip-vit-b-32 and blip2-opt-2.7b."""
from PIL import Image


def hf_image_preprocessing(processor):
    """The preprocessing of a picture extractor: ``_load_preprocess_images`` with the model's image processor."""
    import functools
    from brainscore import rowwise
    return rowwise(functools.partial(_load_preprocess_images, processor=processor))


# The name and the code of this loader are part of the activation cache key of each plugin that uses it: a rename or
# an edit changes those keys. It reads the module global ``Image``, imported above; its bytecode also depends on the
# imports at the top of this module, so import no other name here.
def _load_preprocess_images(image_filepaths, processor):
    """The images at ``image_filepaths`` as RGB, prepared by a HuggingFace image ``processor``."""
    images = []
    for path in image_filepaths:
        with Image.open(path) as img:
            if img.mode != 'RGB':
                img = img.convert('RGB')
            images.append(img.copy())
    processed = processor(images=images, return_tensors='pt')
    return processed['pixel_values'].numpy()
