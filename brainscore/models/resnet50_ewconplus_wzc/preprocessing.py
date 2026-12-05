"""The image preparation of the brainscore_vision plugin: resize to a square, no crop, no normalization.

Only get_model() imports this file.
"""
import numpy as np
import torchvision.transforms as transforms
from PIL import Image


def load_preprocess_images_change(image_filepaths, image_size, **kwargs):
    images = [load_image(image_filepath) for image_filepath in image_filepaths]
    images = preprocess_images_change(images, image_size=image_size, **kwargs)
    return images


def load_image(image_filepath):
    with Image.open(image_filepath) as pil_image:
        if 'L' not in pil_image.mode.upper() and 'A' not in pil_image.mode.upper() \
                and 'P' not in pil_image.mode.upper():  # not binary and not alpha and not palletized
            # work around to https://github.com/python-pillow/Pillow/issues/1144,
            # see https://stackoverflow.com/a/30376272/2225200
            return pil_image.copy()
        else:  # make sure potential binary images are in RGB
            rgb_image = Image.new("RGB", pil_image.size)
            rgb_image.paste(pil_image)
            return rgb_image


def preprocess_images_change(images, image_size, **kwargs):
    preprocess = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        lambda img: img.unsqueeze(0)
    ])
    images = [preprocess(image) for image in images]
    images = np.concatenate(images)
    return images
