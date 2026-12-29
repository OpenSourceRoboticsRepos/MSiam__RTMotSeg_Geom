"""Let the TensorFlow 1.3 code run on TensorFlow 2.13. Call install() before the upstream imports."""
import functools
import sys
import types

import numpy as np
import scipy
import tensorflow.compat.v1 as tf1
from PIL import Image

tf1.disable_v2_behavior()


def _xavier_initializer(uniform=True, seed=None):
    return tf1.variance_scaling_initializer(
        scale=1.0, mode="fan_avg",
        distribution="uniform" if uniform else "truncated_normal", seed=seed)


def _imresize(arr, size, interp="bilinear", mode=None):
    """scipy.misc.imresize for uint8 arrays (it was removed in SciPy 1.3)."""
    kind = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR}[interp]
    img = Image.fromarray(np.asarray(arr, dtype=np.uint8), mode)
    return np.asarray(img.resize((size[1], size[0]), kind))


def install():
    # load Keras (tf.layers) before the module "tensorflow" is replaced below
    assert callable(tf1.layers.batch_normalization) and callable(tf1.layers.conv2d)
    contrib = types.ModuleType("tensorflow.contrib")
    contrib.layers = types.SimpleNamespace(xavier_initializer=_xavier_initializer)
    tf1.contrib = contrib
    sys.modules["tensorflow"] = tf1
    sys.modules["tensorflow.data"] = tf1.data
    misc = types.ModuleType("scipy.misc")
    misc.imresize = _imresize
    scipy.misc = misc
    sys.modules["scipy.misc"] = misc
    np.load = functools.partial(np.load, allow_pickle=True)
