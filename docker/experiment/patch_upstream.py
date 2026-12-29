"""Copy the upstream code and apply the small changes the experiment needs.

Every change is listed here. Each one must match exactly once, or the script stops.
"""
import shutil
import sys
from pathlib import Path

PATCHES = [
    ("layers/utils.py",
     '    with tf.name_scope(\'summaries\'):\n        mean = tf.reduce_mean(var)\n',
     '    return\n    with tf.name_scope(\'summaries\'):\n        mean = tf.reduce_mean(var)\n',
     "no histograms of every weight at every step (speed only)"),
    ("utils/img_utils.py",
     "    n, h, w = mask.shape\n",
     "    n, h, w = mask.shape\n"
     "    return np.asarray(colours, dtype=np.uint8)[mask]\n",
     "label colours by table lookup instead of a loop over pixels (speed only)"),
    ("layers/convolution.py",
     "(num_filters // 4) if fusion == 'add' else (num_filters - residual.get_shape()[\n"
     "            3].value) // 4\n",
     "num_filters // 4\n",
     "width of the first unit of each stage as in the public ImageNet weights (54/60/120 to 60/120/240)"),
    ("layers/convolution.py",
     "tf.concat([residual_pooled, group_conv1x1], axis=-1)",
     "tf.concat([group_conv1x1, residual_pooled], axis=-1)",
     "channel order of the public ImageNet weights"),
    ("models/fcn8s_2stream_shufflenet_late.py",
     "            self.is_training = tf.placeholder(tf.bool)\n",
     "            self.is_training = tf.placeholder(tf.bool)\n"
     "            self.dec_training = tf.placeholder_with_default(True, [])\n",
     "switch for the decoder batch normalisation; the default is the upstream behaviour"),
]
LATE = "models/fcn8s_2stream_shufflenet_late.py"


def main():
    """patch_upstream.py SRC DST [SPEED_DST]: SPEED_DST gets the networks exactly as upstream."""
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    if len(sys.argv) > 3:
        shutil.copytree(src, Path(sys.argv[3]), ignore=shutil.ignore_patterns(".git", "docker"))
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git", "docker"))
    for name, old, new, why in PATCHES:
        path = dst / name
        text = path.read_text()
        if text.count(old) != 1:
            sys.exit("patch does not match: %s (%s)" % (name, why))
        path.write_text(text.replace(old, new))
        print("patched %s: %s" % (name, why))
    path = dst / LATE
    old = "batchnorm_enabled=self.args.batchnorm_enabled,\n"
    text = path.read_text()
    head, tail = text.split("# Build Decoding part")
    if tail.count(old) != 4:
        sys.exit("decoder patch does not match")
    tail = tail.replace(old, old[:-1] + " is_training=self.dec_training,\n")
    path.write_text(head + "# Build Decoding part" + tail)
    print("patched %s: decoder uses the switch (4 layers)" % LATE)


if __name__ == "__main__":
    main()
