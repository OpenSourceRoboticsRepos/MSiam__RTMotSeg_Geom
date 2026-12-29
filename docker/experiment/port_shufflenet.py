"""Convert public ImageNet weights of ShuffleNet (1x, 3 groups) to the pickle that upstream loads.

Source: package pytorchcv (MIT), model shufflenet_g3_w1. The upstream network subtracts a mean and
divides by 255 only, so the ImageNet standard deviation is folded into the first layer.
"""
import argparse
import pickle

import numpy as np
from pytorchcv.model_provider import get_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="download folder")
    parser.add_argument("--out", required=True)
    parser.add_argument("--check", help="npz with test images: also write the outputs of this network")
    args = parser.parse_args()
    net = get_model("shufflenet_g3_w1", pretrained=True, root=args.root).eval()
    sd = {k: v.numpy() for k, v in net.state_dict().items()}
    out = {}

    def norm(key, name):
        for src, dst in (("weight", "gamma"), ("bias", "beta"), ("running_mean", "moving_mean"),
                         ("running_var", "moving_variance")):
            out["%s/batch_normalization/%s" % (name, dst)] = sd["%s.%s" % (key, src)]

    def conv(key, name, groups=1):
        weights = sd[key + ".weight"].transpose(2, 3, 1, 0)
        if groups == 1:
            out[name + "/weights"] = weights
            return
        for i, part in enumerate(np.split(weights, groups, axis=3)):
            out["%s/%s_%d/weights" % (name, name.split("/")[-1], i)] = part

    root = "shufflenet_encoder/"
    conv("features.init_block.conv", root + "conv1")
    out[root + "conv1/weights"] = out[root + "conv1/weights"] / np.array(
        [0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3, 1)
    norm("features.init_block.bn", root + "conv1")
    for stage, units in ((1, 4), (2, 8), (3, 4)):
        for unit in range(units):
            key = "features.stage%d.unit%d." % (stage, unit + 1)
            name = root + "stage%d_%d/" % (stage + 1, unit)
            first = name + ("bottleneck" if stage == 1 and unit == 0 else "Gbottleneck")
            conv(key + "compress_conv1", first, 1 if first.endswith("/bottleneck") else 3)
            norm(key + "compress_bn1", first)
            out[name + "depthwise/weights"] = sd[key + "dw_conv2.weight"].transpose(2, 3, 0, 1)
            norm(key + "dw_bn2", name + "depthwise")
            conv(key + "expand_conv3", name + "Gconv1x1", 3)
            norm(key + "expand_bn3", name + "Gconv1x1")
    # upstream does not shuffle the channels after the first bottleneck, so its outputs are reordered
    first = root + "stage2_0/bottleneck/"
    width = out[first + "weights"].shape[3]
    order = np.arange(width).reshape(3, width // 3).T.ravel()
    for name in list(out):
        if name.startswith(first):
            out[name] = out[name][..., order]
    with open(args.out, "wb") as f:
        pickle.dump(out, f, protocol=2)
    print("wrote %d arrays, %d values" % (len(out), sum(v.size for v in out.values())))
    if args.check:
        import torch
        img = np.load(args.check)["images"].astype(np.float32)
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        ten = torch.from_numpy(((img / 255 - mean) / std).transpose(0, 3, 1, 2))
        with torch.no_grad():
            feat = net.features[:4](ten).numpy().transpose(0, 2, 3, 1)
        np.savez(args.check.replace(".npz", "_torch.npz"), feat=feat,
                 fc=sd["output.weight"], fcb=sd["output.bias"])


if __name__ == "__main__":
    main()
