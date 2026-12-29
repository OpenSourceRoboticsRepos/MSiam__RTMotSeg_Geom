"""Forward time, parameters and FLOPs of the upstream networks at 384x1248, batch 1.

One child process per measurement, in alternating order. Random weights: the time does not depend on
them. Run with the unpatched copy: --code /opt/rtmotseg_asis
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

NETS = {
    "two_shufflenet_late": ("FCN8s2StreamShuffleNetLate", "fcn8s_2stream_shufflenet_train.yaml"),
    "two_shufflenet_early": ("FCN8s2StreamShuffleNetEarly", "fcn8s_2stream_shufflenet_train.yaml"),
    "one_shufflenet": ("FCN8sShuffleNet", "fcn8s_shufflenet_train.yaml"),
    "two_mobilenet": ("FCN8s2StreamMobileNet", "fcn8s_2stream_mobilenet_train.yaml"),
    "two_vgg16": ("FCN8s2Stream", "fcn8s_2stream_vgg16_train.yaml"),
}


def child(args):
    sys.path[:0] = [str(Path(__file__).resolve().parent), args.code]
    import tf1_shim
    tf1_shim.install()
    import numpy as np
    import tensorflow as tf
    import models
    import yaml

    height, width = args.size
    name, cfg_name = NETS[args.net]
    cfg = argparse.Namespace(**yaml.safe_load(
        (Path(args.code) / "config/experiments_config" / cfg_name).read_text()))
    rng = np.random.RandomState(0)
    with tempfile.TemporaryDirectory() as tmp:
        np.save(tmp + "/weights.npy", np.ones(2))
        np.save(tmp + "/mean.npy", np.full(3, 90.0))
        np.save(tmp + "/flo_mean.npy", np.full(3, 200.0))
        cfg.__dict__.update(data_dir=tmp + "/", img_height=height, img_width=width, batch_size=1,
                            data_mode="test", weight_decay=5e-4)
        if args.net == "two_vgg16":
            shapes, last = {}, 3
            for block, (num, depth) in enumerate(((2, 64), (2, 128), (3, 256), (3, 512), (3, 512)), 1):
                for i in range(1, num + 1):
                    shapes["conv%d_%d" % (block, i)] = (3, 3, last, depth)
                    last = depth
            shapes.update(fc6=(25088, 4096), fc7=(4096, 4096), fc8=(4096, 1000))
            weights = {k: [rng.normal(0, 0.01, s).astype(np.float32), np.zeros(s[-1], np.float32)]
                       for k, s in shapes.items()}
            np.save(tmp + "/vgg16.npy", weights)
            cfg.pretrained_path = tmp + "/vgg16.npy"
        with tf.variable_scope("network"):
            model = getattr(models, name)(cfg)
            model.build()
    params = int(sum(np.prod(v.shape.as_list()) for v in tf.trainable_variables()))
    scope = tf.profiler.ProfileOptionBuilder.float_operation()
    scope["output"] = "none"
    keep = tf.graph_util.extract_sub_graph(tf.get_default_graph().as_graph_def(), [model.out_argmax.op.name])
    with tf.Graph().as_default() as graph:
        tf.import_graph_def(keep, name="")
        flops = tf.profiler.profile(graph, options=scope).total_float_ops
    config = tf.ConfigProto(gpu_options=tf.GPUOptions(allow_growth=True))
    if args.cpu:
        config = tf.ConfigProto(device_count={"GPU": 0}, intra_op_parallelism_threads=args.cpu,
                                inter_op_parallelism_threads=1)
    sess = tf.Session(config=config)
    sess.run(tf.global_variables_initializer())
    feed = {model.x_pl: rng.randint(0, 255, (1, height, width, 3)).astype(np.float32),
            model.is_training: False}
    if hasattr(model, "flo_pl"):
        feed[model.flo_pl] = rng.randint(0, 255, (1, height, width, 3)).astype(np.float32)
    times = []
    for _ in range(args.warmup + args.frames):
        start = time.perf_counter()
        sess.run(model.out_argmax, feed)
        times.append((time.perf_counter() - start) * 1000)
    times = np.array(times[args.warmup:])
    info = dict(net=args.net, params=params, flops=int(flops), median_ms=float(np.median(times)),
                mean_ms=float(times.mean()), p90_ms=float(np.percentile(times, 90)), frames=args.frames)
    Path(args.result).write_text(json.dumps(info))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", default=os.getcwd())
    parser.add_argument("--nets", default="two_shufflenet_late,two_vgg16")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--size", type=int, nargs=2, default=(384, 1248))
    parser.add_argument("--cpu", type=int, default=0, help="number of CPU threads; 0 uses the GPU")
    parser.add_argument("--result", required=True)
    parser.add_argument("--net")
    args = parser.parse_args()
    if args.net:
        child(args)
        return
    nets, rows = args.nets.split(","), []
    for rnd in range(args.rounds):
        for net in (nets if rnd % 2 == 0 else nets[::-1]):
            with tempfile.TemporaryDirectory() as tmp:
                cmd = [sys.executable, __file__, "--net", net, "--result", tmp + "/r.json"]
                for key in ("code", "frames", "warmup", "cpu"):
                    cmd += ["--" + key, str(getattr(args, key))]
                cmd += ["--size"] + [str(s) for s in args.size]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
                rows.append(dict(json.loads(Path(tmp + "/r.json").read_text()), round=rnd))
            print("%(round)d %(net)-22s params %(params)d flops %(flops)d median %(median_ms).2f ms "
                  "p90 %(p90_ms).2f ms" % rows[-1], flush=True)
    Path(args.result).write_text(json.dumps(rows, indent=1))
    print("SPEED_DONE")


if __name__ == "__main__":
    main()
