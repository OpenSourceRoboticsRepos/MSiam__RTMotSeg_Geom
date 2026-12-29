"""Train one network with the upstream trainer and predict its test images.

Example: run_one.py --data /work/npy --folds /work/folds.json --variant two_comp --fold 0 --seed 0 \
                    --out /work/runs
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), os.getcwd()]
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
os.environ.setdefault("TF_XLA_FLAGS", "--tf_xla_auto_jit=2")  # faster, and batch 8 then fits in 16 GB
import tf1_shim  # noqa: E402

tf1_shim.install()

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

# name: (upstream model class, trainer class, first input, flow input, config)
VARIANTS = {
    "rgb": ("FCN8sShuffleNet", "Train", "X", None, "fcn8s_shufflenet_train.yaml"),
    "flow_plain": ("FCN8sShuffleNet", "Train", "plain", None, "fcn8s_shufflenet_train.yaml"),
    "flow_comp": ("FCN8sShuffleNet", "Train", "comp", None, "fcn8s_shufflenet_train.yaml"),
    "two_plain": ("FCN8s2StreamShuffleNetLate", "Train2Stream", "X", "plain",
                  "fcn8s_2stream_shufflenet_train.yaml"),
    "two_comp": ("FCN8s2StreamShuffleNetLate", "Train2Stream", "X", "comp",
                 "fcn8s_2stream_shufflenet_train.yaml"),
}


def write_fold(args, first, flow, folder):
    """Same files as upstream data/preprocess_npy.py writes, for the training images of the fold."""
    folds = json.loads(Path(args.folds).read_text())
    test = np.array(folds["test"][str(args.fold)])
    train = np.setdiff1d(np.arange(folds["num_images"]), test)
    label = np.load(Path(args.data) / "Y.npy", mmap_mode="r")
    folder.mkdir(parents=True)
    names = [("X", "mean", first)] + ([("Flo", "flo_mean", flow)] if flow else [])
    for name, mean, src in names:
        arr = np.load(Path(args.data) / (src + ".npy"), mmap_mode="r")
        sel = np.asarray(arr[train])
        np.save(folder / (name + "_train.npy"), sel)
        # upstream wants a validation set while training: the first batch of training images
        np.save(folder / (name + "_val.npy"), sel[:8])
        np.save(folder / (mean + ".npy"), sel.mean(axis=0))
    sel = np.asarray(label[train])
    np.save(folder / "Y_train.npy", sel)
    np.save(folder / "Y_val.npy", sel[:8])
    freq = np.array([(sel == c).mean() for c in range(2)])
    np.save(folder / "weights.npy", 1 / np.log(1.02 + freq))
    return train, test


def build(args, cfg, model_name, trainer_name, mode, batch):
    import models
    import train
    tf.reset_default_graph()
    tf.set_random_seed(args.seed)
    cfg.batch_size = batch
    cfg.mode = mode
    cfg.data_mode = "experiment" if mode == "train" else "test"
    sess = tf.Session(config=tf.ConfigProto(gpu_options=tf.GPUOptions(allow_growth=True),
                                            allow_soft_placement=True))
    with sess.as_default(), tf.variable_scope("network"):
        model = getattr(models, model_name)(cfg)
        model.build()
        if mode == "train":  # a picture that upstream computes once per epoch and does not store
            model.segmented_summary = tf.constant(0)
    trainer = getattr(train, trainer_name)(cfg, sess, model if mode == "train" else None, model)
    return sess, model, trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--folds", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--init", default="/work/weights/shufflenet_imagenet.pkl", help="'none' for random")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    from config.config import parse_config
    from utils.dirs import create_exp_dirs

    model_name, trainer_name, first, flow, yaml_name = VARIANTS[args.variant]
    run = "%s%s_f%s_s%d" % (args.tag, args.variant, args.fold, args.seed)
    for top in ("data", "experiments", "out"):
        shutil.rmtree(Path(top) / run, ignore_errors=True)
    begin = time.time()
    sys.argv = ["main.py", "--load_config=" + yaml_name, "train", trainer_name, model_name,
                "--data_dir=" + run, "--exp_dir=" + run, "--out_dir=" + run,
                "--img_height=384", "--img_width=1248", "--batch_size=8",
                "--num_epochs=%d" % args.epochs, "--save_every=1000000", "--test_every=1000000"]
    cfg = create_exp_dirs(parse_config())
    train_idx, test_idx = write_fold(args, first, flow, Path("data") / run)
    seed = 1000 * args.seed + int(args.fold == "pilot") * 100 + (int(args.fold) if args.fold.isdigit() else 0)
    args.seed = seed
    if args.init != "none":
        cfg.pretrained_path = os.path.relpath(args.init)
    else:
        shutil.rmtree("pretrained_weights/empty.pkl", ignore_errors=True)
        import pickle
        with open("pretrained_weights/empty.pkl", "wb") as f:
            pickle.dump({}, f)
        cfg.pretrained_path = "pretrained_weights/empty.pkl"

    np.random.seed(seed)
    sess, model, trainer = build(args, cfg, model_name, trainer_name, "train", 8)
    start = time.time()
    trainer.train()
    train_seconds = time.time() - start
    steps = int(model.global_step_tensor.eval(sess))
    params = int(sum(np.prod(v.shape.as_list()) for v in tf.trainable_variables()))
    trainer.save_best_model()
    sess.close()

    np.save(Path("data") / run / "Y_val.npy", np.load(Path(args.data) / "Y.npy", mmap_mode="r")[test_idx])
    np.save(Path("data") / run / "X_val.npy",
            np.load(Path(args.data) / (first + ".npy"), mmap_mode="r")[test_idx])
    if flow:
        np.save(Path("data") / run / "Flo_val.npy",
                np.load(Path(args.data) / (flow + ".npy"), mmap_mode="r")[test_idx])
    sess, model, trainer = build(args, cfg, model_name, trainer_name, "test", 1)
    trainer.test()  # upstream test: loads the saved weights and prints its own IoU
    upstream = [float(v) for v in trainer.metrics.iou]
    conf = trainer.metrics.conf_mat.tolist()
    data = trainer.test_data

    def predict(shift=0, **extra):
        out = []
        num = len(test_idx)
        for i in range(num):
            feed = {model.x_pl: data["X"][i:i + 1], model.is_training: False}
            if flow:
                j = (i + shift) % num
                feed[model.flo_pl] = data["Flo"][j:j + 1]
            feed.update({getattr(model, k): v for k, v in extra.items()})
            out.append(sess.run(model.out_argmax, feed)[0].astype(bool))
        return np.packbits(np.array(out))

    preds = {"shipped": predict()}
    if flow:
        preds["moving_avg"] = predict(dec_training=False)
        preds["other_flow"] = predict(shift=len(test_idx) // 2)
    sess.close()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / (run + ".npz"), test=test_idx, **preds)
    report = json.loads((Path("out") / run / "report_train.json").read_text())
    info = dict(run=run, variant=args.variant, fold=args.fold, seed=seed, epochs=args.epochs, steps=steps,
                params=params, train_images=len(train_idx), test_images=len(test_idx),
                train_seconds=round(train_seconds, 1), total_seconds=round(time.time() - begin, 1),
                upstream_iou=upstream, upstream_conf=conf, train_loss=report["train-loss"])
    (out / (run + ".json")).write_text(json.dumps(info))
    for top in ("data", "experiments", "out"):
        shutil.rmtree(Path(top) / run, ignore_errors=True)
    print("RUN_OK", run, "steps", steps, "train_s", info["train_seconds"], flush=True)


if __name__ == "__main__":
    main()
