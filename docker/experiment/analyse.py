"""Scores of the finished runs: IoU of the moving class over all test images, paired differences."""
import argparse
import json
from pathlib import Path

import numpy as np

PAIRS = [("two_plain", "rgb"), ("two_comp", "two_plain"), ("two_comp", "rgb"), ("two_plain", "flow_plain"),
         ("flow_comp", "flow_plain"), ("two_comp", "flow_comp")]


def counts(pred, label):
    """Per image: true positives, false positives, false negatives, pixels."""
    axes = (1, 2)
    return np.stack([(pred & label).sum(axes), (pred & ~label).sum(axes), (~pred & label).sum(axes),
                     np.full(len(pred), pred[0].size)], axis=1).astype(np.float64)


def scores(table):
    tp, fp, fn, num = table.sum(axis=0)
    tn = num - tp - fp - fn
    moving = tp / max(tp + fp + fn, 1)
    return dict(iou=moving, miou=(moving + tn / (tn + fp + fn)) / 2, precision=tp / max(tp + fp, 1),
                recall=tp / max(tp + fn, 1))


def baselines(data, folds, label):
    """No network. Thresholds are chosen on the training images of each fold."""
    flows = {}
    for name in ("plain", "comp"):
        flows[name] = np.load(data / ("length_" + name + ".npy"), mmap_mode="r")
    out = {k: np.zeros((len(label), 4)) for k in ("nothing moves", "all moves", "position prior",
                                                  "threshold on plain flow", "threshold on compensated flow")}
    grid = np.array([1, 2, 3, 5, 8, 12, 20, 30, 50, 80])
    table = {n: np.stack([np.concatenate([counts(np.asarray(f[i:i + 1]) > t, label[i:i + 1])
                                          for i in range(len(label))]) for t in grid]) for n, f in flows.items()}
    for fold, test in folds["test"].items():
        if fold == "pilot":
            continue
        test = np.array(test)
        train = np.setdiff1d(np.arange(len(label)), test)
        out["nothing moves"][test] = counts(np.zeros_like(label[test]), label[test])
        out["all moves"][test] = counts(np.ones_like(label[test]), label[test])
        prior = label[train].mean(axis=0)
        levels = np.linspace(0.02, 0.5, 25)
        best = max(levels, key=lambda t: scores(counts(np.repeat((prior > t)[None], len(train), 0),
                                                       label[train]))["iou"])
        out["position prior"][test] = counts(np.repeat((prior > best)[None], len(test), 0), label[test])
        for name, key in (("plain", "threshold on plain flow"), ("comp", "threshold on compensated flow")):
            pick = int(np.argmax([scores(table[name][k][train])["iou"] for k in range(len(grid))]))
            out[key][test] = table[name][pick][test]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    folds = json.loads(args.folds.read_text())
    label = np.load(args.data / "Y.npy") > 0
    names = [f for f in folds["test"] if f != "pilot"]
    used = np.sort(np.concatenate([folds["test"][f] for f in names]))
    group = np.empty(len(label), dtype=object)
    for key, members in folds["groups"].items():
        group[members] = key
    result, tables = {}, {}
    for path in sorted(args.runs.glob("*.json")):
        info = json.loads(path.read_text())
        if info["fold"] not in names:
            continue
        seed = info["seed"] // 1000
        raw = np.load(path.with_suffix(".npz"))
        test = raw["test"]
        for mode in raw.files:
            if mode == "test":
                continue
            shape = (len(test),) + label.shape[1:]
            pred = np.unpackbits(raw[mode])[:np.prod(shape)].reshape(shape).astype(bool)
            tab = tables.setdefault((info["variant"], mode, seed), np.full((len(label), 4), np.nan))
            tab[test] = counts(pred, label[test])
            if mode == "shipped":
                own = scores(tab[test])["iou"]
                assert abs(own - info["upstream_iou"][1]) < 2e-3, (path, own, info["upstream_iou"])
    print("independent IoU equals the upstream Metrics class (within 0.002) for every run")
    done = {k: v for k, v in tables.items() if not np.isnan(v[used]).any()}
    print("complete sets:", sorted("%s/%s/seed%d" % k for k in done))
    for (var, mode, seed), tab in sorted(done.items()):
        entry = scores(tab[used])
        entry["folds"] = [scores(tab[folds["test"][f]])["iou"] for f in names]
        result["%s/%s/seed%d" % (var, mode, seed)] = entry
    base = baselines(args.data, folds, label)
    for key, tab in base.items():
        entry = scores(tab[used])
        entry["folds"] = [scores(tab[folds["test"][f]])["iou"] for f in names]
        result["baseline/" + key] = entry
    for key, val in result.items():
        print("%-42s IoU %.3f mIoU %.3f P %.3f R %.3f folds %s" % (
            key, val["iou"], val["miou"], val["precision"], val["recall"],
            " ".join("%.3f" % v for v in val["folds"])))
    # paired differences: seeds pooled, 10000 resamples of whole drives
    rng = np.random.default_rng(0)
    keys = sorted({group[i] for i in used})
    member = np.array([[group[i] == k for i in used] for k in keys], dtype=np.float64)
    draws = np.stack([np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys))
                      for _ in range(10000)]).astype(np.float64)
    diffs = {}
    for mode in ("shipped", "moving_avg"):
        for one, two in PAIRS:
            def pooled(var):
                use = mode if (var, mode, 0) in done else "shipped"
                return {s: t for (v, m, s), t in done.items() if v == var and m == use}
            first, second = pooled(one), pooled(two)
            seeds = sorted(set(first) & set(second))
            if not seeds:
                continue
            sums = [member @ np.sum([t[s][used] for s in seeds], axis=0) for t in (first, second)]
            boot = []
            for total in sums:
                tot = draws @ total
                boot.append(tot[:, 0] / tot[:, :3].sum(axis=1))
            gap = boot[0] - boot[1]
            per = [scores(np.sum([first[s][folds["test"][f]] for s in seeds], axis=0))["iou"]
                   - scores(np.sum([second[s][folds["test"][f]] for s in seeds], axis=0))["iou"] for f in names]
            point = [scores(np.sum([t[s][used] for s in seeds], axis=0))["iou"] for t in (first, second)]
            entry = dict(seeds=seeds, difference=point[0] - point[1], ci95=np.percentile(gap, [2.5, 97.5]).tolist(),
                         folds=per)
            diffs["%s - %s (%s)" % (one, two, mode)] = entry
            print("%-38s %+.3f [%+.3f, %+.3f] folds %s seeds %s" % (
                "%s - %s (%s)" % (one, two, mode), entry["difference"], *entry["ci95"],
                " ".join("%+.3f" % p for p in per), seeds))
    args.out.write_text(json.dumps(dict(scores=result, differences=diffs), indent=1))
    print("ANALYSIS_DONE")


if __name__ == "__main__":
    main()
