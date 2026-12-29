"""Five test folds and one pilot fold. A KITTI drive is never split between folds.

Drives 0017 and 0018 of 2011_09_26 show the same crossing (checked with image matches), so they are one group.
Pairs without a public raw drive (58 of 200) are grouped by blocks of consecutive numbers.
"""
import argparse
import json
from pathlib import Path

SAME_PLACE = {"2011_09_26_drive_0018_sync": "2011_09_26_drive_0017_sync"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, required=True, help="devkit/mapping/train_mapping.txt")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    groups, order, last, blocks = {}, [], None, 0
    for idx, line in enumerate(args.mapping.read_text().splitlines()):
        words = line.split()
        drive = words[1] if words else None
        if drive is None:
            if last != "none":
                blocks += 1
            key = "unmapped_%d" % blocks
        else:
            key = SAME_PLACE.get(drive, drive)
        last = "none" if drive is None else drive
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(idx)
    names = ["0", "1", "2", "3", "4", "pilot"]
    folds = {n: [] for n in names}
    for key in sorted(order, key=lambda k: (-len(groups[k]), k)):
        target = min(names, key=lambda n: (len(folds[n]), names.index(n)))
        folds[target] += groups[key]
    out = dict(num_images=sum(len(g) for g in groups.values()), groups=groups,
               test={n: sorted(v) for n, v in folds.items()})
    args.out.write_text(json.dumps(out))
    print(len(groups), "groups;", {n: len(v) for n, v in folds.items()})


if __name__ == "__main__":
    main()
