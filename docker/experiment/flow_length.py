"""Flow lengths at network resolution, for the threshold baselines."""
import sys
from pathlib import Path

import cv2
import numpy as np


def main():
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    files = sorted(raw.glob("*.npz"))
    for name, key in (("plain", "flow"), ("comp", "comp")):
        full = np.stack([cv2.resize(np.hypot(*np.load(f)[key].astype(np.float32)), (1248, 384),
                                    interpolation=cv2.INTER_NEAREST) for f in files])
        np.save(out / ("length_" + name + ".npy"), full.astype(np.float16))
    print("LENGTH_DONE", len(files))


if __name__ == "__main__":
    main()
