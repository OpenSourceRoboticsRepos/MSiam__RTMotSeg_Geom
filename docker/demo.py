"""CPU demo: trains and tests the two-stream network with the upstream main.py on drawn scenes.

Each synthetic pair shows a panning background with drawn cars. About half of the cars move on their
own. Optical flow is estimated from the two images (OpenCV, Farneback). FCN8s2StreamShuffleNetLate is
trained from random weights and tested on new scenes.
PASS: the training loss falls to less than half, and the IoU of the moving cars on new scenes is higher
than that of the trivial answer "everything moves". This checks the pipeline, not the method: after
this short training the network does not yet use the flow (see the line "flow of another scene").
"""
import os
import pickle
import re
import subprocess
import sys

import cv2
import numpy as np

HEIGHT, WIDTH = 96, 160
EPOCHS = int(os.environ.get("DEMO_EPOCHS", "14"))
TRAIN, HELD = int(os.environ.get("DEMO_IMAGES", "240")), 32


def texture(rng, height, width, low, high, grain):
    small = rng.uniform(low, high, (height // grain + 2, width // grain + 2, 3)).astype(np.float32)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)


def draw_car(rng, canvas, corner, car):
    row, col = corner
    height, width = car.shape[:2]
    canvas[row:row + height, col:col + width] = car


def scene(rng):
    pad = 24
    background = texture(rng, HEIGHT + 2 * pad, WIDTH + 2 * pad, 40, 200, 5)
    pan = rng.randint(-6, 7, 2)
    frames = [background[pad:pad + HEIGHT, pad:pad + WIDTH].copy(),
              background[pad + pan[0]:pad + pan[0] + HEIGHT, pad + pan[1]:pad + pan[1] + WIDTH].copy()]
    label = np.zeros((HEIGHT, WIDTH), np.uint8)
    for slot in range(3):
        height, width = rng.randint(22, 34), rng.randint(32, 46)
        car = texture(rng, height, width, 90, 255, 4) * np.array([1.0, 0.35, 0.35])
        car[: height // 3, width // 5: -width // 5] = (30, 30, 60)
        row, col = rng.randint(12, HEIGHT - height - 12), 6 + slot * 50 + rng.randint(0, 5)
        moving = rng.rand() < 0.5
        own = np.array([rng.randint(-3, 4), rng.choice([-1, 1]) * rng.randint(4, 6)]) if moving else 0
        second = np.array([row, col]) - pan + own
        draw_car(rng, frames[0], (row, col), car)
        top = np.clip(second, 0, [HEIGHT - height, WIDTH - width])
        draw_car(rng, frames[1], top, car)
        label[row:row + height, col:col + width] = moving
    frames = [np.clip(f + rng.normal(0, 3, f.shape), 0, 255).astype(np.uint8) for f in frames]
    return frames[0], flow_image(*frames), label


def flow_image(one, two):
    grey = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in (one, two)]
    flow = cv2.calcOpticalFlowFarneback(grey[0], grey[1], None, 0.5, 3, 13, 5, 7, 1.5, 0)
    length, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.stack([angle * 90 / np.pi, np.clip(length * 16, 0, 255), np.full_like(length, 255)], axis=2)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def write_data(folder, train, held):
    """The files that upstream data/preprocess_npy.py would write."""
    os.makedirs(folder, exist_ok=True)
    for split, part in (("train", train), ("val", held)):
        for name, values in zip(("X", "Flo", "Y"), part):
            np.save(os.path.join(folder, "%s_%s.npy" % (name, split)), values)
    np.save(os.path.join(folder, "mean.npy"), train[0].mean(axis=0))
    np.save(os.path.join(folder, "flo_mean.npy"), train[1].mean(axis=0))
    share = np.array([(train[2] == c).mean() for c in range(2)])
    np.save(os.path.join(folder, "weights.npy"), 1 / np.log(1.02 + share))


def run(mode, trainer, model, config, batch, data, log):
    cmd = [sys.executable, "main.py", "--load_config=" + config, mode, trainer, model,
           "--data_dir=" + data, "--exp_dir=" + model, "--out_dir=" + model,
           "--img_height=%d" % HEIGHT, "--img_width=%d" % WIDTH, "--batch_size=%d" % batch,
           "--num_epochs=%d" % EPOCHS, "--save_every=%d" % EPOCHS, "--test_every=4",
           "--learning_rate=0.002", "--pretrained_path=pretrained_weights/none.pkl",
           "--data_mode=" + ("experiment" if mode == "train" else "test")]
    done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    with open(log, "a") as out:
        out.write(done.stdout)
    if done.returncode:
        print(done.stdout[-3000:])
        sys.exit("[demo] RESULT: FAIL (main.py stopped with an error)")
    return done.stdout


def main():
    # TensorFlow starts one thread per visible core; with "docker run --cpus" that is three times slower
    cores = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, cores[:int(os.environ.get("DEMO_CORES", "2"))])
    rng = np.random.RandomState(int(os.environ.get("DEMO_SEED", "0")))
    sets = [[np.array(v) for v in zip(*[scene(rng) for _ in range(num)])] for num in (TRAIN, HELD, HELD)]
    write_data("data/demo", sets[0], sets[1])
    write_data("data/demo_test", sets[0], sets[2])
    write_data("data/demo_wrong", sets[0], [sets[2][0], np.roll(sets[2][1], 1, axis=0), sets[2][2]])
    os.makedirs("pretrained_weights", exist_ok=True)
    with open("pretrained_weights/none.pkl", "wb") as out:
        pickle.dump({}, out)
    moving = sets[2][2].mean()
    print("[demo] %d training, %d validation, %d test scenes; moving pixels in the test set: %.1f %%"
          % (TRAIN, HELD, HELD, 100 * moving), flush=True)
    trainer, model, kind = "Train2Stream", "FCN8s2StreamShuffleNetLate", "fcn8s_2stream_shufflenet"
    log = "out/%s.log" % model
    os.makedirs("out", exist_ok=True)
    loss = re.findall(r"loss:([0-9.]+)", run("train", trainer, model, kind + "_train.yaml", 8, "demo", log))
    print("[demo] training loss %s -> %s" % (loss[0][:5], loss[-1][:5]), flush=True)
    score = []
    for name, data in (("flow of the scene", "demo_test"), ("flow of another scene", "demo_wrong")):
        text = run("test", trainer, model, kind + "_test.yaml", 1, data, log)
        score.append(float(re.search(r"foreground iou: ([0-9.]+|nan)", text).group(1)))
        print("[demo] %-21s IoU of moving cars on new scenes %.3f" % (name, score[-1]), flush=True)
    print("[demo] everything moving     IoU %.3f" % moving)
    good = score[0] > moving and float(loss[-1]) < 0.5 * float(loss[0])
    print("[demo] RESULT: " + ("PASS" if good else "FAIL"))
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
