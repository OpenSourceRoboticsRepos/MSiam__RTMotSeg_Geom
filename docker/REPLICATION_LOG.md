---
venue: IROS
year: 2018
repo: MSiam__RTMotSeg_Geom
url: https://github.com/MSiam/RTMotSeg_Geom
commit: 6954c2e
paper: "Real-Time Segmentation with Appearance, Motion and Geometry"
languages: Python (TensorFlow 1)
ros: none
upstream_docker: none
replication_files: CLAUDE.md, docker/ (Dockerfile, Dockerfile.flow, Dockerfile.gpu, demo.py, experiment/)
base_image: "python:3.6-slim-bullseye (demo); tensorflow/tensorflow:2.13.0-gpu (training)"
gpu_required: "optional"
data: "downloaded: KITTI Scene Flow 2015 (1.7 GB, official server) for the experiment; synthetic for the demo"
demo: "trains the two-stream ShuffleNet network with the upstream main.py on drawn scenes and tests it on new scenes (7 minutes on 2 CPU cores); checks the pipeline only"
run_command: "docker build -f docker/Dockerfile -t osrr/msiam__rtmotseg_geom:demo . && docker run --rm --cpus 2 osrr/msiam__rtmotseg_geom:demo"
result: partial
result_detail: "The authors' data and weights are gone, so KITTI Scene Flow 2015 was used (167 test images, 20 trainings). Speed: two-stream ShuffleNet 5.7 times faster than two-stream VGG16 (17.4 against 99.8 ms). Accuracy with the code as shipped: inconclusive, IoU of moving vehicles 0.558 image only, 0.579 image and flow, 0.582 image and compensated flow. With the decoder batch normalisation in test mode, the last two become 0.646 and 0.667"
fixes: "TensorFlow 1.10 instead of 1.4 for the demo; empty module test added; for training on a recent GPU: TensorFlow 2.13 in TF1 mode, public ImageNet weights converted, two small changes of the network to match them"
image_size: 905 MB
build_minutes: 2
work_minutes: 480
date: "2026-12-29"
---

## Summary

The paper segments moving objects with a light two-stream network: one stream sees the image, the other the optical flow. Geometry (the camera motion, and depth in
road scenes) is used to improve the flow input. The abstract claims a large speed-up over earlier networks, from 153 ms to 36 ms, and better accuracy
with the geometric cue: +5.2 % on UAV images and +12.5 % on KITTI-MoSeg.

The data and the weights linked in the README are no longer available, and we found no open copy of the paper. We therefore tested the claims on other
public data, KITTI Scene Flow 2015, with our own flow. No number below can be compared directly with the paper.

- **Speed: reproduced.** The two-stream ShuffleNet network is 5.7 times faster than the two-stream VGG16 network. That VGG16 is the slower network meant in the abstract is our assumption.
- **Motion and geometry, code as shipped: inconclusive.** Adding flow to the image gives +0.021 IoU, and compensating the flow for the camera motion gives +0.003. Both intervals include zero.
- **One setting changes this.** In the two-stream network, the decoder keeps its batch normalisation in training mode when testing. In test mode, flow gives +0.088 and compensation +0.022, positive in 5 of 5 folds.
  This was a secondary analysis, planned in advance.

## Repository

- `main.py`, `agent.py`, `train/`: training, test and speed measurement, driven by yaml files.
- `models/`: FCN8s decoders on ShuffleNet, MobileNet and VGG16 encoders, with one or two streams. The README uses `FCN8s2StreamShuffleNetLate`.
- `data/preprocess_npy.py`: converts images, flow pictures and labels to arrays.
- `render_lidar_python/`: draws LiDAR points. We found no code that computes the geometric input for the networks.
- There is no licence file.

## Steps

1. **Links.** All six Google Drive links in the README return 404 (VIVID flow data, KITTI Motion test set, three weight files). The Drive folder with weights of the
   authors' related repository TFSegmentation now asks for a sign-in, so it was not used.
2. **KITTI-Motion labels.** The README takes them from the Deep Motion page in Freiburg. The file is still offered there. The page says that downloading it means
   accepting a licence agreement, and the link to that agreement returns 404. We did not download it, because we could not read what would be accepted.
3. **README command.** With TensorFlow 1.4, `main.py` stops at `ModuleNotFoundError: No module named 'tensorflow.data'` (`utils/seg_dataloader.py:8`). Of the versions checked,
   1.9 is the first that has this package. With 1.10, the unmodified code runs.
4. **Data.** KITTI Scene Flow 2015: 200 training pairs with a map of the individually moving cars. The authors' earlier paper MODNet also used these images.
5. **Inputs.** Flow: RAFT, with weights trained on synthetic data only. Compensated flow: depth from the stereo images, camera motion from depth and flow (PnP with RANSAC), then
   the flow caused by the camera is subtracted. The KITTI depth ground truth was not used, because car models were fitted to the moving cars in it, which could reveal the labels.
   Pixels without stereo depth are set to zero, and the colour scale is fixed; both were chosen on the pilot images.
6. **Encoder weights.** All encoders start from the same public ImageNet weights for ShuffleNet (package `pytorchcv`), converted to the format of this code.
7. **Criterion**, written before any test image or speed was scored. The results of three pilots were known at that time. They used a separate group of images that is never tested.
8. **Training.** 20 of 20 runs finished. Then scoring, speed and the demo.

Changes to the copy of the code used for training (`docker/experiment/patch_upstream.py`): width of the first unit of each ShuffleNet stage and channel order, to match the public
weights; a switch for the decoder batch normalisation, with the upstream behaviour as default; two changes for speed only.

## Result

### Accuracy on KITTI Scene Flow 2015

5 test folds with 167 images in total, whole drives kept together. 100 epochs (upstream 200), batch 8, learning rate 1e-4, weighted loss, 384x1248, last checkpoint, one seed per fold.
IoU of the moving class, over all test pixels:

| Network | IoU as shipped (primary) | IoU, decoder in test mode (secondary) | Folds 1-5, as shipped |
|---|---|---|---|
| image only | 0.558 | same | 0.607 0.465 0.630 0.562 0.518 |
| flow only | 0.603 | same | 0.620 0.575 0.606 0.637 0.552 |
| image and flow | 0.579 | 0.646 | 0.623 0.506 0.609 0.617 0.510 |
| image and compensated flow | 0.582 | 0.667 | 0.595 0.525 0.582 0.650 0.533 |

The one-stream network already uses test mode. Without a network: threshold on the compensated flow 0.217, position in the image 0.155, threshold on the
flow 0.055, everything moves 0.032, nothing moves 0. Mean IoU as shipped, in the order of the table: 0.769, 0.793, 0.779, 0.780.

Differences, with 95 % intervals from resampling whole drives:

| Check | As shipped (primary) | Verdict | Decoder in test mode (secondary) |
|---|---|---|---|
| C1, motion helps: image and flow - image only | +0.021 [-0.027, +0.065], 3 of 5 folds | **inconclusive** | +0.088 [+0.043, +0.140], 5 of 5 |
| C1b, the image helps: image and flow - flow only | -0.024 [-0.073, +0.012], 2 of 5 | **inconclusive** | +0.043 [+0.011, +0.071], 4 of 5 |
| C2, geometry helps: compensated - plain flow | +0.003 [-0.025, +0.039], 3 of 5 | **inconclusive** | +0.022 [+0.003, +0.043], 5 of 5 |
| C4, best network above all baselines | 0.603 against 0.217 | **passed** | |

- The verdicts follow the primary mode, as written in the criterion. The secondary mode would meet the rule for C1, C1b and C2. The two modes disagree, so we report both.
- The intervals cover the choice of scenes, but not the randomness of training.
- With the flow of another image, the two-stream networks fall to 0.256 and 0.160 (as shipped). They do use the flow.

For orientation only, other data and networks: MODNet, Table I, reports 50.4 for flow only and 60.27 for image and flow on KITTI scene flow. A later paper
(arXiv 2008.07008, Table V) gives RTMotSeg a moving IoU of 50.

### Speed

Forward pass of the unmodified networks, 384x1248, batch 1, RTX 3080 Laptop, 5 rounds in alternating order, 200 passes each. Flow computation is not included.

| Two-stream network | Median time | Parameters | Operations |
|---|---|---|---|
| ShuffleNet, late fusion | 17.4 ms (17.0 to 18.1) | 1.74 M | 5.0 G |
| VGG16 | 99.8 ms (99.2 to 100.6) | 268.5 M | 810.5 G |

- **C3, ratio of at least 4: reproduced, 5.7 times.** On 2 CPU threads: 0.12 s against 5.3 s, with only 8 passes per round and large variation.
- A script paused the container when the laptop became hot, also during this test. This inflates the means (VGG16: 131 to 155 ms), so the medians are used.
- The abstract says "4.7x" from 153 ms to 36 ms, which is 4.25 times. The README says 4x. The abstract does not name the slower network.
- Two-stream ShuffleNet with early fusion takes 12.5 ms, and MobileNet 11.4 ms (2 rounds each).

### What we found in the code

- **Decoder batch normalisation.** `models/fcn8s_2stream_shufflenet_late.py:96-133` does not pass `is_training` to the decoder layers, and the default is `True`. At test time the decoder
  therefore normalises with the current image. The one-stream network passes it (`fcn8s_shufflenet.py:50-86`). Is this intended? In our runs, test mode was better in 5 of 5 folds.
- **Best checkpoint.** `train/train_2stream.py` keeps the checkpoint with the best IoU on `X_val.npy`, and the test mode scores the same file. We used the last checkpoint instead.
- `agent.py:9` imports a module `test` that is not in the repository. A full Python installation has a standard package of this name, so the import works there by chance.
- Mode `overfit` is offered, but the trainers have no such method.
- `layers/convolution.py:397` has a typing error (`filation_factor`), which would stop the dilated separable convolution.

### Demo

```
[demo] 240 training, 32 validation, 32 test scenes; moving pixels in the test set: 10.5 %
[demo] training loss 4.308 -> 1.489
[demo] flow of the scene     IoU of moving cars on new scenes 0.162
[demo] flow of another scene IoU of moving cars on new scenes 0.194
[demo] everything moving     IoU 0.105
[demo] RESULT: PASS
```

The demo takes 7 minutes on 2 CPU cores. It passes if the training loss falls to less than half and the IoU is above the trivial answer "everything moves". It only checks that training and test work.
It does not show that flow helps: the wrong flow scores higher here. In four earlier runs, the right and the wrong flow gave 0.200 and 0.156, 0.188 and 0.193, 0.164 and 0.160, 0.156 and 0.144.
Earlier versions of the demo compared the networks with and without flow, and then the right and the wrong flow. We dropped these rules. In such a short training the image-only network
marked nothing as moving, and each rule failed in one run. The present rule is weaker and was chosen after seeing these runs.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/MSiam__RTMotSeg_Geom.git
cd MSiam__RTMotSeg_Geom
docker build -f docker/Dockerfile -t osrr/msiam__rtmotseg_geom:demo .
docker run --rm --cpus 2 osrr/msiam__rtmotseg_geom:demo
```

For the KITTI experiment, get `data_scene_flow.zip`, `data_scene_flow_calib.zip` and `devkit_scene_flow.zip` from the KITTI website and unpack the first two into the same folder `<kitti>`.
`<devkit>` is the folder `devkit` of the third.
`<work>` is an empty folder, writable by user id 1000. A GPU with 16 GB is needed.

```
docker build -f docker/Dockerfile.flow -t rtmotseg:flow .
docker build -f docker/Dockerfile.gpu -t rtmotseg:gpu .
mkdir -p <work>/weights <work>/npy
F="docker run --rm --gpus all -e TORCH_HOME=/work/torch -v <kitti>:/kitti:ro -v <devkit>:/devkit:ro -v <work>:/work rtmotseg:flow python /opt/experiment"
$F/make_flow.py --kitti /kitti --out /work/images
$F/make_folds.py --mapping /devkit/mapping/train_mapping.txt --out /work/folds.json
$F/port_shufflenet.py --root /work/torch/pcv --out /work/weights/shufflenet_imagenet.pkl
$F/flow_length.py /work/images/raw /work/npy
```

Then the arrays (with the upstream `preprocess_npy.py`), one training of the 20, and the scoring:

```
docker run --rm -v <work>:/work -w /work/images osrr/msiam__rtmotseg_geom:demo sh /opt/rtmotseg/docker/experiment/make_arrays.sh
docker run --rm --gpus all --shm-size=2g -v <work>:/work rtmotseg:gpu python3 /opt/experiment/run_one.py \
  --data /work/npy --folds /work/folds.json --out /work/runs --variant two_comp --fold 0 --seed 0 --epochs 100
$F/analyse.py --data /work/npy --folds /work/folds.json --runs /work/runs --out /work/analysis.json
```

Variants: `rgb`, `flow_plain`, `two_plain`, `two_comp`. Speed: `speed.py --code /opt/rtmotseg_asis --rounds 5 --result /work/speed.json` in the second image.

These commands were tested here with a local copy instead of the clone, and in a shortened form for the experiment (6 images, one epoch).

## Limitations / notes

- Other data, other flow and other starting weights than the paper. The training configuration names Cityscapes weights as the start, ours are from ImageNet. With 166 or 167 training images this may matter.
- 100 epochs instead of 200, and one seed per fold. The training loss was still falling at the end.
- Our geometric cue is a stand-in: stereo depth and estimated camera motion instead of LiDAR and GPS/IMU. The UAV part (VIVID, homography) was not tested.
- The pilots (seen before the criterion was written) already showed the effect of the decoder mode on the pilot images: 0.565 as shipped, 0.680 in test mode.
- Every image of this data set contains at least one moving car, so false alarms in static scenes were not tested.
- 58 of the 200 pairs have no public drive name. They were grouped by consecutive numbers, so pairs from one place could still be in two folds.
- GPU time: the 20 trainings took 5.1 hours including start-up and test, and the pilots 0.8 hours (from the result files). Of these 5.8 hours, 2.6 were pauses to cool the laptop (from the
  temperature log), so about 3.3 hours were active.
- The demo needs no GPU. Training on KITTI does.
