# CLAUDE.md

Code of "Real-Time Segmentation with Appearance, Motion and Geometry" (IROS 2018): motion segmentation
with FCN8s decoders on ShuffleNet, MobileNet or VGG16 encoders, with one stream (image) or two
(image and optical flow drawn as a colour picture).

## Run

`python3 main.py --load_config=<yaml in config/experiments_config> <mode> <trainer> <model>`

- modes that work: `train`, `test`, `inference` (speed). `overfit` has no implementation in the trainers.
- trainers: `Train` (one stream), `Train2Stream`. Models: class names in `models/`.
- options on the command line override the yaml file.
- data: `data/<data_dir>/` with `X_*.npy`, `Flo_*.npy`, `Y_*.npy`, `mean.npy`, `flo_mean.npy`,
  `weights.npy`, written by `data/preprocess_npy.py`.
- the encoder weights (`pretrained_path`) are not in the repository and the file must exist.

## Structure

- `agent.py`: builds the graph and starts the trainer.
- `models/fcn8s_2stream_shufflenet_late.py`: two encoders, features multiplied, FCN8s decoder.
- `models/basic/basic_model.py`: weighted cross-entropy, Adam. `metrics/metrics.py`: IoU.
- `render_lidar_python/`: drawing of LiDAR points; not connected to the networks.

## Docker (added for the replication; upstream files are unchanged)

- `docker/Dockerfile`: CPU demo, unmodified code on TensorFlow 1.10.
  `docker build -f docker/Dockerfile -t rtmotseg:demo . && docker run --rm rtmotseg:demo`
- `docker/Dockerfile.flow`, `docker/Dockerfile.gpu`: images for the KITTI Scene Flow 2015 experiment.
- `docker/experiment/`: `make_flow.py` (RAFT flow, stereo depth, ego-motion), `make_arrays.sh`, `make_folds.py`,
  `port_shufflenet.py` (public ImageNet weights), `patch_upstream.py` (list of all changes, applied to a
  copy), `tf1_shim.py`, `run_one.py` (one training), `flow_length.py`, `analyse.py`, `speed.py`.
