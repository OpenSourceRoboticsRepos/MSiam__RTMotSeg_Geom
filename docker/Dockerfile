# RTMotSeg_Geom (IROS 2018): unmodified code on Python 3.6 and TensorFlow 1.10, on the CPU.
#   docker build -f docker/Dockerfile -t rtmotseg:demo .
#   docker run --rm --cpus 2 rtmotseg:demo
# The demo draws a small synthetic data set, trains the two-stream network with the upstream main.py
# and tests it on new scenes (about 7 minutes on 2 cores). It checks the pipeline, not the method.
# No KITTI data and no GPU are needed. See CLAUDE.md for the KITTI experiment.
# The README names TensorFlow 1.4, but "from tensorflow.data import Iterator" needs 1.9 or later.
FROM python:3.6-slim-bullseye
RUN pip install --no-cache-dir numpy==1.14.5 scipy==0.19.1 tensorflow==1.10.1 protobuf==3.6.1 \
    scikit-learn==0.19.0 h5py==2.7.0 Pillow==4.2.1 PyYAML==3.13 matplotlib==2.0.2 \
    torchfile==0.1.0 tqdm==4.15.0 opencv-python-headless==4.5.1.48
# agent.py has "from test import *"; the repository has no such module and the slim image has no
# standard "test" package, so an empty one is added.
RUN mkdir /usr/local/lib/python3.6/site-packages/test && \
    touch /usr/local/lib/python3.6/site-packages/test/__init__.py
COPY . /opt/rtmotseg
RUN useradd -m -u 1000 runner && chown -R runner /opt/rtmotseg
USER runner
WORKDIR /opt/rtmotseg
CMD ["python3", "docker/demo.py"]
