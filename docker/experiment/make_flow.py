"""Optical flow and ego-motion compensated flow for KITTI Scene Flow 2015 (training pairs).

Inputs of the networks are built from the four images and the calibration only:
  flow      RAFT, weights trained on FlyingChairs and FlyingThings3D (not on KITTI)
  depth     semi-global matching on the stereo pair at time t
  motion    PnP with RANSAC on (depth, flow)
  residual  flow minus the flow that the camera motion alone would cause
Ground truth is read only to report the quality of these steps (stats.csv).
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
from torchvision.utils import flow_to_image


def read_calib(path):
    rows = {}
    for line in path.read_text().splitlines():
        key, _, val = line.partition(":")
        if key.startswith("P_rect"):
            rows[key] = np.array(val.split(), dtype=np.float64).reshape(3, 4)
    p2, p3 = rows["P_rect_02"], rows["P_rect_03"]
    baseline = (p2[0, 3] - p3[0, 3]) / p2[0, 0]
    return p2[:, :3], baseline


def fill_rows(disp):
    """Fill holes in each row with the smaller of the two nearest valid disparities."""
    out = disp.copy()
    height, width = disp.shape
    for row in range(height):
        good = np.flatnonzero(disp[row] > 0)
        if good.size == 0:
            continue
        cols = np.arange(width)
        right = np.clip(np.searchsorted(good, cols), 0, good.size - 1)
        left = np.clip(np.searchsorted(good, cols, side="right") - 1, 0, good.size - 1)
        out[row] = np.minimum(disp[row, good[left]], disp[row, good[right]])
    good = np.flatnonzero(out.max(axis=1) > 0)
    for row in np.flatnonzero(out.max(axis=1) <= 0):
        out[row] = out[good[np.abs(good - row).argmin()]]
    return out


def stereo(left, right):
    num, block = 192, 5
    args = dict(minDisparity=0, numDisparities=num, blockSize=block, P1=8 * 3 * block ** 2,
                P2=32 * 3 * block ** 2, disp12MaxDiff=1, uniquenessRatio=10,
                speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    pad = [cv2.copyMakeBorder(i, 0, 0, num, 0, cv2.BORDER_CONSTANT) for i in (left, right)]
    disp = cv2.StereoSGBM_create(**args).compute(*pad)[:, num:].astype(np.float32) / 16.0
    raw = np.where(disp > 0.5, disp, 0)
    return raw, fill_rows(raw)


def rigid_flow(flow, raw, disp, cam, baseline):
    height, width = disp.shape
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    depth = cam[0, 0] * baseline / np.maximum(disp, 0.5)
    pts = np.stack([(u - cam[0, 2]) * depth / cam[0, 0],
                    (v - cam[1, 2]) * depth / cam[1, 1], depth], axis=-1)
    dst = np.stack([u + flow[0], v + flow[1]], axis=-1)
    ok = (raw > 2) & (dst[..., 0] > 0) & (dst[..., 0] < width) & (dst[..., 1] > 0) \
        & (dst[..., 1] < height)
    sel = np.flatnonzero(ok)
    sel = np.random.default_rng(0).choice(sel, min(8000, sel.size), replace=False)
    p3, p2 = pts.reshape(-1, 3)[sel], dst.reshape(-1, 2)[sel]
    cv2.setRNGSeed(0)
    good, rvec, tvec, inl = cv2.solvePnPRansac(p3, p2, cam, None, iterationsCount=2000,
                                               reprojectionError=2.0, confidence=0.9999)
    if not good:
        raise RuntimeError("PnP failed")
    inl = inl[:, 0]
    rvec, tvec = cv2.solvePnPRefineLM(p3[inl], p2[inl], cam, None, rvec, tvec)
    proj = cv2.projectPoints(pts.reshape(-1, 3), rvec, tvec, cam, None)[0].reshape(height, width, 2)
    rigid = np.stack([proj[..., 0] - u, proj[..., 1] - v]).astype(np.float32)
    return rigid, inl.size / sel.size, tvec[:, 0]


def colour(flow, top=None):
    """Colour wheel image; full saturation at `top` pixels (default: 99th percentile of the length)."""
    mag = np.hypot(flow[0], flow[1])
    top = top or max(float(np.percentile(mag, 99)), 5.0)
    scaled = flow * np.minimum(1.0, top / np.maximum(mag, 1e-6)) / top
    # flow_to_image divides by the largest length, so one corner pixel is set to it
    scaled[:, 0, 0] = (1.0, 0.0)
    return flow_to_image(torch.from_numpy(scaled.astype(np.float32))).permute(1, 2, 0).numpy(), top


def read_flow_gt(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32)
    return np.stack([(img[..., 2] - 32768) / 64, (img[..., 1] - 32768) / 64]), img[..., 0] > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kitti", type=Path, required=True, help="folder with training/ and the calibration")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num", type=int, default=200)
    parser.add_argument("--comp-top", type=float, default=20.0, help="colour scale of the residual, pixels")
    args = parser.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = raft_large(weights=Raft_Large_Weights.C_T_V2).to(dev).eval()
    for sub in ("image", "label", "plain", "comp", "raw"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    root = args.kitti / "training"
    rows = []
    for idx in range(args.num):
        name = "%06d" % idx
        one, two, right = (cv2.imread(str(root / sub / (name + end))) for sub, end in
                           (("image_2", "_10.png"), ("image_2", "_11.png"), ("image_3", "_10.png")))
        cam, baseline = read_calib(root / "calib_cam_to_cam" / (name + ".txt"))
        height, width = one.shape[:2]
        pad = [cv2.copyMakeBorder(i, 0, -height % 8, 0, -width % 8, cv2.BORDER_REPLICATE)
               for i in (one, two)]
        ten = [torch.from_numpy(i[..., ::-1].copy()).permute(2, 0, 1)[None].float().to(dev) / 127.5 - 1
               for i in pad]
        with torch.no_grad():
            flow = net(*ten)[-1][0].cpu().numpy()[:, :height, :width]
        raw, disp = stereo(one, right)
        rigid, inliers, tvec = rigid_flow(flow, raw, disp, cam, baseline)
        comp = (flow - rigid) * (raw > 0)  # nothing where stereo gives no depth
        plain_img, plain_top = colour(flow)
        comp_img, comp_top = colour(comp, args.comp_top)
        obj = cv2.imread(str(root / "obj_map" / (name + "_10.png")), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(str(args.out / "image" / (name + ".png")), one)
        cv2.imwrite(str(args.out / "label" / (name + ".png")), ((obj > 0) * 255).astype(np.uint8))
        cv2.imwrite(str(args.out / "plain" / (name + ".png")), plain_img[..., ::-1])
        cv2.imwrite(str(args.out / "comp" / (name + ".png")), comp_img[..., ::-1])
        np.savez_compressed(args.out / "raw" / name, flow=flow.astype(np.float16),
                            comp=comp.astype(np.float16), disp=raw.astype(np.float16))
        gt, valid = read_flow_gt(root / "flow_occ" / (name + "_10.png"))
        bad = np.hypot(*(flow - gt))
        still, moving = valid & (obj == 0), valid & (obj > 0)
        rig = np.hypot(*(rigid - gt))
        mag = np.hypot(*comp)
        rows.append([idx, width, height, float((obj > 0).mean()), int(obj.max()), bad[valid].mean(),
                     np.median(rig[still]), (rig[still] > 3).mean(), inliers, float(np.linalg.norm(tvec)),
                     (raw > 0).mean(), plain_top, comp_top, np.median(mag[still]),
                     np.median(mag[moving]) if moving.any() else float("nan")])
        if idx % 20 == 0:
            print(idx, ["%.3f" % r for r in rows[-1][3:]], flush=True)
    with open(args.out / "stats.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow("idx width height moving_fraction objects flow_epe rigid_epe_median_static "
                     "rigid_bad3_static pnp_inliers translation_m sgbm_valid plain_top comp_top "
                     "residual_median_static residual_median_moving".split())
        out.writerows(rows)
    print("FLOW_DONE", len(rows))


if __name__ == "__main__":
    main()
