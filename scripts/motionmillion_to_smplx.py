"""Convert MotionMillion 272-dim motion features (.npy) to AMASS-style SMPL-X .npz files that GMR can retarget.

Usage:
    python scripts/motionmillion_to_smplx.py --src_folder <file.npy | folder> --tgt_folder <file.npz | folder>

272-dim layout per frame (22 SMPL joints, Y-up, 30 fps):
    [0:2]     root xz velocity in the heading-free frame
    [2:8]     per-frame heading (yaw) change, 6D rotation
    [8:74]    joint positions in the heading-free frame, root at the xz origin
    [74:140]  joint velocities in the heading-free frame
    [140:272] joint rotations, 6D (first two rows of the rotation matrix); the root's has its heading removed

Decoding follows HoloMotion's smplify_motionmillion.py, with one fix: trans is set to the pelvis position
minus the SMPL-X rest pelvis offset, so that the body model puts the pelvis exactly where the features say.
The output uses neutral gender and zero betas, since MotionMillion does not provide body shape.
"""

import argparse
import os

import numpy as np
import smplx
import torch
from natsort import natsorted
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
SMPLX_FOLDER = os.path.join(HERE, "..", "assets", "body_models")
NJ = 22
FPS = 30
Y_UP_TO_Z_UP = R.from_euler("x", 90, degrees=True).as_matrix()


def rot6d_to_matrix(r6):
    r1 = r6[..., 0:3] / (np.linalg.norm(r6[..., 0:3], axis=-1, keepdims=True) + 1e-8)
    r2 = r6[..., 3:6] - np.sum(r1 * r6[..., 3:6], axis=-1, keepdims=True) * r1
    r2 = r2 / (np.linalg.norm(r2, axis=-1, keepdims=True) + 1e-8)
    return np.stack([r1, r2, np.cross(r1, r2)], axis=-2)


def rest_pelvis():
    model = smplx.create(SMPLX_FOLDER, "smplx", gender="neutral", use_pca=False)
    with torch.no_grad():
        return model().joints[0, 0].numpy().astype(np.float64)


def decode(x, pelvis0):
    """Return Y-up root rotation matrices (T,3,3), body pose axis-angle (T,63) and SMPL-X trans (T,3), plus yaw."""
    T = x.shape[0]
    joint_pos = x[:, 8:8 + 3 * NJ].reshape(T, NJ, 3)
    rot = rot6d_to_matrix(x[:, 8 + 6 * NJ:8 + 12 * NJ].reshape(T, NJ, 6))

    d_yaw = rot6d_to_matrix(x[:, 2:8])
    yaw = np.empty_like(d_yaw)
    yaw[0] = np.eye(3)
    for t in range(1, T):
        yaw[t] = d_yaw[t] @ yaw[t - 1]
    yaw_inv = np.transpose(yaw, (0, 2, 1))
    root = yaw_inv @ rot[:, 0]

    v = np.zeros((T, 3))
    v[:, [0, 2]] = x[:, 0:2]
    v_world = np.einsum("tij,tj->ti", yaw_inv, v)
    pelvis = joint_pos[:, 0].astype(np.float64).copy()
    pelvis[:, 0] = np.r_[0.0, np.cumsum(v_world[1:, 0])]
    pelvis[:, 2] = np.r_[0.0, np.cumsum(v_world[1:, 2])]

    pose_body = R.from_matrix(rot[:, 1:].reshape(-1, 3, 3)).as_rotvec().reshape(T, 63)
    return root, pose_body, pelvis - pelvis0, yaw


def to_smplx(src, pelvis0):
    """Load a 272-dim .npy and return the AMASS-style SMPL-X fields as a dict of arrays (Z-up)."""
    x = np.load(src).astype(np.float64)
    if x.ndim != 2 or x.shape[1] != 272:
        raise ValueError(f"expected (T, 272), got {x.shape}")
    root, pose_body, trans, _ = decode(x, pelvis0)
    # the body model rotates about the pelvis, so the Y-up -> Z-up fix must also move trans + rest pelvis
    root_z = Y_UP_TO_Z_UP @ root
    trans_z = (trans + pelvis0) @ Y_UP_TO_Z_UP.T - pelvis0
    return dict(
        betas=np.zeros(16, np.float32),
        trans=trans_z.astype(np.float32),
        root_orient=R.from_matrix(root_z).as_rotvec().astype(np.float32),
        pose_body=pose_body.astype(np.float32),
        mocap_frame_rate=np.array(FPS),
        gender=np.array("neutral"),
    )


def add_warmup(d, n=FPS):
    """Prepend n frames that blend the body pose from arms-down standing to frame 0 (root held at frame 0).

    GMR warm-starts each frame from the previous solution, starting from the robot's arms-down default.
    MotionMillion clips are cut mid-motion, so frame 0 is often far from that pose and the IK settles in a
    wrong branch (e.g. elbow bent backwards) for the whole clip. Retarget the result and drop the first n frames.
    """
    a_pose = np.zeros((21, 3))
    a_pose[15] = [0, 0, -1.3]  # left shoulder
    a_pose[16] = [0, 0, 1.3]   # right shoulder
    a = R.from_rotvec(a_pose)
    delta = (a.inv() * R.from_rotvec(d["pose_body"][0].reshape(21, 3).astype(np.float64))).as_rotvec()
    s = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)
    pre = np.stack([(a * R.from_rotvec(si * delta)).as_rotvec().reshape(63) for si in s])
    out = dict(d)
    out["pose_body"] = np.concatenate([pre.astype(np.float32), d["pose_body"]])
    out["root_orient"] = np.concatenate([np.repeat(d["root_orient"][:1], n, 0), d["root_orient"]])
    out["trans"] = np.concatenate([np.repeat(d["trans"][:1], n, 0), d["trans"]])
    return out


def convert(src, dst, pelvis0):
    d = to_smplx(src, pelvis0)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    np.savez_compressed(dst, **d)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src_folder", required=True, help="a .npy file or a folder searched recursively for .npy")
    parser.add_argument("--tgt_folder", required=True, help="output .npz file or folder (mirrors the source layout)")
    parser.add_argument("--override", action="store_true", help="overwrite existing outputs")
    args = parser.parse_args()

    if os.path.isfile(args.src_folder):
        jobs = [(args.src_folder, args.tgt_folder)]
    else:
        jobs = []
        for dirpath, _, names in os.walk(args.src_folder):
            for n in names:
                if n.endswith(".npy"):
                    src = os.path.join(dirpath, n)
                    rel = os.path.relpath(src, args.src_folder)
                    jobs.append((src, os.path.join(args.tgt_folder, rel[:-4] + ".npz")))
        jobs = natsorted(jobs)
    if not args.override:
        jobs = [j for j in jobs if not os.path.exists(j[1])]

    pelvis0 = rest_pelvis()
    failed = 0
    for src, dst in tqdm(jobs, desc="272 -> SMPL-X", unit="file"):
        try:
            convert(src, dst, pelvis0)
        except Exception as e:
            failed += 1
            tqdm.write(f"failed {src}: {e}")
    print(f"done: {len(jobs) - failed} ok, {failed} failed")


if __name__ == "__main__":
    main()
