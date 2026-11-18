"""Replay BeyondMimic-style motion npz files (e.g. from g1_pkl_to_npz.py or csv_to_npz.py) in the MuJoCo viewer.

Usage:
    python scripts/replay_npz.py --xml assets/unitree_g1/g1_mocap_29dof.xml --dataset <file.npz | folder>

A folder is searched recursively for *.npz. Joints are matched to the xml by name using the npz's
joint_names; npz files without joint_names (e.g. straight from csv_to_npz.py) are assumed to be in
Isaac Lab order, which is derived from the xml's kinematic tree. The root pose is the root body's entry
in body_pos_w / body_quat_w (wxyz) and playback runs at the npz's own fps.

Keys:
    Up / Down   previous / next motion (wraps around)
    Space       pause / resume
    R           restart the current motion
    Esc         quit
"""

import argparse
import os

import mujoco
import numpy as np

from g1_pkl_to_npz import isaac_layout
from replay_pkl import collect_files, load_model, play


def load_motion(path, model):
    z = np.load(path)
    if model.njnt == 0 or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("the xml needs a floating base (free joint) to replay body_pos_w / body_quat_w")
    fps = float(np.asarray(z["fps"]).reshape(-1)[0])
    joint_pos = np.asarray(z["joint_pos"], dtype=np.float64)
    if "joint_names" in z.files:
        joint_names = [str(n) for n in z["joint_names"]]
    else:
        joint_names = isaac_layout(model)["joint_names"]
    if len(joint_names) != joint_pos.shape[1]:
        raise ValueError(f"joint_pos has {joint_pos.shape[1]} columns but {len(joint_names)} joint names")
    missing = [n for n in joint_names if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) < 0]
    if missing:
        raise ValueError(f"joints not in the xml: {missing}")
    adr = [model.jnt_qposadr[model.joint(n).id] for n in joint_names]

    root_body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.jnt_bodyid[0])
    body_names = [str(n) for n in z["body_names"]] if "body_names" in z.files else None
    root = body_names.index(root_body) if body_names and root_body in body_names else 0

    qpos = np.tile(model.qpos0, (joint_pos.shape[0], 1))
    qpos[:, :3] = z["body_pos_w"][:, root]
    qpos[:, 3:7] = z["body_quat_w"][:, root]
    qpos[:, adr] = joint_pos
    return qpos, fps, True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xml", required=True, help="robot MJCF file")
    parser.add_argument("--dataset", required=True, help="a .npz file or a folder searched recursively for .npz")
    parser.add_argument("--no_follow", action="store_true", help="do not move the camera with the root")
    args = parser.parse_args()

    files = collect_files(args.dataset, ".npz")
    if not files:
        raise SystemExit(f"no .npz files found under {args.dataset}")
    root = args.dataset if os.path.isdir(args.dataset) else os.path.dirname(args.dataset)
    play(files, root, load_model(args.xml), load_motion, follow=not args.no_follow)


if __name__ == "__main__":
    main()
