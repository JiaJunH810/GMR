"""Batch-retarget an AMASS SMPL-X tree to Unitree G1 pkl files, mirroring the source directory layout.

Output pkl keys match scripts/smplx_to_robot_dataset.py: fps, root_pos, root_rot (xyzw), dof_pos,
local_body_pos, link_body_list. Differences: FK runs on CPU, no motions are filtered out, and the
clip is shifted vertically so the lowest foot-sole sphere (or any other body, e.g. when lying) touches z=0.
A manifest.csv with one row per source file is written next to the output folder.
"""

import argparse
import contextlib
import csv
import io
import multiprocessing as mp
import os
import pathlib
import pickle
import random
import time
import traceback
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mujoco as mj
import numpy as np
import smplx
import torch
from tqdm import tqdm

HERE = pathlib.Path(__file__).parent
SMPLX_FOLDER = HERE / ".." / "assets" / "body_models"
SMPLX_CHUNK = 250

_W = {}


def _init_worker():
    torch.set_num_threads(1)
    with contextlib.redirect_stdout(io.StringIO()):
        from general_motion_retargeting import GeneralMotionRetargeting
        from general_motion_retargeting.kinematics_model import KinematicsModel
        from general_motion_retargeting.params import ROBOT_XML_DICT
    xml = str(ROBOT_XML_DICT["unitree_g1"])
    model = mj.MjModel.from_xml_path(xml)
    foot_bodies = {model.body("left_ankle_roll_link").id, model.body("right_ankle_roll_link").id}
    sole_geoms = [g for g in range(model.ngeom)
                  if model.geom_bodyid[g] in foot_bodies and model.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE]
    _W.update(
        GMR=GeneralMotionRetargeting,
        kin=KinematicsModel(xml, device="cpu"),
        model=model,
        data=mj.MjData(model),
        sole_geoms=sole_geoms,
        other_bodies=[b for b in range(1, model.nbody) if b not in foot_bodies],
        body_models={},
    )


def _body_model(gender):
    if gender not in _W["body_models"]:
        _W["body_models"][gender] = smplx.create(SMPLX_FOLDER, "smplx", gender=gender, use_pca=False)
    return _W["body_models"][gender]


def _load_smplx(path):
    """Same as utils.smpl.load_smplx_file, but runs the body model in chunks to bound memory.
    `path` may also be a dict holding the same fields as an AMASS SMPL-X .npz."""
    d = path if isinstance(path, dict) else np.load(path, allow_pickle=True)
    body_model = _body_model(str(d["gender"]))
    n = d["pose_body"].shape[0]
    betas = torch.tensor(d["betas"]).float().view(1, -1)
    go, fp, jt = [], [], []
    with torch.no_grad():
        for s in range(0, n, SMPLX_CHUNK):
            e = min(s + SMPLX_CHUNK, n)
            m = e - s
            out = body_model(
                betas=betas,
                global_orient=torch.tensor(d["root_orient"][s:e]).float(),
                body_pose=torch.tensor(d["pose_body"][s:e]).float(),
                transl=torch.tensor(d["trans"][s:e]).float(),
                left_hand_pose=torch.zeros(m, 45),
                right_hand_pose=torch.zeros(m, 45),
                jaw_pose=torch.zeros(m, 3),
                leye_pose=torch.zeros(m, 3),
                reye_pose=torch.zeros(m, 3),
                return_full_pose=True,
                return_verts=False,
            )
            go.append(out.global_orient), fp.append(out.full_pose), jt.append(out.joints)
    out = SimpleNamespace(global_orient=torch.cat(go), full_pose=torch.cat(fp), joints=torch.cat(jt))
    b0 = d["betas"][0] if d["betas"].ndim == 1 else d["betas"][0, 0]
    return d, body_model, out, 1.66 + 0.1 * b0


def _lowest_point(root_pos, root_rot_wxyz, dof_pos):
    model, data = _W["model"], _W["data"]
    lowest = np.inf
    for t in range(root_pos.shape[0]):
        data.qpos[:3] = root_pos[t]
        data.qpos[3:7] = root_rot_wxyz[t]
        data.qpos[7:] = dof_pos[t]
        mj.mj_kinematics(model, data)
        sole = min(data.geom_xpos[g, 2] - model.geom_size[g, 0] for g in _W["sole_geoms"])
        body = data.xpos[_W["other_bodies"], 2].min()
        lowest = min(lowest, sole, body)
    return lowest


WARMUP_OUT_FRAMES = 30


def with_warmup(path):
    """Load an AMASS .npz and prepend a ~1 s warm-up (see motionmillion_to_smplx.add_warmup).

    The warm-up length is a multiple of get_smplx_data_offline_fast's frame skip, so that it becomes exactly
    WARMUP_OUT_FRAMES frames at 30 fps and dropping them leaves the same frame count as without warm-up.
    Returns (dict, number of output frames to drop)."""
    from motionmillion_to_smplx import add_warmup

    d = dict(np.load(path, allow_pickle=True))
    src_fps = float(d["mocap_frame_rate"])
    skip = int(src_fps / 30) if src_fps > 30 else 1
    return add_warmup(d, WARMUP_OUT_FRAMES * skip), WARMUP_OUT_FRAMES


def process(job):
    src, tgt, rel, warmup = job
    if not warmup:
        return retarget_to_pkl(src, tgt, rel)
    try:
        d, drop = with_warmup(src)
    except Exception as e:
        return {"file": rel, "status": "failed", "src_fps": "", "fps": "", "frames": "", "seconds": 0,
                "z_shift": "", "error": f"{type(e).__name__}: {e}".replace("\n", " ")[:500]}
    return retarget_to_pkl(d, tgt, rel, warmup_frames=drop)


def retarget_to_pkl(src, tgt, rel, warmup_frames=0):
    """Retarget one SMPL-X motion (.npz path or dict of its fields) and write the G1 pkl to `tgt`.
    The first `warmup_frames` retargeted frames (at the 30 fps output rate) are solved but not saved."""
    row = {"file": rel, "status": "ok", "src_fps": "", "fps": "", "frames": "", "seconds": "", "z_shift": "", "error": ""}
    t0 = time.time()
    try:
        from general_motion_retargeting.utils.smpl import get_smplx_data_offline_fast

        d, body_model, out, height = _load_smplx(src)
        row["src_fps"] = float(d["mocap_frame_rate"])
        frames, fps = get_smplx_data_offline_fast(d, body_model, out, tgt_fps=30)
        if len(frames) < 2:
            raise ValueError(f"too few frames after fps alignment: {len(frames)}")
        with contextlib.redirect_stdout(io.StringIO()):
            retargeter = _W["GMR"](src_human="smplx", tgt_robot="unitree_g1", actual_human_height=height)
        qpos = np.array([retargeter.retarget(f).copy() for f in frames])[warmup_frames:]
        if len(qpos) < 2:
            raise ValueError(f"too few frames after dropping warm-up: {len(qpos)}")

        root_pos = qpos[:, :3].copy()
        root_rot_wxyz = qpos[:, 3:7]
        dof_pos = qpos[:, 7:].copy()
        z_shift = -_lowest_point(root_pos, root_rot_wxyz, dof_pos)
        root_pos[:, 2] += z_shift
        root_pos[:, :2] -= root_pos[0, :2]
        root_rot = root_rot_wxyz[:, [1, 2, 3, 0]].copy()

        n = root_pos.shape[0]
        fk_rot = torch.zeros((n, 4))
        fk_rot[:, -1] = 1.0
        with torch.no_grad():
            local_body_pos, _ = _W["kin"].forward_kinematics(
                torch.zeros((n, 3)), fk_rot, torch.from_numpy(dof_pos).float()
            )

        os.makedirs(os.path.dirname(tgt), exist_ok=True)
        tmp = tgt + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(
                {
                    "fps": fps,
                    "root_pos": root_pos,
                    "root_rot": root_rot,
                    "dof_pos": dof_pos,
                    "local_body_pos": local_body_pos.numpy(),
                    "link_body_list": _W["kin"].body_names,
                },
                f,
            )
        os.replace(tmp, tgt)
        row.update(fps=round(fps, 4), frames=n, z_shift=round(z_shift, 4))
    except Exception as e:
        row["status"] = "failed"
        row["error"] = f"{type(e).__name__}: {e}".replace("\n", " ")[:500]
        traceback.print_exc()
    row["seconds"] = round(time.time() - t0, 2)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src_folder", required=True)
    p.add_argument("--tgt_folder", required=True)
    p.add_argument("--manifest", default=None, help="default: <tgt_folder>/../manifest.csv")
    p.add_argument("--num_workers", type=int, default=12)
    p.add_argument("--override", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="process only the first N files (for testing)")
    p.add_argument("--warmup", action="store_true",
                   help="prepend a 1 s blend from an arms-down pose so the IK does not lock into a wrong branch")
    args = p.parse_args()

    src_root = os.path.abspath(args.src_folder)
    tgt_root = os.path.abspath(args.tgt_folder)
    manifest = args.manifest or os.path.join(os.path.dirname(tgt_root), "manifest.csv")

    jobs = []
    for dirpath, _, files in os.walk(src_root):
        for fn in sorted(files):
            if not fn.endswith(".npz") or fn.endswith("_stagei.npz") or fn == "shape.npz":
                continue
            src = os.path.join(dirpath, fn)
            rel = os.path.relpath(src, src_root)
            tgt = os.path.join(tgt_root, rel[: -len(".npz")] + ".pkl")
            if args.override or not os.path.exists(tgt):
                jobs.append((src, tgt, rel, args.warmup))
    # shuffled so that the few very long clips (~2.7 GB peak RSS each) do not all run at once
    random.Random(0).shuffle(jobs)
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"{len(jobs)} files to process with {args.num_workers} workers -> {tgt_root}")

    os.makedirs(os.path.dirname(manifest), exist_ok=True)
    new = not os.path.exists(manifest) or os.path.getsize(manifest) == 0
    fields = ["file", "status", "src_fps", "fps", "frames", "seconds", "z_shift", "error"]
    n_fail = 0
    with open(manifest, "a", newline="") as mf, mp.get_context("spawn").Pool(
        args.num_workers, initializer=_init_worker, maxtasksperchild=50
    ) as pool:
        w = csv.DictWriter(mf, fieldnames=fields)
        if new:
            w.writeheader()
        for row in tqdm(pool.imap_unordered(process, jobs), total=len(jobs), smoothing=0.05):
            w.writerow(row)
            mf.flush()
            if row["status"] != "ok":
                n_fail += 1
                tqdm.write(f"[failed] {row['file']}: {row['error']}")
    print(f"done: {len(jobs) - n_fail} ok, {n_fail} failed. manifest: {manifest}")


if __name__ == "__main__":
    main()
