"""Convert the PHUMA G1 dataset (.npy dicts of root_trans, root_ori (xyzw), dof_pos (29), fps) to G1 pkl files
in the same format as amass_to_g1_dataset.py, mirroring the source directory layout.

PHUMA motions are already retargeted, so only the post-processing of retarget_to_pkl is applied: the clip is
shifted vertically so its lowest point touches z=0, the first frame's xy is moved to the origin, and
local_body_pos / link_body_list come from the same GMR G1 model.
"""

import argparse
import csv
import multiprocessing as mp
import os
import pathlib
import pickle
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
from tqdm import tqdm

import amass_to_g1_dataset as A


def convert(job):
    src, tgt, rel = job
    row = {"file": rel, "status": "ok", "fps": "", "frames": "", "seconds": "", "z_shift": "", "error": ""}
    t0 = time.time()
    try:
        d = np.load(src, allow_pickle=True).item()
        root_pos = np.asarray(d["root_trans"], dtype=np.float64).copy()
        root_rot = np.asarray(d["root_ori"], dtype=np.float64)
        root_rot = root_rot / np.linalg.norm(root_rot, axis=1, keepdims=True)
        dof_pos = np.asarray(d["dof_pos"], dtype=np.float64).copy()
        fps = int(d["fps"])
        n = root_pos.shape[0]
        if dof_pos.shape != (n, 29) or root_rot.shape != (n, 4):
            raise ValueError(f"unexpected shapes: dof_pos {dof_pos.shape}, root_ori {root_rot.shape}")
        if n < 2:
            raise ValueError(f"too few frames: {n}")

        z_shift = -A._lowest_point(root_pos, root_rot[:, [3, 0, 1, 2]], dof_pos)
        root_pos[:, 2] += z_shift
        root_pos[:, :2] -= root_pos[0, :2]

        fk_rot = torch.zeros((n, 4))
        fk_rot[:, -1] = 1.0
        with torch.no_grad():
            local_body_pos, _ = A._W["kin"].forward_kinematics(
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
                    "link_body_list": A._W["kin"].body_names,
                },
                f,
            )
        os.replace(tmp, tgt)
        row.update(fps=fps, frames=n, z_shift=round(z_shift, 4))
    except Exception as e:
        row["status"] = "failed"
        row["error"] = f"{type(e).__name__}: {e}".replace("\n", " ")[:500]
        traceback.print_exc()
    row["seconds"] = round(time.time() - t0, 3)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src_folder", required=True)
    p.add_argument("--tgt_folder", required=True)
    p.add_argument("--manifest", default=None, help="default: <tgt>/../manifest_phuma.csv")
    p.add_argument("--num_workers", type=int, default=6)
    args = p.parse_args()

    src_root, tgt_root = pathlib.Path(args.src_folder), pathlib.Path(args.tgt_folder)
    manifest = args.manifest or str(tgt_root.parent / "manifest_phuma.csv")
    jobs = []
    for src in sorted(src_root.rglob("*.npy")):
        rel = src.relative_to(src_root)
        jobs.append((str(src), str(tgt_root / rel.with_suffix(".pkl")), str(rel)))
    print(f"{len(jobs)} files -> {tgt_root}")

    rows = []
    with mp.get_context("spawn").Pool(args.num_workers, initializer=A._init_worker, maxtasksperchild=2000) as pool:
        for row in tqdm(pool.imap_unordered(convert, jobs, chunksize=16), total=len(jobs), mininterval=30):
            rows.append(row)
    rows.sort(key=lambda r: r["file"])
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    failed = sum(r["status"] != "ok" for r in rows)
    print(f"done: {len(rows) - failed} ok, {failed} failed, manifest {manifest}")


if __name__ == "__main__":
    main()
