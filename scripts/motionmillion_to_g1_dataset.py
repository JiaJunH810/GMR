"""Batch-retarget MotionMillion 272-dim motions (.npy) to Unitree G1 pkl files, mirroring the source layout.

Each .npy is decoded to SMPL-X in memory (motionmillion_to_smplx.to_smplx) and retargeted with the same
pipeline as amass_to_g1_dataset.py; no intermediate SMPL-X files are written. A 1 s warm-up from an
arms-down pose is prepended before retargeting and dropped afterwards (see motionmillion_to_smplx.add_warmup).

Usage:
    python scripts/motionmillion_to_g1_dataset.py \
        --src_folder /home/eai/Desktop/dataset/SMPL/MotionMillion/motion_272rpr \
        --tgt_folder /home/eai/Desktop/dataset/g1_29dof/pkl/MotionMillion
"""

import argparse
import csv
import multiprocessing as mp
import os
import random
import time

import amass_to_g1_dataset as A  # sets the single-thread env vars before numpy/torch load
from tqdm import tqdm

_P = {}


def _init_worker():
    A._init_worker()
    from motionmillion_to_smplx import rest_pelvis

    _P["pelvis0"] = rest_pelvis()


def process(job):
    src, tgt, rel = job
    from motionmillion_to_smplx import FPS, add_warmup, to_smplx

    try:
        d = add_warmup(to_smplx(src, _P["pelvis0"]), FPS)
    except Exception as e:
        return {"file": rel, "status": "failed", "src_fps": "", "fps": "", "frames": "", "seconds": 0,
                "z_shift": "", "error": f"{type(e).__name__}: {e}".replace("\n", " ")[:500]}
    return A.retarget_to_pkl(d, tgt, rel, warmup_frames=FPS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src_folder", required=True)
    p.add_argument("--tgt_folder", required=True)
    p.add_argument("--manifest", default=None, help="default: <tgt_folder>/../manifest_motionmillion.csv")
    p.add_argument("--num_workers", type=int, default=12)
    p.add_argument("--override", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="process only the first N files (for testing)")
    args = p.parse_args()

    src_root = os.path.abspath(args.src_folder)
    tgt_root = os.path.abspath(args.tgt_folder)
    manifest = args.manifest or os.path.join(os.path.dirname(tgt_root), "manifest_motionmillion.csv")

    jobs = []
    for dirpath, _, files in os.walk(src_root):
        for fn in sorted(files):
            if not fn.endswith(".npy"):
                continue
            src = os.path.join(dirpath, fn)
            rel = os.path.relpath(src, src_root)
            tgt = os.path.join(tgt_root, rel[: -len(".npy")] + ".pkl")
            if args.override or not os.path.exists(tgt):
                jobs.append((src, tgt, rel))
    random.Random(0).shuffle(jobs)
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"{len(jobs)} files to process with {args.num_workers} workers -> {tgt_root}", flush=True)

    os.makedirs(os.path.dirname(manifest), exist_ok=True)
    new = not os.path.exists(manifest) or os.path.getsize(manifest) == 0
    fields = ["file", "status", "src_fps", "fps", "frames", "seconds", "z_shift", "error"]
    n_fail, t0 = 0, time.time()
    with open(manifest, "a", newline="") as mf, mp.get_context("spawn").Pool(
        args.num_workers, initializer=_init_worker, maxtasksperchild=500
    ) as pool:
        w = csv.DictWriter(mf, fieldnames=fields)
        if new:
            w.writeheader()
        for i, row in enumerate(tqdm(pool.imap_unordered(process, jobs, chunksize=4), total=len(jobs),
                                     mininterval=60, smoothing=0.05)):
            w.writerow(row)
            if row["status"] != "ok":
                n_fail += 1
                tqdm.write(f"[failed] {row['file']}: {row['error']}")
            if i % 200 == 0:
                mf.flush()
    print(f"done: {len(jobs) - n_fail} ok, {n_fail} failed in {(time.time() - t0) / 3600:.1f} h. "
          f"manifest: {manifest}", flush=True)


if __name__ == "__main__":
    main()
