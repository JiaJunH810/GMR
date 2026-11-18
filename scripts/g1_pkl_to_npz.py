"""Convert GMR Unitree G1 pkl motions to BeyondMimic training npz, without Isaac Sim.

Output matches tg2.0_mimic/scripts/csv_to_npz.py (G1_CYLINDER_CFG):
    fps (1,), joint_pos / joint_vel (T, 29), body_pos_w / body_quat_w (T, 30, 3|4),
    body_lin_vel_w / body_ang_vel_w (T, 30, 3)
in Isaac Lab articulation order (breadth-first over the kinematic tree, fixed links merged into their
parent), quaternions wxyz, body velocities at the (merged) center of mass as Isaac Lab reports them.
joint_names and body_names are stored as extra keys.

Same processing as csv_to_npz.py: resample to --output_fps with lerp/slerp, root/joint velocities by
np.gradient, root angular velocity by central SO(3) differences, and the root velocity written as the
pelvis center-of-mass velocity (write_root_state_to_sim semantics). Body poses/velocities are then
computed analytically with MuJoCo instead of being read back from Isaac Sim. Computation is float64
(stored as float32), so the slerp does not hit csv_to_npz's float32 freeze (see quat_slerp).

Usage:
    python scripts/g1_pkl_to_npz.py --input <file.pkl | folder> --output <file.npz | folder>
A folder is searched recursively and its layout is mirrored in the output folder.
"""

import argparse
import multiprocessing as mp
import os
import pickle
import time

import mujoco
import numpy as np
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_XML = os.path.join(HERE, "..", "assets", "unitree_g1", "g1_mocap_29dof.xml")

_W = {}


# ---------------------------------------------------------------- quaternion helpers (wxyz)
def quat_mul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        -1,
    )


def quat_conjugate(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def axis_angle_from_quat(q, eps=1e-6):
    """Same as isaaclab.utils.math.axis_angle_from_quat."""
    q = q * (1.0 - 2.0 * (q[..., 0:1] < 0.0))
    mag = np.linalg.norm(q[..., 1:], axis=-1)
    half_angle = np.arctan2(mag, q[..., 0])
    angle = 2.0 * half_angle
    small = np.abs(angle) <= eps
    safe = np.where(small, 1.0, angle)
    sin_half_over_angle = np.where(small, 0.5 - angle * angle / 48, np.sin(half_angle) / safe)
    return q[..., 1:4] / sin_half_over_angle[..., None]


def quat_slerp(q1, q2, tau):
    """Vectorized isaaclab.utils.math.quat_slerp (Isaac Lab 2.3.2), incl. its early returns, in float64.

    csv_to_npz.py runs it on float32, where the |dot| ~ 1 early return fires for any rotation below ~0.1 deg
    between input frames and freezes the root orientation (13% of frames on a typical AMASS clip), which
    then shows up as spikes in the angular velocity. The float64 tolerance avoids that.
    """
    eps4 = np.finfo(np.float64).eps * 4.0
    tau = tau[:, None]
    q2_in = q2
    d = np.sum(q1 * q2, -1, keepdims=True)
    q2 = np.where(d < 0.0, -q2, q2)
    keep_q1 = np.abs(np.abs(d) - 1.0) < eps4
    d = np.abs(d)
    angle = np.arccos(np.clip(d, -1.0, 1.0))
    keep_q1 |= np.abs(angle) < eps4
    safe_sin = np.where(keep_q1, 1.0, np.sin(angle))
    out = (q1 * np.sin((1.0 - tau) * angle) + q2 * np.sin(tau * angle)) / safe_sin
    out = np.where(keep_q1, q1, out)
    out = np.where(tau == 0.0, q1, out)
    return np.where(tau == 1.0, q2_in, out)


# ---------------------------------------------------------------- robot model
def isaac_layout(model):
    """Breadth-first link order (Isaac/PhysX articulation order), joints of those links, merged COM offsets."""
    is_link = [b == 1 or model.body_jntnum[b] > 0 for b in range(model.nbody)]
    owner = list(range(model.nbody))
    for b in range(1, model.nbody):
        p = b
        while not is_link[p]:
            p = model.body_parentid[p]
        owner[b] = p
    links = [b for b in range(1, model.nbody) if is_link[b]]
    children = {b: [c for c in links if c != 1 and owner[model.body_parentid[c]] == b] for b in links}
    order, queue = [], [1]
    while queue:
        b = queue.pop(0)
        order.append(b)
        queue += children[b]

    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    com_local = np.zeros((len(order), 3))
    for k, b in enumerate(order):
        members = [c for c in range(1, model.nbody) if owner[c] == b]
        mass = model.body_mass[members]
        com_w = (mass[:, None] * data.xipos[members]).sum(0) / mass.sum()
        com_local[k] = data.xmat[b].reshape(3, 3).T @ (com_w - data.xpos[b])

    joint_ids = [model.body_jntadr[b] for b in order[1:]]
    return {
        "body_ids": np.array(order),
        "body_names": [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in order],
        "joint_names": [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joint_ids],
        "isaac_from_mj": np.array([model.jnt_qposadr[j] - 7 for j in joint_ids]),
        "com_local": com_local,
    }


def _init_worker(xml):
    model = mujoco.MjModel.from_xml_path(xml)
    if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE or model.nq != 36:
        raise ValueError(f"{xml}: expected a floating-base 29-DoF G1 (nq=36), got nq={model.nq}")
    _W.update(model=model, data=mujoco.MjData(model), layout=isaac_layout(model))


# ---------------------------------------------------------------- conversion
def resample(root_pos, root_quat, dof_pos, input_fps, output_fps):
    """Same frame blending as csv_to_npz.MotionLoader._interpolate_motion."""
    n = root_pos.shape[0]
    duration = (n - 1) / input_fps
    times = np.arange(0, duration, 1.0 / output_fps)
    phase = times / duration
    i0 = np.floor(phase * (n - 1)).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    blend = phase * (n - 1) - i0
    lerp = lambda a: a[i0] * (1 - blend[:, None]) + a[i1] * blend[:, None]  # noqa: E731
    return lerp(root_pos), quat_slerp(root_quat[i0], root_quat[i1], blend), lerp(dof_pos)


def so3_derivative(quats, dt):
    q_rel = quat_mul(quats[2:], quat_conjugate(quats[:-2]))
    omega = axis_angle_from_quat(q_rel) / (2.0 * dt)
    return np.concatenate([omega[:1], omega, omega[-1:]], 0)


def convert(pkl_path, output_fps):
    model, data, L = _W["model"], _W["data"], _W["layout"]
    with open(pkl_path, "rb") as f:
        m = pickle.load(f)
    input_fps = float(m["fps"])
    root_pos = np.asarray(m["root_pos"], dtype=np.float64)
    root_quat = np.asarray(m["root_rot"], dtype=np.float64)[:, [3, 0, 1, 2]]
    dof_pos = np.asarray(m["dof_pos"], dtype=np.float64)
    if root_pos.shape[0] < 2:
        raise ValueError(f"only {root_pos.shape[0]} input frame(s)")

    dt = 1.0 / output_fps
    root_pos, root_quat, dof_pos = resample(root_pos, root_quat, dof_pos, input_fps, output_fps)
    T = root_pos.shape[0]
    if T < 3:
        raise ValueError(f"only {T} frame(s) after resampling to {output_fps} fps")
    root_lin_vel = np.gradient(root_pos, dt, axis=0)
    root_ang_vel = so3_derivative(root_quat, dt)
    dof_vel = np.gradient(dof_pos, dt, axis=0)

    ids, com_local = L["body_ids"], L["com_local"]
    nb = len(ids)
    body_pos = np.zeros((T, nb, 3))
    body_quat = np.zeros((T, nb, 4))
    body_lin_vel = np.zeros((T, nb, 3))
    body_ang_vel = np.zeros((T, nb, 3))
    for t in range(T):
        data.qpos[:3] = root_pos[t]
        data.qpos[3:7] = root_quat[t]
        data.qpos[7:] = dof_pos[t]
        mujoco.mj_kinematics(model, data)
        R0 = data.xmat[1].reshape(3, 3)
        w = root_ang_vel[t]
        # the written root velocity is the pelvis COM velocity; MuJoCo's free joint wants the frame origin's
        data.qvel[:3] = root_lin_vel[t] - np.cross(w, R0 @ com_local[0])
        data.qvel[3:6] = R0.T @ w
        data.qvel[6:] = dof_vel[t]
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        # cvel = [angular, linear] at the subtree COM of the root, in world coordinates
        cvel = data.cvel[ids]
        xmat = data.xmat[ids].reshape(nb, 3, 3)
        com_w = data.xpos[ids] + np.einsum("bij,bj->bi", xmat, com_local)
        body_pos[t] = data.xpos[ids]
        body_quat[t] = data.xquat[ids]
        body_ang_vel[t] = cvel[:, :3]
        body_lin_vel[t] = cvel[:, 3:] + np.cross(cvel[:, :3], com_w - data.subtree_com[1])

    f32 = lambda a: a.astype(np.float32)  # noqa: E731
    return {
        "fps": np.array([output_fps]),
        "joint_pos": f32(dof_pos[:, L["isaac_from_mj"]]),
        "joint_vel": f32(dof_vel[:, L["isaac_from_mj"]]),
        "body_pos_w": f32(body_pos),
        "body_quat_w": f32(body_quat),
        "body_lin_vel_w": f32(body_lin_vel),
        "body_ang_vel_w": f32(body_ang_vel),
        "joint_names": np.array(L["joint_names"]),
        "body_names": np.array(L["body_names"]),
    }


def process(job):
    src, dst, output_fps = job
    t0 = time.time()
    try:
        out = convert(src, output_fps)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst[: -len(".npz")] + ".tmp.npz"
        np.savez(tmp, **out)
        os.replace(tmp, dst)
        return src, None, out["joint_pos"].shape[0], time.time() - t0
    except Exception as e:
        return src, f"{type(e).__name__}: {e}", 0, time.time() - t0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="a .pkl file or a folder searched recursively for .pkl")
    p.add_argument("--output", required=True, help="output .npz file (single input) or folder (mirrors input layout)")
    p.add_argument("--output_fps", type=int, default=50)
    p.add_argument("--xml", default=DEFAULT_XML, help="G1 MJCF used for forward kinematics")
    p.add_argument("--num_workers", type=int, default=max(1, min(24, mp.cpu_count() - 2)))
    p.add_argument("--override", action="store_true")
    args = p.parse_args()

    if os.path.isfile(args.input):
        dst = args.output if args.output.endswith(".npz") else os.path.join(
            args.output, os.path.basename(args.input)[: -len(".pkl")] + ".npz"
        )
        _init_worker(args.xml)
        src, err, frames, _ = process((os.path.abspath(args.input), os.path.abspath(dst), args.output_fps))
        if err:
            raise SystemExit(f"failed: {err}")
        print(f"saved {dst} ({frames} frames @ {args.output_fps} fps)")
        return

    src_root, dst_root = os.path.abspath(args.input), os.path.abspath(args.output)
    jobs = []
    for dirpath, _, names in os.walk(src_root):
        for n in sorted(names):
            if n.endswith(".pkl"):
                src = os.path.join(dirpath, n)
                dst = os.path.join(dst_root, os.path.relpath(src, src_root)[: -len(".pkl")] + ".npz")
                if args.override or not os.path.exists(dst):
                    jobs.append((src, dst, args.output_fps))
    print(f"{len(jobs)} file(s) to convert with {args.num_workers} workers -> {dst_root}")
    if not jobs:
        return

    failed = []
    with mp.get_context("spawn").Pool(args.num_workers, initializer=_init_worker, initargs=(args.xml,)) as pool:
        for src, err, _, _ in tqdm(pool.imap_unordered(process, jobs, chunksize=4), total=len(jobs), smoothing=0.05):
            if err:
                failed.append((os.path.relpath(src, src_root), err))
                tqdm.write(f"[failed] {failed[-1][0]}: {err}")
    log = os.path.join(dst_root, "..", "npz_failed.txt")
    if failed:
        with open(log, "w") as f:
            f.writelines(f"{s}\t{e}\n" for s, e in failed)
    print(f"done: {len(jobs) - len(failed)} ok, {len(failed)} failed" + (f" (listed in {os.path.abspath(log)})" if failed else ""))


if __name__ == "__main__":
    main()
