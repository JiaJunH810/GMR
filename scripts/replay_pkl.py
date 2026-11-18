"""Replay GMR robot-motion pkl files in the MuJoCo viewer.

Usage:
    python scripts/replay_pkl.py --xml assets/unitree_g1/g1_mocap_29dof.xml --dataset <file.pkl | folder>

A folder is searched recursively for *.pkl. dof_pos must follow the xml's joint (qpos) order.

Keys:
    Up / Down   previous / next motion (wraps around)
    Space       pause / resume
    R           restart the current motion
    Esc         quit
"""

import argparse
import os
import pickle
import signal
import time

import mujoco
import mujoco.viewer
import numpy as np
from natsort import natsorted

KEY_UP, KEY_DOWN, KEY_SPACE, KEY_R, KEY_ESC = 265, 264, 32, 82, 256


def collect_files(path, ext):
    if os.path.isfile(path):
        return [os.path.abspath(path)]
    files = []
    for dirpath, _, names in os.walk(path):
        files += [os.path.join(dirpath, n) for n in names if n.endswith(ext)]
    return natsorted(os.path.abspath(f) for f in files)


def load_model(xml):
    """Load the xml, adding a ground plane if the model has none."""
    model = mujoco.MjModel.from_xml_path(xml)
    if any(model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE for i in range(model.ngeom)):
        return model
    spec = mujoco.MjSpec.from_file(xml)
    spec.worldbody.add_geom(
        name="replay_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.5, 0.55, 0.6, 1]
    )
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    return spec.compile()


def load_motion(path, model):
    with open(path, "rb") as f:
        m = pickle.load(f)
    dof = np.asarray(m["dof_pos"], dtype=np.float64)
    n = dof.shape[0]
    has_free = model.njnt > 0 and model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    n_dof = model.nq - 7 if has_free else model.nq
    if dof.shape[1] != n_dof:
        raise ValueError(f"dof_pos has {dof.shape[1]} columns but the xml has {n_dof} joint dofs")
    qpos = np.zeros((n, model.nq))
    if has_free:
        qpos[:, :3] = m["root_pos"]
        qpos[:, 3:7] = np.asarray(m["root_rot"])[:, [3, 0, 1, 2]]  # xyzw -> wxyz
        qpos[:, 7:] = dof
    else:
        qpos[:] = dof
    return qpos, float(m.get("fps", 30.0)), has_free


def interpolate(qpos, frame, has_free):
    """qpos at a fractional frame index: linear for positions and joints, normalized lerp for the root quaternion."""
    i = min(int(frame), len(qpos) - 1)
    j = min(i + 1, len(qpos) - 1)
    a = frame - i
    q = (1 - a) * qpos[i] + a * qpos[j]
    if has_free:
        q0, q1 = qpos[i, 3:7], qpos[j, 3:7]
        if np.dot(q0, q1) < 0:
            q1 = -q1
        quat = (1 - a) * q0 + a * q1
        q[3:7] = quat / np.linalg.norm(quat)
    return q


class Player:
    def __init__(self, files):
        self.files = files
        self.idx = 0
        self.switch = 0
        self.paused = False
        self.restart = False
        self.quit = False

    def key(self, keycode):
        if keycode == KEY_ESC:
            self.quit = True
        if keycode == KEY_UP:
            self.switch -= 1
        elif keycode == KEY_DOWN:
            self.switch += 1
        elif keycode == KEY_SPACE:
            self.paused = not self.paused
        elif keycode == KEY_R:
            self.restart = True


def play(files, root, model, load_motion, follow=True):
    """Viewer loop. load_motion(path, model) -> (qpos (T, nq), fps, has_free_joint)."""
    print(f"{len(files)} motion(s). Up/Down: previous/next, Space: pause, R: restart, Esc: quit")
    data = mujoco.MjData(model)
    player = Player(files)

    def open_motion(i):
        while True:
            path = files[i]
            try:
                qpos, fps, has_free = load_motion(path, model)
                print(f"[{i + 1}/{len(files)}] {os.path.relpath(path, root)}  ({len(qpos)} frames, {fps:.2f} fps)")
                return i, qpos, fps, has_free
            except Exception as e:
                print(f"[{i + 1}/{len(files)}] skipped {os.path.relpath(path, root)}: {e}")
                i = (i + 1) % len(files)
                if i == player.idx:
                    raise SystemExit("no loadable motion")

    player.idx, qpos, fps, has_free = open_motion(0)
    frame, t0 = 0, time.perf_counter()
    shown_text = None

    viewer = mujoco.viewer.launch_passive(model, data, key_callback=player.key)
    viewer.cam.distance = 3.0
    viewer.cam.elevation = -15
    # Ctrl+C only sets a flag: a KeyboardInterrupt raised inside the viewer's C++ calls leaves its
    # lock held and the subsequent close() hangs forever
    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    try:
        while viewer.is_running() and not stop and not player.quit:
            if player.switch:
                step, player.switch = player.switch, 0
                player.idx, qpos, fps, has_free = open_motion((player.idx + step) % len(files))
                frame, t0 = 0, time.perf_counter()
            if player.restart:
                player.restart = False
                frame, t0 = 0, time.perf_counter()
            # frame is a fractional index so that poses between the motion's samples are interpolated
            if player.paused:
                t0 = time.perf_counter() - frame / fps
            else:
                frame = (time.perf_counter() - t0) * fps
                if frame > len(qpos) - 1:
                    frame, t0 = 0, time.perf_counter()

            with viewer.lock():
                data.qpos[:] = interpolate(qpos, frame, has_free)
                mujoco.mj_forward(model, data)
                if has_free and follow:
                    viewer.cam.lookat[:] = data.qpos[:3]
            # set_texts takes the viewer lock itself; calling it inside viewer.lock() deadlocks.
            # It is also slow (~5 ms), so only refresh it when the displayed text changes.
            status = "PAUSED" if player.paused else ""
            text = f"{os.path.relpath(files[player.idx], root)}\n{int(frame) + 1}/{len(qpos)} {status}\n{fps:.2f}"
            if text != shown_text:
                shown_text = text
                viewer.set_texts(
                    (None, mujoco.mjtGridPos.mjGRID_TOPLEFT, f"motion {player.idx + 1}/{len(files)}\nframe\nfps", text)
                )
            viewer.sync()
            time.sleep(0.005)
    finally:
        viewer.close()
        # let the render thread tear down the window before the interpreter exits, otherwise it segfaults
        time.sleep(0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xml", required=True, help="robot MJCF file")
    parser.add_argument("--dataset", required=True, help="a .pkl file or a folder searched recursively for .pkl")
    parser.add_argument("--no_follow", action="store_true", help="do not move the camera with the root")
    args = parser.parse_args()

    files = collect_files(args.dataset, ".pkl")
    if not files:
        raise SystemExit(f"no .pkl files found under {args.dataset}")
    root = args.dataset if os.path.isdir(args.dataset) else os.path.dirname(args.dataset)
    play(files, root, load_model(args.xml), load_motion, follow=not args.no_follow)


if __name__ == "__main__":
    main()
