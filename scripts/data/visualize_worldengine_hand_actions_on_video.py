#!/usr/bin/env python3
"""Visualize WorldEngine 48-D hand actions projected onto the headcam video.

The 48-D actions produced by ``extract_worldengine_hand_actions.py`` live in the
**head_cam (front camera) frame** (``/scene/head/pose`` == ``/scene/slam/camera_pose``
== the ``pelvis->head_cam`` transform), so a plain pinhole projection with the
headcam intrinsics maps them straight onto the headcam image -- no extra transform.

Intrinsics are read from each source mcap (``/headcam_original/intrinsics``) via the
``source_episode_uid`` -> ``mcap_path`` mapping in the index JSONL, so projection uses
the *real* fx/fy/cx/cy of that capture.

============================================================================
HOW THE TWO IMPORTANT EDGE CASES ARE VISUALIZED (read this!)
============================================================================
Each frame shows a per-hand status HUD (top-left for Left, top-right for Right),
and the three states are drawn DIFFERENTLY so nothing is silently dropped:

  1. MISSING (zero-filled)  -- the hand's whole 24-D is exactly 0 (invalid tracker
     / status != ACTIVE / is_quality_bad / confidence < min_confidence / outlier).
     => NOTHING is projected (0 is not a real position). The HUD prints
        "L: MISSING (zero-filled)" on a GRAY chip, and a thin gray frame border on
        that side. So a missing hand is never confused with a hand at the origin.

  2. OUT OF FOV -- the hand IS tracked (non-zero) but its projected wrist lands
     behind the camera (z<=0) or outside the image rectangle.
     => Keypoints that fall outside are NOT drawn as dots; instead the HUD prints
        "L: OUT OF FOV (behind cam)" or "L: OUT OF FOV (off-image)" on an ORANGE
        chip, and a YELLOW arrow is drawn from the image center toward the clamped
        off-screen wrist direction (for off-image; behind-camera has no direction).

  3. VALID -- non-zero and wrist projects inside the image.
     => Wrist dot + 5 fingertip dots + bones + wrist orientation axes are drawn.
        The HUD prints "L: OK" on a GREEN chip. Individual fingertips that fall
        outside the image are still skipped (can't draw off-image), which is noted
        as "(N/5 tips in frame)" in the HUD.

A frame-level counter (printed to stdout per episode) reports how many frames each
hand spent in each state, so you can quantify missing/out-of-FOV rates.
============================================================================

Usage:
    python scripts/data/visualize_worldengine_hand_actions_on_video.py \
      --dataset_root data/worldengine_hand_pretrain_lerobot \
      --index_jsonl  data/worldengine/index/worldengine_index_mp4.jsonl \
      --output_dir   data/worldengine_hand_viz \
      --num_episodes 2 --max_frames 300
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import worldengine_mcap_utils as wu

# ---- 48-D layout (identical to EgoDex / EgoVerse) --------------------------
# Per hand 24D: wrist_pos(3) + wrist_rot6d(6) + 5 * fingertip(3)
LEFT_WRIST = (0, 3)
LEFT_ROT6D = (3, 9)
LEFT_TIPS = [(9, 12), (12, 15), (15, 18), (18, 21), (21, 24)]
RIGHT_WRIST = (24, 27)
RIGHT_ROT6D = (27, 33)
RIGHT_TIPS = [(33, 36), (36, 39), (39, 42), (42, 45), (45, 48)]

COLOR_LEFT_WRIST = (0, 255, 0)    # green (BGR)
COLOR_RIGHT_WRIST = (255, 0, 0)   # blue (BGR)
FINGERTIP_COLORS = [
    (238, 130, 238),  # thumb  - violet
    (255, 99, 71),    # index  - tomato
    (230, 245, 250),  # middle - pale
    (173, 255, 47),   # ring   - green-yellow
    (191, 152, 0),    # pinky  - light blue
]
TIP_NAMES = ["thumb", "index", "middle", "ring", "pinky"]

# HUD state colors (BGR)
CHIP_OK = (60, 180, 60)
CHIP_MISSING = (130, 130, 130)
CHIP_OOF = (0, 165, 255)

# Per-hand wrist-frame fix presets (must match extract_worldengine_hand_actions.py).
RFIX_PRESETS = {
    "none": np.eye(3),
    "x180": np.diag([1.0, -1.0, -1.0]),
    "y180": np.diag([-1.0, 1.0, -1.0]),
    "z180": np.diag([-1.0, -1.0, 1.0]),
}


def project(points_3d: np.ndarray, K: np.ndarray,
            dist: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Project Nx3 camera-frame points -> (uv Nx2, in_front Nbool).

    If ``dist`` (Brown-Conrady [k1,k2,p1,p2]) is given, applies distortion via
    cv2.projectPoints; otherwise plain pinhole. Distortion is ~20px mid-frame on
    this headcam, larger near the periphery.
    """
    z = points_3d[:, 2]
    in_front = z > 1e-3
    uv = np.full((len(points_3d), 2), np.nan)
    if in_front.any():
        p = points_3d[in_front]
        if dist is not None:
            out, _ = cv2.projectPoints(p.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                       K, np.asarray(dist, dtype=np.float64))
            uv[in_front] = out.reshape(-1, 2)
        else:
            uv[in_front, 0] = K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2]
            uv[in_front, 1] = K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]
    return uv, in_front


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    a1 = rot6d[:3].astype(np.float64)
    a2 = rot6d[3:6].astype(np.float64)
    n1 = np.linalg.norm(a1)
    if n1 < 1e-8:
        return np.eye(3)
    b1 = a1 / n1
    b2 = a2 - np.dot(b1, a2) * b1
    n2 = np.linalg.norm(b2)
    if n2 < 1e-8:
        return np.eye(3)
    b2 = b2 / n2
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def in_bounds(pt, w, h) -> bool:
    return 0 <= pt[0] < w and 0 <= pt[1] < h


def hand_keypoints(action: np.ndarray, wrist_sl, tip_sls) -> np.ndarray:
    pts = np.zeros((6, 3), dtype=np.float32)
    pts[0] = action[wrist_sl[0]:wrist_sl[1]]
    for i, (s, e) in enumerate(tip_sls):
        pts[i + 1] = action[s:e]
    return pts


def draw_chip(frame, text, color, anchor="left", line=0):
    """Draw a status chip in a corner. anchor='left' or 'right'."""
    h, w = frame.shape[:2]
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    pad = 6
    y0 = 12 + line * (th + 2 * pad + 6)
    if anchor == "left":
        x0 = 12
    else:
        x0 = w - tw - 2 * pad - 12
    cv2.rectangle(frame, (x0, y0), (x0 + tw + 2 * pad, y0 + th + 2 * pad), color, -1)
    cv2.putText(frame, text, (x0 + pad, y0 + th + pad - 1), font, scale,
                (255, 255, 255), thick, cv2.LINE_AA)


def draw_edge_arrow(frame, wrist_uv, color=(0, 255, 255)):
    """Arrow from image center toward an off-image (but in-front) wrist."""
    h, w = frame.shape[:2]
    center = np.array([w / 2.0, h / 2.0])
    d = wrist_uv - center
    n = np.linalg.norm(d)
    if n < 1e-6:
        return
    d = d / n
    # Clamp the ray to the image rectangle margin.
    margin = 40
    tx = ((w - margin) / 2.0) / abs(d[0]) if abs(d[0]) > 1e-6 else 1e9
    ty = ((h - margin) / 2.0) / abs(d[1]) if abs(d[1]) > 1e-6 else 1e9
    t = min(tx, ty)
    tip = (center + d * t).astype(int)
    cv2.arrowedLine(frame, (int(center[0]), int(center[1])), tuple(tip), color, 3,
                    cv2.LINE_AA, tipLength=0.3)


def draw_wrist_axes(frame, wrist_3d, R, K, dist=None, length=0.05):
    h, w = frame.shape[:2]
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # x=red, y=green, z=blue
    o_uv, o_front = project(wrist_3d.reshape(1, 3), K, dist)
    if not o_front[0] or not in_bounds(o_uv[0], w, h):
        return
    origin = o_uv[0].astype(int)
    for i in range(3):
        ep = (wrist_3d + R[:, i] * length).reshape(1, 3)
        e_uv, e_front = project(ep, K, dist)
        if not e_front[0]:
            continue
        e = e_uv[0].astype(int)
        cv2.line(frame, tuple(origin), tuple(e), colors[i], 3, cv2.LINE_AA)


def classify_and_draw(frame, action, wrist_sl, rot_sl, tip_sls, wrist_color,
                      side_label, K, anchor, dist=None, r_fix=None) -> str:
    """Draw one hand and return its state string for counting."""
    h, w = frame.shape[:2]
    hand24 = action[wrist_sl[0]:tip_sls[-1][1]]

    # State 1: MISSING (zero-filled)
    if np.all(hand24 == 0):
        draw_chip(frame, f"{side_label}: MISSING (zero-filled)", CHIP_MISSING, anchor)
        # gray side border
        bx = 0 if anchor == "left" else w - 8
        cv2.rectangle(frame, (bx, 0), (bx + 8, h), CHIP_MISSING, -1)
        return "missing"

    pts = hand_keypoints(action, wrist_sl, tip_sls)
    uv, in_front = project(pts, K, dist)
    wrist_uv, wrist_front = uv[0], in_front[0]

    # State 2: OUT OF FOV (tracked but wrist behind cam or off-image)
    if not wrist_front:
        draw_chip(frame, f"{side_label}: OUT OF FOV (behind cam)", CHIP_OOF, anchor)
        return "oof_behind"
    if not in_bounds(wrist_uv, w, h):
        draw_chip(frame, f"{side_label}: OUT OF FOV (off-image)", CHIP_OOF, anchor)
        draw_edge_arrow(frame, wrist_uv)
        return "oof_offimage"

    # State 3: VALID -- draw bones, tips, wrist, axes
    tips_in = 0
    for i, (s, e) in enumerate(tip_sls):
        tip_uv, tip_front = uv[i + 1], in_front[i + 1]
        if tip_front and in_bounds(tip_uv, w, h):
            cv2.line(frame, tuple(wrist_uv.astype(int)), tuple(tip_uv.astype(int)),
                     FINGERTIP_COLORS[i], 2, cv2.LINE_AA)
            cv2.circle(frame, tuple(tip_uv.astype(int)), 6, FINGERTIP_COLORS[i], -1, cv2.LINE_AA)
            tips_in += 1
    cv2.circle(frame, tuple(wrist_uv.astype(int)), 8, wrist_color, -1, cv2.LINE_AA)
    R = rot6d_to_matrix(action[rot_sl[0]:rot_sl[1]])
    if r_fix is not None:
        R = R @ r_fix
    draw_wrist_axes(frame, pts[0], R, K, dist)
    draw_chip(frame, f"{side_label}: OK ({tips_in}/5 tips in frame)", CHIP_OK, anchor)
    return "ok"


def load_uid_to_mcap(index_jsonl: str | None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not index_jsonl:
        return mapping
    with open(index_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            uid, mcap = rec.get("episode_uid"), rec.get("mcap_path")
            if uid and mcap:
                mapping[uid] = mcap
    return mapping


def process_episode(dataset_root: Path, ep_idx: int, output_dir: Path, max_frames: int,
                    uid_to_mcap: dict[str, str], default_K: np.ndarray | None,
                    use_distortion: bool = False,
                    r_fix_left: np.ndarray | None = None,
                    r_fix_right: np.ndarray | None = None,
                    start_frame: int = 0):
    chunk = ep_idx // 1000
    pq_path = dataset_root / f"data/chunk-{chunk:03d}/episode_{ep_idx:06d}.parquet"
    vid_path = dataset_root / f"videos/chunk-{chunk:03d}/observation.images.front/episode_{ep_idx:06d}.mp4"
    if not pq_path.exists():
        print(f"  [skip] parquet not found: {pq_path}")
        return
    real_vid = vid_path.resolve()
    if not real_vid.exists():
        print(f"  [skip] video not found: {vid_path}")
        return

    df = pd.read_parquet(pq_path)
    actions = np.array(df["action"].tolist(), dtype=np.float32)
    src_uid = df["source_episode_uid"].iloc[0] if "source_episode_uid" in df.columns else None

    # Resolve intrinsics from the source mcap; fall back to default.
    K = default_K
    intr = None
    src = uid_to_mcap.get(src_uid) if src_uid else None
    if src and Path(src).exists():
        intr = wu.read_camera_intrinsics(src, video_topic=wu.DEFAULT_VIDEO_TOPIC)
        if intr:
            K = np.array([[intr["fx"], 0, intr["cx"]],
                          [0, intr["fy"], intr["cy"]], [0, 0, 1]], dtype=np.float64)

    cap = cv2.VideoCapture(str(real_vid))
    if not cap.isOpened():
        print(f"  [skip] cannot open video: {real_vid}")
        return
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    if K is None:
        print("  [skip] no intrinsics (no source mcap and no --default_fx)")
        cap.release()
        return
    # default_K has no principal point; place it at the (downscaled) image center.
    if intr is None:
        K = K.copy()
        K[0, 2] = vw / 2.0
        K[1, 2] = vh / 2.0
    # Scale intrinsics if the exported video resolution differs from the intrinsics'.
    intr_w = intr["width"] if intr else vw
    scale = 1.0
    if intr_w > 0 and intr_w != vw:
        scale = vw / intr_w
        K = K.copy()
        K[0, 0] *= scale; K[0, 2] *= scale; K[1, 1] *= scale; K[1, 2] *= scale
    # Distortion coeffs (Brown-Conrady) only used if --distortion; scale-invariant.
    dist = np.array(intr["dist"], dtype=np.float64) if (use_distortion and intr) else None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = max(0, start_frame)
    end = min(len(actions), total_frames, start + max_frames)
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    suffix = f"_f{start}" if start > 0 else ""
    out_path = output_dir / f"episode_{ep_idx:06d}_hand_viz{suffix}.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (vw, vh))

    counts = {"left": {}, "right": {}}
    for fi in range(start, end):
        ret, frame = cap.read()
        if not ret:
            break
        a = actions[fi]
        sl = classify_and_draw(frame, a, LEFT_WRIST, LEFT_ROT6D, LEFT_TIPS,
                               COLOR_LEFT_WRIST, "L", K, "left", dist, r_fix_left)
        sr = classify_and_draw(frame, a, RIGHT_WRIST, RIGHT_ROT6D, RIGHT_TIPS,
                               COLOR_RIGHT_WRIST, "R", K, "right", dist, r_fix_right)
        counts["left"][sl] = counts["left"].get(sl, 0) + 1
        counts["right"][sr] = counts["right"].get(sr, 0) + 1
        cv2.putText(frame, f"ep={ep_idx} f={fi}/{end}", (12, vh - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(frame)

    cap.release()
    writer.release()
    print(f"  [done] {out_path.name} ({end - start} frames @[{start},{end}), {vw}x{vh}, "
          f"dist={'on' if dist is not None else 'off'})")
    print(f"         L states: {counts['left']}")
    print(f"         R states: {counts['right']}")


def main():
    ap = argparse.ArgumentParser(
        description="Visualize WorldEngine 48-D hand actions on the headcam video.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--dataset_root", required=True, help="LeRobot dataset root.")
    ap.add_argument("--index_jsonl", default=None,
                    help="Index JSONL (episode_uid -> mcap_path) to read real intrinsics.")
    ap.add_argument("--output_dir", required=True, help="Output dir for viz MP4s.")
    ap.add_argument("--num_episodes", type=int, default=2)
    ap.add_argument("--max_frames", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--episode_ids", type=int, nargs="*", default=None)
    ap.add_argument("--default_fx", type=float, default=None,
                    help="Fallback intrinsics (assumes cx,cy at image center) if no mcap.")
    ap.add_argument("--start_frame", type=int, default=0,
                    help="First frame index to render (e.g. jump to a missing/OOF segment).")
    ap.add_argument("--distortion", action="store_true",
                    help="Apply Brown-Conrady distortion in projection (else plain pinhole).")
    ap.add_argument("--left_rfix", choices=list(RFIX_PRESETS), default="none",
                    help="Apply a local wrist-frame fix to the LEFT wrist AXES (viz only) to "
                    "test rot6d convention alignment. Does not change keypoint positions.")
    ap.add_argument("--right_rfix", choices=list(RFIX_PRESETS), default="none",
                    help="Same as --left_rfix for the RIGHT wrist axes.")
    args = ap.parse_args()

    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    info_path = dataset_root / "meta" / "info.json"
    total = (json.load(open(info_path))["total_episodes"] if info_path.exists()
             else len(list(dataset_root.glob("data/chunk-*/episode_*.parquet"))))

    uid_to_mcap = load_uid_to_mcap(args.index_jsonl)
    default_K = None
    if args.default_fx:
        default_K = np.array([[args.default_fx, 0, 0], [0, args.default_fx, 0], [0, 0, 1]],
                             dtype=np.float64)  # cx,cy filled at runtime via width

    if args.episode_ids is not None:
        episode_ids = args.episode_ids
    else:
        random.seed(args.seed)
        episode_ids = sorted(random.sample(range(total), min(args.num_episodes, total)))

    r_fix_left = RFIX_PRESETS[args.left_rfix]
    r_fix_right = RFIX_PRESETS[args.right_rfix]

    print(f"Dataset:   {dataset_root}\nEpisodes:  {total}  selected={episode_ids}")
    print(f"Intrinsics source: {'mcap via index' if uid_to_mcap else 'default_fx'}")
    print(f"distortion={'on' if args.distortion else 'off'}  "
          f"left_rfix={args.left_rfix} right_rfix={args.right_rfix}")
    print("Legend: GREEN=OK  GRAY=MISSING(zero-filled)  ORANGE=OUT-OF-FOV  yellow arrow=off-image direction\n")

    for ep in episode_ids:
        print(f"Processing episode {ep}...")
        process_episode(dataset_root, ep, output_dir, args.max_frames, uid_to_mcap, default_K,
                        use_distortion=args.distortion, r_fix_left=r_fix_left,
                        r_fix_right=r_fix_right, start_frame=args.start_frame)

    print(f"\nDone. Visualizations -> {output_dir}")


if __name__ == "__main__":
    main()
