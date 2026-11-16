#!/usr/bin/env python3
"""Open-loop test client for G1 Sonic policy server with Real-Time Chunking (RTC).

Sends real video frames from a LeRobot dataset to the RTC server and compares
predicted vs ground-truth actions. No robot needed. This mirrors
``g1_sonic_test_client.py`` but drives the RTC inference path:

  * Chunk length H = ACTION_HORIZON = 24.
  * Execution horizon  s (``--execution-horizon``, "smin") = 12 -> we re-plan every
    12 executed actions (half a chunk), so consecutive chunks overlap by H - s = 12.
  * Inference delay    d (``--inference-delay``, "dinit") ~ 10 -> only affects the
    RTC soft mask (frozen-prefix length). For open-loop it is just a number; tune it
    on the real robot later.

Frame / KV cadence (server "Option C", stride-2 commit):
  * The world advances 12 actions == 1 latent frame per RTC step (24 actions == 2
    latent frames == 1 block). To keep the KV cache in-distribution the server only
    *commits* a new stride-2 block every 2nd RTC step; the alternate step reuses the
    cache and just re-plans. The client tells the server which is which via
    ``rtc_commit`` (True on even steps).
  * Images: step 0 sends 1 frame (init), every later step sends 2 frames captured
    during its 12-action window. The server buffers them and uses the last 4 on a
    commit step, so 2 RTC steps == a normal 4-frame block.

Usage:
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/serve/g1_sonic_test_client_rtc.py \
        --host localhost --port 5000 \
        --video-dir data/g1_sonic_lerobot_we-dream-release/videos/chunk-000/observation.images.head \
        --video-name episode_000001.mp4 --num-chunks 24 \
        --prompt "pick up the gray hippo toy and place it into the orange bowl" \
        --include-neck --execution-horizon 12 --inference-delay 10 --kv-scheme stride1
"""

import argparse
import logging
import os
import time
import uuid

import cv2
import numpy as np
import pyarrow.parquet as pq

import eval_utils.policy_server as policy_server
from eval_utils.policy_client import WebsocketClientPolicy

ACTION_HORIZON = 24  # H

# g1_sonic dims
STATE_DIM_DEFAULT = 43      # qpos(29) + hand_joints(14)
ACTION_DIM_DEFAULT = 78     # hand_joints(14) + token(64)
STATE_DIM_NECK = 45         # qpos(29) + hand_joints(14) + neck(2)
ACTION_DIM_NECK = 80        # hand_joints(14) + neck(2) + token(64)

CAMERA_KEY = "observation/head"


def load_all_frames(video_path: str) -> np.ndarray:
    """Load all frames from video. Returns (N, H, W, 3) uint8 RGB."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames from {video_path}")
    return np.stack(frames, axis=0)


def _log_action(actions: np.ndarray, dt: float) -> None:
    print(
        f"  Action shape: {actions.shape}, "
        f"range: [{actions.min():.4f}, {actions.max():.4f}], "
        f"time: {dt:.2f}s"
    )


def rtc_soft_mask(H: int, d: int, s: int, schedule: str = "exponential") -> np.ndarray:
    """Client-side mirror of ``WANPolicyHead._create_soft_mask`` (numpy).

    Three regions along the horizon:
      * [0, d)      frozen prefix     W=1     (prediction is strongly pulled to prev)
      * [d, H-s)    soft overlap      W in (0,1) decaying
      * [H-s, H)    free / new        W=0     (unconstrained)
    """
    mask = np.zeros(H, dtype=np.float64)
    overlap_end = H - s
    mask[:d] = 1.0
    if schedule == "hard":
        pass
    elif schedule == "linear":
        if d < overlap_end:
            idx = np.arange(d, overlap_end, dtype=np.float64)
            mask[d:overlap_end] = 1.0 - (idx - d) / (overlap_end - d)
    elif schedule == "exponential":
        if d < overlap_end:
            idx = np.arange(d, overlap_end, dtype=np.float64)
            c_i = (overlap_end - idx) / (overlap_end - d + 1)
            mask[d:overlap_end] = c_i * (np.exp(c_i) - 1) / (np.e - 1)
    return mask


def _plot_rtc_step(
    j, commit, prev_full, curr_full, gt, H, d, s, dims, dim_label, mask,
    out_path, gw, schedule,
):
    """Overlay prev->target (shifted by s), the guided prediction, and GT for a few
    action dims, with the three RTC mask regions shaded, so the guidance effect is
    directly visible: pred should hug target in the frozen region and drift free after H-s.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    overlap_end = H - s
    # target: new[0:H-s] should track prev[s:H]; trailing s entries are free (NaN => not drawn).
    target = np.full((H, curr_full.shape[1]), np.nan)
    if s < H:
        target[: H - s] = prev_full[s:H]

    x = np.arange(H)
    ncols = 3
    nplots = len(dims) + 1  # + mask panel
    nrows = int(np.ceil(nplots / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3 * nrows), squeeze=False)

    def shade(ax):
        ax.axvspan(-0.5, d - 0.5, color="tab:green", alpha=0.10)
        ax.axvspan(d - 0.5, overlap_end - 0.5, color="tab:orange", alpha=0.13)
        ax.axvspan(overlap_end - 0.5, H - 0.5, color="tab:red", alpha=0.08)
        ax.axvline(d - 0.5, color="gray", ls=":", lw=1)
        ax.axvline(overlap_end - 0.5, color="gray", ls=":", lw=1)

    for k, dim in enumerate(dims):
        ax = axes[k // ncols][k % ncols]
        shade(ax)
        ax.plot(x, target[:, dim], "--", color="tab:blue", marker="o", ms=3,
                label="prev->target (shift s)")
        ax.plot(x, curr_full[:, dim], "-", color="tab:red", marker="s", ms=3,
                label="pred (guided)")
        if gt is not None and gt.shape[0] > 0:
            ax.plot(np.arange(gt.shape[0]), gt[:, dim], ":", color="black", marker="x",
                    ms=3, label="GT")
        ax.set_title(f"dim {dim} ({dim_label(dim)})", fontsize=9)
        ax.set_xlabel("action index in horizon")
        if k == 0:
            ax.legend(fontsize=7, loc="best")

    axm = axes[len(dims) // ncols][len(dims) % ncols]
    shade(axm)
    axm.plot(x, mask, "-", color="tab:purple", marker="d", ms=3)
    axm.set_title("RTC guidance mask W_i", fontsize=9)
    axm.set_xlabel("action index")
    axm.set_ylim(-0.05, 1.05)

    for k in range(nplots, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")

    fig.suptitle(
        f"RTC step {j} (commit={commit})   H={H} d={d} s={s}   gw={gw} mask={schedule}\n"
        f"green=frozen[0,{d})   orange=soft[{d},{overlap_end})   red=free[{overlap_end},{H})",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def _plot_commit_noncommit_pair(
    j, prev_full, curr_full, gt_window, gt_world0, base_curr, s, H, dims, dim_label,
    out_path, gw,
):
    """World-coordinate overlay of a (commit C, non-commit N) pair to check the
    "re-execute the same motion" failure mode.

    C = prev commit prediction  -> world [base_curr - s, base_curr - s + H)
    N = this non-commit pred     -> world [base_curr,     base_curr + H)
    They share the world window [base_curr, base_curr - s + H). If RTC works, C's tail
    overlaps N's head there (continuation). If N just repeats C index-wise, N's curve
    will instead look like C shifted right by s (a repeat of the same shape), and the
    robot would redo the motion it already executed.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_prev = np.arange(H) + (base_curr - s)   # world idx for C
    x_curr = np.arange(H) + base_curr          # world idx for N
    x_gt = np.arange(gt_window.shape[0]) + gt_world0
    overlap_lo, overlap_hi = base_curr, base_curr - s + H  # shared world region

    ncols = 3
    nrows = int(np.ceil(len(dims) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3 * nrows), squeeze=False)

    for k, dim in enumerate(dims):
        ax = axes[k // ncols][k % ncols]
        ax.axvspan(overlap_lo - 0.5, overlap_hi - 0.5, color="tab:orange", alpha=0.10)
        # executed portions [0:s] of each chunk (what the robot actually runs)
        ax.axvspan(base_curr - s - 0.5, base_curr - 0.5, color="tab:blue", alpha=0.06)
        ax.axvspan(base_curr - 0.5, base_curr + s - 0.5, color="tab:red", alpha=0.06)
        ax.plot(x_gt, gt_window[:, dim], ":", color="black", marker="x", ms=3, label="GT")
        ax.plot(x_prev, prev_full[:, dim], "-", color="tab:blue", marker="o", ms=3,
                label="C=prev commit")
        ax.plot(x_curr, curr_full[:, dim], "-", color="tab:red", marker="s", ms=3,
                label="N=non-commit")
        ax.axvline(base_curr - 0.5, color="gray", ls="--", lw=1)
        ax.set_title(f"dim {dim} ({dim_label(dim)})", fontsize=9)
        ax.set_xlabel("world action index")
        if k == 0:
            ax.legend(fontsize=7, loc="best")

    for k in range(len(dims), nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")

    fig.suptitle(
        f"commit/non-commit pair @ non-commit step {j} (gw={gw})\n"
        f"orange=shared world window [{overlap_lo},{overlap_hi})   "
        f"blue-shade=C executed   red-shade=N executed\n"
        f"GOOD: C tail overlaps N head in orange.  BAD(repeat): N looks like C shifted right by s.",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="G1 Sonic open-loop RTC test client")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--num-chunks", type=int, default=200,
                        help="Number of RTC steps to run (each advances 12 actions).")
    parser.add_argument("--prompt", type=str, default="pour water")
    parser.add_argument("--video-dir", type=str, required=True)
    parser.add_argument("--video-name", type=str, required=True)
    parser.add_argument("--include-neck", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--action-only", action="store_true", default=True,
                        help="RTC only supports action-only inference (default on).")
    # ---- RTC knobs ----
    parser.add_argument("--execution-horizon", type=int, default=12,
                        help="s / smin: executed actions per RTC step (chunk overlap = H - s).")
    parser.add_argument("--inference-delay", type=int, default=10,
                        help="d / dinit: frozen-prefix length for the RTC soft mask.")
    parser.add_argument("--guidance-weight", type=float, default=5.0)
    parser.add_argument("--mask-schedule", type=str, default="exponential",
                        choices=["exponential", "linear", "hard"])
    # ---- guidance visualization ----
    parser.add_argument("--viz-dir", type=str, default=None,
                        help="If set, save per-step guidance plots (prev->target vs pred vs GT) here.")
    parser.add_argument("--viz-steps", type=str, default="2,3,4,5,10,11",
                        help="Comma-separated RTC step indices to plot, or 'all'.")
    parser.add_argument("--viz-dims", type=str, default=None,
                        help="Comma-separated action dims to plot. Default: auto (hand/neck/token mix).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, force=True)

    H = ACTION_HORIZON
    s = args.execution_horizon
    d = args.inference_delay
    assert 0 < d <= s <= H - d, f"RTC constraint: need 0<d<=s<=H-d, got d={d}, s={s}, H={H}"

    if args.include_neck:
        state_dim, action_dim = STATE_DIM_NECK, ACTION_DIM_NECK
        hand_slice, neck_slice, token_slice = slice(0, 14), slice(14, 16), slice(16, 80)
    else:
        state_dim, action_dim = STATE_DIM_DEFAULT, ACTION_DIM_DEFAULT
        hand_slice, neck_slice, token_slice = slice(0, 14), None, slice(14, 78)
    logging.info(f"[MODE] include_neck={args.include_neck}, state_dim={state_dim}, action_dim={action_dim}")
    logging.info(f"[RTC] H={H}, s(execution_horizon)={s}, d(inference_delay)={d}, "
                 f"guidance_weight={args.guidance_weight}, mask={args.mask_schedule}")

    # ---- guidance visualization config ----
    if args.viz_dims is not None:
        viz_dims = [int(x) for x in args.viz_dims.split(",") if x.strip() != ""]
    elif args.include_neck:
        viz_dims = [0, 3, 7, 13, 14, 15, 16, 40, 79]
    else:
        viz_dims = [0, 3, 7, 13, 16, 40, 77]
    viz_dims = [dd for dd in viz_dims if 0 <= dd < action_dim]
    if args.viz_steps.strip().lower() == "all":
        viz_steps = None  # plot every step
    else:
        viz_steps = {int(x) for x in args.viz_steps.split(",") if x.strip() != ""}

    def dim_label(dim: int) -> str:
        if dim < 14:
            return "hand"
        if args.include_neck and 14 <= dim < 16:
            return "neck"
        return "token"

    viz_mask = rtc_soft_mask(H, d, s, schedule=args.mask_schedule)
    if args.viz_dir is not None:
        os.makedirs(args.viz_dir, exist_ok=True)
        logging.info(f"[VIZ] saving guidance plots to {args.viz_dir} (dims={viz_dims})")

    client = WebsocketClientPolicy(host=args.host, port=args.port)
    metadata = client.get_server_metadata()
    logging.info(f"Server metadata: {metadata}")
    server_config = policy_server.PolicyServerConfig(**metadata)

    session_id = str(uuid.uuid4())
    logging.info(f"Session ID: {session_id}")

    video_path = os.path.join(args.video_dir, args.video_name)
    all_frames = load_all_frames(video_path)
    total_frames = all_frames.shape[0]
    logging.info(f"Total frames: {total_frames}, shape: {all_frames.shape}")

    parquet_dir = args.video_dir.replace("videos", "data").replace("/observation.images.head", "")
    parquet_name = args.video_name.replace(".mp4", ".parquet")
    parquet_path = os.path.join(parquet_dir, parquet_name)
    assert os.path.exists(parquet_path), f"Parquet not found: {parquet_path}"
    table = pq.read_table(parquet_path)
    all_states = np.array(table.column("observation.state").to_pylist(), dtype=np.float32)
    all_actions = np.array(table.column("action").to_pylist(), dtype=np.float32)
    logging.info(f"States: {all_states.shape}, Actions: {all_actions.shape}")
    assert all_states.shape[1] == state_dim, f"state dim {all_states.shape[1]} != {state_dim}"
    assert all_actions.shape[1] == action_dim, f"action dim {all_actions.shape[1]} != {action_dim}"

    def frames_for_step(j: int) -> np.ndarray:
        """Frames observed during RTC step j's 12-action window.
        Step 0 sends 1 init frame; later steps send 2 frames (mid + end)."""
        if j == 0:
            return all_frames[0]  # (H, W, 3)
        base = s * j
        idxs = [max(base - s // 2, 0), min(base, total_frames - 1)]
        return all_frames[idxs]  # (2, H, W, 3)

    def make_obs(j: int) -> dict:
        obs = {
            CAMERA_KEY: frames_for_step(j),
            "prompt": args.prompt,
            "session_id": session_id,
            # ---- inference flags ----
            "action_only_inference": True,
            "action_attend_to_noisy_video": False,
            # ---- RTC control ----
            "rtc": True,
            "rtc_commit": (j % 2 == 0),
            "inference_delay": d,
            "execution_horizon": s,
            "guidance_weight": args.guidance_weight,
            "mask_schedule": args.mask_schedule,
        }
        state_idx = min(s * j, len(all_states) - 1)
        obs["observation/qpos"] = all_states[state_idx, :29]
        obs["observation/hand_joints"] = all_states[state_idx, 29:43]
        if args.include_neck:
            obs["observation/neck"] = all_states[state_idx, 43:45]
        return obs

    all_pred, all_gt = [], []
    all_pred_exec, all_gt_exec = [], []  # only the s=12 executed portion of each chunk

    # commit vs non-commit split: commit steps are mechanically identical to the
    # original non-RTC path (fresh KV), so their L1 should match the baseline; the
    # non-commit steps re-plan from the last committed (stale) KV and rely on guidance.
    exec_c_p, exec_c_g = [], []    # executed portion (first s), commit steps
    exec_nc_p, exec_nc_g = [], []  # executed portion (first s), non-commit steps
    # full-chunk (all 24 offsets) split -> commit-only is the strict apples-to-apples
    # comparison against the original non-RTC "Overall L1" (which is also full-24).
    full_c_p, full_c_g = [], []
    full_nc_p, full_nc_g = [], []

    # ---- RTC guidance diagnostics ----
    prev_full = None                       # previous step's full 24-action prediction
    prev_commit = False                    # was the previous step a commit step?
    cont_frozen, cont_soft = [], []        # |pred - shifted_prev| (continuity to prev)
    gtreg_frozen, gtreg_soft, gtreg_free = [], [], []  # |pred - GT| per region
    # "re-execute" check: non-commit output N vs previous commit output C
    rep_shift, rep_index = [], []          # |N[0:H-s]-C[s:H]|  vs  |N[0:H-s]-C[0:H-s]|

    for j in range(args.num_chunks):
        pred_base = s * j
        if pred_base >= len(all_actions):
            logging.info(f"pred_base {pred_base} >= {len(all_actions)}, stopping at {j} steps")
            break
        commit = (j % 2 == 0)
        logging.info(f"=== RTC step {j}: base={pred_base}, commit={commit} ===")

        obs = make_obs(j)
        t0 = time.time()
        actions = client.infer(obs)
        dt = time.time() - t0
        _log_action(actions, dt)
        assert actions.shape[0] == ACTION_HORIZON, f"Expected {ACTION_HORIZON} actions, got {actions.shape[0]}"

        gt = all_actions[pred_base: pred_base + ACTION_HORIZON]
        valid = gt.shape[0]
        if valid == 0:
            logging.info("  --> GT exhausted, skipping L1")
            break
        pred_full = actions[:valid]
        l1 = float(np.mean(np.abs(pred_full - gt)))
        logging.info(f"  --> L1 (full chunk, {valid}/{H}): {l1:.6f}")
        all_pred.append(pred_full)
        all_gt.append(gt)
        if commit:
            full_c_p.append(pred_full); full_c_g.append(gt)
        else:
            full_nc_p.append(pred_full); full_nc_g.append(gt)

        # Executed portion: the first s actions we would actually commit this step.
        exec_len = min(s, valid)
        all_pred_exec.append(actions[:exec_len])
        all_gt_exec.append(all_actions[pred_base: pred_base + exec_len])
        if commit:
            exec_c_p.append(actions[:exec_len]); exec_c_g.append(all_actions[pred_base: pred_base + exec_len])
        else:
            exec_nc_p.append(actions[:exec_len]); exec_nc_g.append(all_actions[pred_base: pred_base + exec_len])

        # ---- guidance diagnostics: does the guided pred track the shifted prev? ----
        overlap_end = H - s
        if prev_full is not None:
            target = np.full_like(actions, np.nan)
            if s < H:
                target[: H - s] = prev_full[s:H]
            if d > 0:
                cont_frozen.append(np.abs(actions[:d] - target[:d]))
            if d < overlap_end:
                cont_soft.append(np.abs(actions[d:overlap_end] - target[d:overlap_end]))
            if args.viz_dir is not None and (viz_steps is None or j in viz_steps):
                out = os.path.join(args.viz_dir, f"rtc_step_{j:03d}_commit{int(commit)}.png")
                _plot_rtc_step(j, commit, prev_full, actions, gt, H, d, s,
                               viz_dims, dim_label, viz_mask, out,
                               args.guidance_weight, args.mask_schedule)
                logging.info(f"  --> saved guidance plot: {out}")
        if valid == H:  # pred-vs-GT per region (only with a full 24-step GT window)
            gtreg_frozen.append(np.abs(actions[:d] - gt[:d]))
            if d < overlap_end:
                gtreg_soft.append(np.abs(actions[d:overlap_end] - gt[d:overlap_end]))
            gtreg_free.append(np.abs(actions[overlap_end:H] - gt[overlap_end:H]))

        # ---- "re-execute the same motion" check (non-commit N vs prev commit C) ----
        if (not commit) and prev_commit and prev_full is not None and s < H:
            C, N = prev_full, actions
            rep_shift.append(np.abs(N[: H - s] - C[s:H]))   # world-continuation: want SMALL
            rep_index.append(np.abs(N[: H - s] - C[: H - s]))  # naive repeat: SMALL => N==C
            if args.viz_dir is not None and (viz_steps is None or j in viz_steps):
                lo = pred_base - s
                gt_win = all_actions[max(lo, 0): pred_base + H]
                out = os.path.join(args.viz_dir, f"rtc_pair_{j:03d}_world.png")
                _plot_commit_noncommit_pair(
                    j, C, N, gt_win, max(lo, 0), pred_base, s, H,
                    viz_dims, dim_label, out, args.guidance_weight)
                logging.info(f"  --> saved commit/non-commit pair plot: {out}")

        prev_full = actions.copy()
        prev_commit = commit

    logging.info("Sending reset...")
    client.reset({})

    def _summ(tag, pred_list, gt_list):
        if not gt_list:
            return
        gt_cat = np.concatenate(gt_list, axis=0)
        pred_cat = np.concatenate(pred_list, axis=0)
        mse = float(np.mean((gt_cat - pred_cat) ** 2))
        l1 = float(np.mean(np.abs(gt_cat - pred_cat)))
        logging.info(f"[{tag}] MSE={mse:.6f}  L1={l1:.6f}  (N={gt_cat.shape[0]})")
        l1_hand = np.mean(np.abs(gt_cat[:, hand_slice] - pred_cat[:, hand_slice]))
        l1_token = np.mean(np.abs(gt_cat[:, token_slice] - pred_cat[:, token_slice]))
        logging.info(f"[{tag}]   hand L1={l1_hand:.6f}  token L1={l1_token:.6f}")
        if neck_slice is not None:
            l1_neck = np.mean(np.abs(gt_cat[:, neck_slice] - pred_cat[:, neck_slice]))
            logging.info(f"[{tag}]   neck L1={l1_neck:.6f}")

    logging.info("========== RTC open-loop summary ==========")
    _summ("full-chunk", all_pred, all_gt)
    _summ("executed(s=%d)" % s, all_pred_exec, all_gt_exec)
    # commit steps == original path mechanics (fresh KV) -> should match baseline.
    # non-commit steps == stale-KV re-plan, guidance-dependent.
    _summ("executed COMMIT-only", exec_c_p, exec_c_g)
    _summ("executed NONCOMMIT-only", exec_nc_p, exec_nc_g)
    # full-24 commit-only: strict apples-to-apples vs original non-RTC "Overall L1".
    _summ("full-chunk COMMIT-only", full_c_p, full_c_g)
    _summ("full-chunk NONCOMMIT-only", full_nc_p, full_nc_g)

    # ---- guidance region diagnostics ----
    def _m(chunks):
        return float(np.mean(np.concatenate(chunks, axis=0))) if chunks else float("nan")

    logging.info("---------- RTC guidance regions (H=%d d=%d s=%d, gw=%g, mask=%s) ----------"
                 % (H, d, s, args.guidance_weight, args.mask_schedule))
    logging.info("continuity |pred - shifted_prev|  (should be SMALL in frozen if guidance works):")
    logging.info(f"    frozen[0,{d})     = {_m(cont_frozen):.6f}")
    logging.info(f"    soft[{d},{H - s})     = {_m(cont_soft):.6f}")
    logging.info("accuracy |pred - GT| per region:")
    logging.info(f"    frozen[0,{d})     = {_m(gtreg_frozen):.6f}")
    logging.info(f"    soft[{d},{H - s})     = {_m(gtreg_soft):.6f}")
    logging.info(f"    free[{H - s},{H})     = {_m(gtreg_free):.6f}")

    # ---- re-execute check: is non-commit N a proper world-continuation of commit C? ----
    sh, ix = _m(rep_shift), _m(rep_index)
    logging.info("---------- non-commit vs prev-commit output (re-execute check) ----------")
    logging.info(f"  world-shifted |N[0:H-s] - C[s:H]|   = {sh:.6f}  (chunk-switch JERK; SMALL = N smoothly continues C)")
    logging.info(f"  index-aligned |N[0:H-s] - C[0:H-s]| = {ix:.6f}  (N-vs-C-copy; ~0 => N repeats C, LARGE => N clearly advances)")
    if ix > 1e-9:
        logging.info(f"  ratio jerk/advance = {sh / ix:.3f}  (~0 = smooth continuation; ~1 = jerk as big as the motion; >>1 = approaching repeat)")
    logging.info("Done.")


if __name__ == "__main__":
    main()
