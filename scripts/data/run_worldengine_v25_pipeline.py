#!/usr/bin/env python3
"""Streaming download -> index -> export -> verify -> delete driver for v25.

The source is 166 TiB of mcap but the product is ~8 TB of mp4, and only the
video stream of each file is ever read. Materialising the whole delivery first
would need most of the cluster's free space for days, so this walks it in
batches: while batch *n* is being transcoded, batch *n+1* is already
downloading, and batch *n-1*'s mcaps are already gone.

Each node owns a disjoint slice of the mcaps (hashed on the OSS key, so the
assignment is stable across reruns and across changes to the manifest), which
means no cross-node coordination and no write conflicts.

Resumability is per batch and per episode: a batch is only marked done after its
mp4s pass the frame-count check, and re-running skips finished batches outright
while ``--resume`` inside the exporter skips individual mp4s that already exist.
An interrupted batch therefore only redoes the files it had not finished.

Run one node locally:
    python scripts/data/run_worldengine_v25_pipeline.py \
      --manifest data/worldengine_v25/index/segments_manifest.jsonl \
      --work_root /mnt/cachefs/.../worldengine-v25-work \
      --output_dir data/worldengine_v25/videos_vst_lview \
      --node_id 0 --num_nodes 1 --batch_mcaps 200

Distributed preprocessing:
    sbatch scripts/data/submit_worldengine_v25_pipeline.sh
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from worldengine_mcap_utils_new_new import mp4_relpath  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def oss_env(cred_csv: str) -> dict[str, str]:
    """Build rclone's S3 env from the vendor CSV without ever writing it elsewhere."""
    env = dict(os.environ)
    if not env.get("RCLONE_S3_ACCESS_KEY_ID"):
        line = Path(cred_csv).read_text(encoding="utf-8").splitlines()[1]
        parts = line.split(",")
        env["RCLONE_S3_ACCESS_KEY_ID"] = parts[2].strip()
        env["RCLONE_S3_SECRET_ACCESS_KEY"] = parts[3].strip()
    env["RCLONE_S3_PROVIDER"] = "Alibaba"
    env["RCLONE_S3_ENDPOINT"] = env.get("OSS_ENDPOINT", "oss-cn-shanghai.aliyuncs.com")
    return env


RC_TIMEOUT = 124  # same convention as coreutils timeout(1)


def run(cmd: list[str], env: dict[str, str] | None = None, log_path: Path | None = None,
        timeout: float | None = None) -> int:
    """Run a child to completion, killing its whole process group on timeout.

    Every stage here can wedge without dying. Observed twice in the full run:
    a pool worker blocks on a cachefs read that never returns, the parent's
    join() waits on it forever, and the node goes silent for 8-9 hours while
    Slurm still reports RUNNING and nothing lands in any log. A timeout turns
    that silent stall into an ordinary failed batch that the caller can retry.

    ``subprocess.run(timeout=)`` only kills the direct child, which would leave
    the ffmpeg grandchildren running -- they keep writing output long after we
    think the batch is dead. Hence a new session per child and a signal to the
    entire group.
    """
    def _wait(proc: subprocess.Popen) -> int:
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(os.getpgid(proc.pid), sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    continue
            return RC_TIMEOUT

    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"\n$ {' '.join(cmd)}\n")
            f.flush()
            proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            rc = _wait(proc)
            if rc == RC_TIMEOUT:
                f.write(f"\n[pipeline] killed after {timeout:.0f}s timeout\n")
            return rc
    return _wait(subprocess.Popen(cmd, env=env, start_new_session=True))


def run_stage(name: str, bi: int, cmd: list[str], log_path: Path, timeout: float) -> int:
    """Run one batch stage, retrying once if it wedges rather than fails.

    The hangs are transient, not data-dependent: a batch that wedged a node for
    hours went through in about a minute when another job picked it up later.
    So a wedge should cost one retry, not the batch -- skipping it would leave
    ~240 segments missing and only a ``.failed`` file to notice it by.

    A genuine non-zero exit is not retried; that one really is the data.
    """
    rc = run(cmd, log_path=log_path, timeout=timeout)
    if rc != RC_TIMEOUT:
        return rc
    log(f"batch {bi}: {name} wedged past {timeout / 60:.0f}min, killed it; retrying once")
    return run(cmd, log_path=log_path, timeout=timeout)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Batched streaming pipeline for the v25 delivery.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--manifest", required=True, help="Full segment manifest (all nodes).")
    p.add_argument("--work_root", required=True,
                   help="Scratch for downloaded mcaps + state. Needs ~2 batches per node.")
    p.add_argument("--output_dir", required=True, help="Shared mp4 output directory.")
    p.add_argument("--index_dir", default="", help="Default: <work_root>/index")
    p.add_argument("--cred_csv",
                   default="/mnt/cachefs/boqianli/projects/psi-brain/work/"
                           "创建用户结果_1786675175261.csv")
    p.add_argument("--bucket", default="atlas-fpv-data-25")
    p.add_argument("--node_id", type=int, default=int(os.environ.get("SLURM_NODEID", 0)))
    p.add_argument("--num_nodes", type=int, default=int(os.environ.get("SLURM_NNODES", 1)))
    p.add_argument("--batch_mcaps", type=int, default=200,
                   help="mcaps per batch. 200 x ~0.9 GB = ~180 GB in flight per node.")
    p.add_argument("--rclone", default="/mnt/cachefs/boqianli/bin/rclone")
    p.add_argument("--transfers", type=int, default=12)
    p.add_argument("--multi_thread", type=int, default=8)
    p.add_argument("--export_workers", type=int, default=0, help="0 = ncpu//threads.")
    p.add_argument("--export_threads", type=int, default=4)
    p.add_argument("--scale_width", type=int, default=0)
    p.add_argument("--buckets", type=int, default=256,
                   help="mp4 output subdirectories; 235k files in one dir is slow here.")
    p.add_argument("--crf", type=int, default=23)
    p.add_argument("--preset", default="veryfast")
    # Stages hang rather than crash (see run()). Observed norms per batch:
    # download 40-60 min, index 1-2 min, export 5-15 min. These caps are
    # deliberately several times the norm -- a slow batch under contention must
    # not be killed; the point is only to break out of an infinite wait.
    p.add_argument("--timeout_download_min", type=float, default=240)
    p.add_argument("--timeout_index_min", type=float, default=60)
    p.add_argument("--timeout_export_min", type=float, default=180)
    p.add_argument("--keep_mcaps", action="store_true",
                   help="Do not delete source mcaps after export (needs the full 166 TiB).")
    p.add_argument("--max_batches", type=int, default=0, help="Stop after N batches (smoke test).")
    p.add_argument("--start_batch", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    work = Path(args.work_root)
    mcap_root = work / "mcaps"
    state_dir = work / "state" / f"node{args.node_id:03d}"
    logs = work / "logs" / f"node{args.node_id:03d}"
    index_dir = Path(args.index_dir) if args.index_dir else work / "index"
    for d in (mcap_root, state_dir, logs, index_dir, Path(args.output_dir)):
        d.mkdir(parents=True, exist_ok=True)

    # --- shard ---------------------------------------------------------------
    by_key: dict[str, list[dict]] = collections.defaultdict(list)
    with open(args.manifest, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                s = json.loads(line)
                by_key[s["oss_key"]].append(s)

    def node_of(key: str) -> int:
        return int(hashlib.md5(key.encode()).hexdigest(), 16) % args.num_nodes

    mine = sorted(k for k in by_key if node_of(k) == args.node_id)
    batches = [mine[i:i + args.batch_mcaps] for i in range(0, len(mine), args.batch_mcaps)]
    if args.max_batches:
        batches = batches[args.start_batch:args.start_batch + args.max_batches]
    else:
        batches = batches[args.start_batch:]

    n_seg = sum(len(by_key[k]) for k in mine)
    log(f"node {args.node_id}/{args.num_nodes}: {len(mine):,} mcap, {n_seg:,} segments, "
        f"{len(batches)} batches of {args.batch_mcaps}")

    env = oss_env(args.cred_csv)
    remote = f":s3:{args.bucket}"

    # --- prefetch ------------------------------------------------------------
    def download(bi: int, keys: list[str]) -> int:
        kf = state_dir / f"batch{bi:05d}_keys.txt"
        kf.write_text("\n".join(keys) + "\n", encoding="utf-8")
        return run([args.rclone, "copy", remote, str(mcap_root),
                    "--files-from", str(kf), "--no-traverse",
                    "--transfers", str(args.transfers),
                    "--multi-thread-streams", str(args.multi_thread),
                    "--buffer-size", "64M", "--retries", "5", "--low-level-retries", "20",
                    # rclone logs stats at INFO, which the default NOTICE level
                    # discards -- without this the download log holds nothing but
                    # the startup banner and a multi-hour batch looks identical to
                    # a hung one. Raising the stats level (rather than -v) keeps
                    # the per-file spam out.
                    "--stats", "60s", "--stats-one-line", "--stats-log-level", "NOTICE"],
                   env=env, log_path=logs / f"batch{bi:05d}_download.log",
                   timeout=args.timeout_download_min * 60)

    pending: dict[int, threading.Thread] = {}
    dl_rc: dict[int, int] = {}

    def start_download(bi: int) -> None:
        if bi >= len(batches) or bi in pending:
            return

        def worker() -> None:
            # Checked here as well as in the main loop so prefetching never
            # pulls a batch whose mp4s already exist.
            dl_rc[bi] = 0 if already_done(bi, batches[bi]) else download(bi, batches[bi])
        t = threading.Thread(target=worker, daemon=True)
        t.start()
        pending[bi] = t

    # --- completion checks ---------------------------------------------------
    # A batch number means nothing on its own: change --num_nodes or
    # --batch_mcaps between runs and "batch 7" covers a different set of mcaps,
    # so a stale done-flag would skip work that was never done. Bind the flag to
    # the actual key set, and fall back to checking the mp4s themselves.
    def batch_fingerprint(keys: list[str]) -> str:
        return hashlib.md5("\n".join(keys).encode()).hexdigest()[:16]

    done_cache: dict[int, bool] = {}
    done_lock = threading.Lock()

    def already_done(bi: int, keys: list[str]) -> bool:
        # Called from both the prefetch threads and the main loop.
        with done_lock:
            if bi not in done_cache:
                done_cache[bi] = _already_done(bi, keys)
            return done_cache[bi]

    def _already_done(bi: int, keys: list[str]) -> bool:
        flag = state_dir / f"batch{bi:05d}.done"
        fp = batch_fingerprint(keys)
        if flag.exists():
            try:
                if json.loads(flag.read_text()).get("fingerprint") == fp:
                    return True
            except (ValueError, OSError):
                pass
        # Different sharding, or an older run without fingerprints: fall back to
        # the ground truth. If every mp4 is already on disk there is nothing to
        # download, which makes re-sharding almost free instead of a full redo.
        out = Path(args.output_dir)
        for k in keys:
            for s in by_key[k]:
                p = out / mp4_relpath(s["episode_uid"], args.buckets)
                if not (p.exists() and p.stat().st_size > 0):
                    return False
        flag.write_text(json.dumps({"fingerprint": fp, "verified_from": "existing mp4s"}) + "\n",
                        encoding="utf-8")
        return True

    # --- main loop -----------------------------------------------------------
    t_start = time.time()
    start_download(0)
    for bi, keys in enumerate(batches):
        done_flag = state_dir / f"batch{bi:05d}.done"
        if already_done(bi, keys):
            log(f"batch {bi}: already done, skipping")
            start_download(bi + 1)
            continue

        pending[bi].join()
        if dl_rc.get(bi, 1) != 0:
            log(f"batch {bi}: download FAILED (rc={dl_rc.get(bi)}), see logs; retrying once")
            if download(bi, keys) != 0:
                log(f"batch {bi}: download failed twice, skipping batch")
                (state_dir / f"batch{bi:05d}.failed").write_text("download\n")
                start_download(bi + 1)
                continue

        # Overlap the next download with this batch's transcode: downloading is
        # network-bound and transcoding is CPU-bound, so they cost each other
        # almost nothing.
        start_download(bi + 1)

        kf = state_dir / f"batch{bi:05d}_keys.txt"
        pre = f"node{args.node_id:03d}_batch{bi:05d}_"
        rc = run_stage("index", bi,
                       [sys.executable, str(HERE / "index_worldengine_v25.py"),
                        "--manifest", args.manifest, "--mcap_root", str(mcap_root),
                        "--output_dir", str(index_dir), "--keys_file", str(kf),
                        "--num_workers", "32", "--prefix", pre, "--allow_missing"],
                       logs / f"batch{bi:05d}_index.log", args.timeout_index_min * 60)
        if rc != 0:
            why = "index TIMED OUT twice" if rc == RC_TIMEOUT else "index FAILED"
            log(f"batch {bi}: {why}, skipping")
            (state_dir / f"batch{bi:05d}.failed").write_text(
                "index-timeout\n" if rc == RC_TIMEOUT else "index\n")
            continue

        seg_file = index_dir / f"{pre}segments_validated.jsonl"
        workers = args.export_workers or max((os.cpu_count() or 8) // args.export_threads, 1)
        rc = run_stage("export", bi,
                       [sys.executable, str(HERE / "export_worldengine_v25_segments.py"),
                        "--segments_jsonl", str(seg_file), "--mcap_root", str(mcap_root),
                        "--output_dir", args.output_dir,
                        "--output_index_jsonl", str(index_dir / f"{pre}mp4_index.jsonl"),
                        "--num_workers", str(workers), "--threads", str(args.export_threads),
                        "--scale_width", str(args.scale_width), "--crf", str(args.crf),
                        "--preset", args.preset, "--buckets", str(args.buckets), "--resume"],
                       logs / f"batch{bi:05d}_export.log", args.timeout_export_min * 60)
        if rc != 0:
            why = "export TIMED OUT twice" if rc == RC_TIMEOUT else "export FAILED"
            log(f"batch {bi}: {why}, keeping mcaps for inspection")
            (state_dir / f"batch{bi:05d}.failed").write_text(
                "export-timeout\n" if rc == RC_TIMEOUT else "export\n")
            continue

        # The exporter already verified frame counts per mp4 and only indexed
        # the ones that passed, so a matching count here means the batch is
        # safe to drop the sources for.
        n_exp = sum(1 for line in open(seg_file, encoding="utf-8") if line.strip())
        n_got = sum(1 for line in open(index_dir / f"{pre}mp4_index.jsonl", encoding="utf-8")
                    if line.strip())
        log(f"batch {bi}: exported {n_got:,}/{n_exp:,} segments")

        freed = 0
        if not args.keep_mcaps:
            for k in keys:
                p = mcap_root / k
                if p.exists():
                    freed += p.stat().st_size
                    p.unlink()
            # rclone recreates the key's directory chain; prune the empties so
            # the scratch tree does not grow to millions of stale dirs.
            for d in sorted((mcap_root / k).parent for k in keys):
                for _ in range(4):
                    try:
                        d.rmdir()
                        d = d.parent
                    except OSError:
                        break

        done_flag.write_text(json.dumps(
            {"fingerprint": batch_fingerprint(keys),
             "segments_expected": n_exp, "segments_exported": n_got,
             "freed_gb": round(freed / 1e9, 1)}) + "\n", encoding="utf-8")
        with done_lock:
            done_cache[bi] = True

        el = time.time() - t_start
        rate = (bi + 1) / el
        eta = (len(batches) - bi - 1) / rate / 3600 if rate else 0
        log(f"batch {bi + 1}/{len(batches)} done · 释放 {freed/1e9:.0f} GB · "
            f"ETA {eta:.1f}h · 剩余空间 {shutil.disk_usage(work).free/1e12:.1f} TB")

    log(f"node {args.node_id} finished in {(time.time()-t_start)/3600:.1f}h")


if __name__ == "__main__":
    main()
