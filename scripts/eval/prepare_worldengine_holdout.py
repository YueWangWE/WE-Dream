#!/usr/bin/env python3
"""Build session-disjoint WE-v25 validation windows without touching training data.

One seeded, uniform 96-action/33-video-frame window per held-out episode by
default. Weighting by eligible start count estimates a uniform-window loss over
the entire held-out pool. Latents come directly from the original LAM parquet,
with exact (episode_uid, src_frame_idx) joins, never positional guesses.
"""

import argparse
import bisect
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import threading
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def stable_seed(seed, *parts):
    return int.from_bytes(hashlib.sha256(json.dumps([seed, *parts]).encode()).digest()[:8], 'little') % (2**31)


def read_index(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    result = {r['episode_uid']: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f'Duplicate episode IDs in {path}')
    return result


def build_split(args):
    full = read_index(args.index)
    subsets, audit = {}, {}
    full_sessions = Counter(r['session'] for r in full.values())
    for tag in ('3kh', '8kh', '18kh'):
        path = args.subsets/f'subset_{tag}.jsonl'
        rows = read_index(path)
        if not rows.keys() <= full.keys():
            raise ValueError(f'{tag}: episodes missing from full index')
        if any(r != full[uid] for uid, r in rows.items()):
            raise ValueError(f'{tag}: records differ from full index')
        sessions = Counter(r['session'] for r in rows.values())
        if any(n != full_sessions[s] for s, n in sessions.items()):
            raise ValueError(f'{tag}: incomplete sessions')
        subsets[tag] = set(rows)
        audit[tag] = dict(episodes=len(rows), sessions=len(sessions),
                          frames=sum(r['num_frames'] for r in rows.values()), sha256=sha256(path))
    if not subsets['3kh'] < subsets['8kh'] < subsets['18kh']:
        raise ValueError('Training subsets are not nested')
    heldout = {uid: r for uid, r in full.items() if uid not in subsets['18kh']}
    held_sessions = {r['session'] for r in heldout.values()}
    train_sessions = {full[uid]['session'] for uid in subsets['18kh']}
    if held_sessions & train_sessions:
        raise ValueError('Train/validation session leakage')
    missing = [r['mp4_path'] for r in heldout.values() if not Path(r['mp4_path']).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} held-out videos missing; examples: {missing[:5]}')
    records = []
    for uid, row in sorted(heldout.items()):
        # Training parquet has N-1 rows. Its video sampler requires the final
        # reference frame (start+96) inside that row range as well.
        eligible = int(row['num_frames']) - 97
        if eligible <= 0:
            raise ValueError(f'Episode too short for four full chunks: {uid}')
        if args.windows_per_episode > eligible:
            raise ValueError(f'Too many windows requested for {uid}')
        rng = np.random.default_rng(stable_seed(args.seed, 'window', uid))
        starts = sorted(rng.choice(eligible, args.windows_per_episode, replace=False).tolist())
        for start in starts:
            i = len(records)
            records.append(dict(sample_id=i, episode_uid=uid, session=row['session'],
                                mp4_path=row['mp4_path'], task_text=row['task_text'],
                                num_frames=int(row['num_frames']), start_frame=start,
                                video_indices=list(range(start, start+97, 3)),
                                action_start=start, action_stop=start+96,
                                eligible_starts=eligible,
                                weight=eligible/args.windows_per_episode,
                                noise_seed=stable_seed(args.seed, 'noise', uid, start),
                                action_attend_to_noisy_video=bool(stable_seed(args.seed, 'route', uid, start) % 2)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples_path = args.output_dir/'samples.jsonl'
    new_samples = ''.join(json.dumps(r)+'\n' for r in records)
    if samples_path.exists() and samples_path.read_text() != new_samples:
        raise ValueError('Existing sample manifest differs; choose a fresh output directory')
    samples_path.write_text(new_samples)
    (args.output_dir/'heldout_episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in heldout.values()))
    frames = sum(r['num_frames'] for r in heldout.values())
    metadata = dict(source_index=str(args.index.resolve()), source_sha256=sha256(args.index),
                    train_subsets=audit, session_overlap=0, heldout_episodes=len(heldout),
                    heldout_sessions=len(held_sessions), heldout_frames=frames,
                    heldout_hours_at_30fps=frames/30/3600, samples=len(records),
                    windows_per_episode=args.windows_per_episode, seed=args.seed,
                    sample_manifest_sha256=sha256(samples_path),
                    estimator='one uniform window per episode; eligible-start-count weighted',
                    latent_file=str(args.latents.resolve()),
                    latent_file_bytes=args.latents.stat().st_size,
                    video_preprocessing='center crop 0.95; bilinear resize 176x320; no color jitter',
                    normalization_path=str(args.normalization.resolve()),
                    normalization_sha256=sha256(args.normalization))
    (args.output_dir/'normalization.json').write_bytes(args.normalization.read_bytes())
    (args.output_dir/'split.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(metadata), flush=True)
    return records


def extract_actions(args, records):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    out = args.output_dir/'actions.npy'
    receipt = args.output_dir/'actions_verified.json'
    if out.exists() and receipt.exists():
        old = json.loads(receipt.read_text())
        if old['samples_sha256'] != sha256(args.output_dir/'samples.jsonl') or old['actions_sha256'] != sha256(out):
            raise ValueError('Existing action cache does not match manifest/checksum')
        print('Verified existing action cache', flush=True)
        return
    pf = pq.ParquetFile(args.latents, memory_map=True)
    by_uid = {}
    for record in records:
        by_uid.setdefault(record['episode_uid'], []).append(record)
    uids = sorted(by_uid)
    wanted = pa.array(uids)
    candidate_groups = []
    for i in range(pf.num_row_groups):
        stats = pf.metadata.row_group(i).column(0).statistics
        if stats is None or not stats.has_min_max:
            candidate_groups.append(i)
        else:
            pos = bisect.bisect_left(uids, stats.min)
            if pos < len(uids) and uids[pos] <= stats.max:
                candidate_groups.append(i)
    print(f'Latent parquet: {len(candidate_groups)}/{pf.num_row_groups} candidate row groups', flush=True)
    actions = np.full((len(records), 96, 32), np.nan, dtype=np.float32)
    seen = np.zeros((len(records), 96), dtype=np.uint8)

    starts = np.array([[r['start_frame'] for r in by_uid[uid]] for uid in uids], dtype=np.int64)
    sample_ids = np.array([[r['sample_id'] for r in by_uid[uid]] for uid in uids], dtype=np.int64)

    worker_state = threading.local()
    parquet_metadata = pf.metadata

    def read_group(i):
        # Each worker needs its own reader: Arrow's shared ReadRangeCache is
        # mutable and concurrent read_row_group calls can invalidate it.
        if not hasattr(worker_state, 'reader'):
            worker_state.reader = pq.ParquetFile(args.latents, metadata=parquet_metadata,
                                                memory_map=True, pre_buffer=False)
        reader = worker_state.reader
        ids = reader.read_row_group(i, columns=['episode_uid', 'src_frame_idx'], use_threads=False)
        uid_index = pc.fill_null(pc.index_in(ids['episode_uid'], value_set=wanted), -1).to_numpy()
        positions = np.flatnonzero(uid_index >= 0)
        if not len(positions):
            return None
        categories = uid_index[positions]
        frames = ids['src_frame_idx'].to_numpy()[positions]
        take, destinations, offsets = [], [], []
        for slot in range(args.windows_per_episode):
            delta = frames - starts[categories, slot]
            valid = (delta >= 0) & (delta < 96)
            take.append(positions[valid])
            destinations.append(sample_ids[categories[valid], slot])
            offsets.append(delta[valid])
        take = np.concatenate(take)
        if not len(take):
            return None
        destinations, offsets = np.concatenate(destinations), np.concatenate(offsets)
        vectors = reader.read_row_group(i, columns=['latent_action'], use_threads=False).take(pa.array(take))['latent_action'].combine_chunks()
        sizes = pc.list_value_length(vectors).to_numpy()
        if not np.all(sizes == 32):
            raise ValueError(f'Row group {i}: latent dimensions differ from 32')
        values = pc.list_flatten(vectors).to_numpy().reshape(-1, 32).copy()
        if not np.isfinite(values).all():
            raise ValueError(f'Row group {i}: non-finite latent')
        return destinations, offsets, values

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        # Python 3.11 map submits eagerly; futures hold only compact selected
        # windows (at most ~230 MB for one window per held-out episode).
        for done, result in enumerate(pool.map(read_group, candidate_groups), 1):
            if result is not None:
                samples, offsets, values = result
                flat_keys = samples*96 + offsets
                if len(np.unique(flat_keys)) != len(flat_keys) or seen[samples, offsets].any():
                    raise ValueError('Duplicate latent (episode_uid, frame) keys')
                actions[samples, offsets] = values
                seen[samples, offsets] = 1
            if done % 1000 == 0:
                print(f'Latent groups {done}/{len(candidate_groups)}; matched={int(seen.sum())}/{seen.size}', flush=True)
    if not seen.all() or not np.isfinite(actions).all():
        raise ValueError(f'Missing latent entries: {np.argwhere(seen == 0)[:20].tolist()}')
    with out.with_suffix('.partial').open('wb') as f:
        np.save(f, actions, allow_pickle=False)
    out.with_suffix('.partial').replace(out)
    receipt.write_text(json.dumps(dict(samples_sha256=sha256(args.output_dir/'samples.jsonl'),
                                      actions_sha256=sha256(out), shape=list(actions.shape),
                                      matched_rows=int(seen.sum()), duplicates=0, missing=0), indent=2)+'\n')
    print(f'Action cache complete: {out}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, default=Path('data/worldengine_v25/index/mp4_index.jsonl'))
    parser.add_argument('--subsets', type=Path, default=Path('data/worldengine_v25/index/subsets'))
    parser.add_argument('--latents', type=Path, default=Path('data/worldengine_v25/manifests/dreamdojo_latent_actions.parquet'))
    parser.add_argument('--normalization', type=Path, default=Path('data/we25_18kh_lerobot/meta/stats.json'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20260912)
    parser.add_argument('--windows-per-episode', type=int, default=1)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--split-only', action='store_true')
    args = parser.parse_args()
    if args.windows_per_episode < 1 or args.workers < 1:
        parser.error('windows-per-episode and workers must be positive')
    records = build_split(args)
    if not args.split_only:
        extract_actions(args, records)


if __name__ == '__main__':
    main()
