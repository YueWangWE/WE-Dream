#!/usr/bin/env python3
"""Cross-check warned Decord windows and random controls using sequential PyAV.

Writes corrected candidates separately. --apply requires a completed audit and
archives the old cache before replacing only byte-different windows. GPU results
for every changed sample must then be invalidated and recomputed.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import functools
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import shutil
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def check(record, cache_dir, output_dir):
    import av
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from torchvision.transforms import v2 as T
    from groot.vla.data.transform.video import VideoToTensor, VideoToNumpy

    wanted = set(record['video_indices'])
    decoded = {}
    with av.open(record['mp4_path']) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'SLICE'
        stream.codec_context.thread_count = 1
        for index, frame in enumerate(container.decode(stream)):
            if index in wanted:
                decoded[index] = frame.to_ndarray(format='rgb24')
            if index >= max(wanted):
                break
    if set(decoded) != wanted:
        raise ValueError(f"Incomplete sequential decode: {record['episode_uid']}")
    raw = np.stack([decoded[i] for i in record['video_indices']])
    frames = VideoToTensor.to_tensor(raw, output_on_cuda=False)
    frames = T.CenterCrop((int(raw.shape[1]*0.95), int(raw.shape[2]*0.95)))(frames)
    frames = T.Resize([176, 320], interpolation=T.InterpolationMode.BILINEAR, antialias=True)(frames)
    frames = VideoToNumpy.to_numpy(frames)
    name = f"{record['sample_id']:06d}.npy"
    previous = np.load(cache_dir/name, allow_pickle=False)
    assert previous.shape == frames.shape == (33, 176, 320, 3)
    difference = np.abs(previous.astype(np.int16)-frames.astype(np.int16))
    changed = np.any(difference, axis=(1, 2, 3))
    if changed.any():
        np.save(output_dir/name, frames, allow_pickle=False)
    return dict(sample_id=record['sample_id'], episode_uid=record['episode_uid'],
                has_seek_warning=record['has_seek_warning'],
                changed_frames=np.flatnonzero(changed).tolist(),
                mean_abs_difference_per_frame=difference.mean(axis=(1, 2, 3)).tolist(),
                original_sha256=hashlib.sha256(previous.tobytes()).hexdigest(),
                sequential_sha256=hashlib.sha256(frames.tobytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--warning-log', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--controls', type=int, default=100)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    manifest = args.data_dir/'samples.jsonl'
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    cache_dir = args.data_dir/'video_cache'/manifest_hash[:16]
    report_path = args.output_dir/'audit.json'
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.apply:
        import numpy as np
        report = json.loads(report_path.read_text())
        assert report['sample_manifest_sha256'] == manifest_hash
        archive = args.output_dir/'original_cache'
        archive.mkdir(exist_ok=True)
        changed = [r for r in report['windows'] if r['changed_frames']]
        for row in changed:
            name = f"{row['sample_id']:06d}.npy"
            current = np.load(cache_dir/name, allow_pickle=False)
            assert hashlib.sha256(current.tobytes()).hexdigest() == row['original_sha256']
            replacement = np.load(args.output_dir/name, allow_pickle=False)
            assert hashlib.sha256(replacement.tobytes()).hexdigest() == row['sequential_sha256']
            shutil.copy2(cache_dir/name, archive/name)
            temp = cache_dir/f'{name}.{os.getpid()}.tmp'
            shutil.copy2(args.output_dir/name, temp)
            temp.replace(cache_dir/name)
        (args.output_dir/'applied.json').write_text(json.dumps(dict(
            sample_manifest_sha256=manifest_hash,
            changed_sample_ids=[r['sample_id'] for r in changed]), indent=2)+'\n')
        print(f'Applied {len(changed)} corrected windows; recompute their GPU losses.', flush=True)
        return
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    paths = set(re.findall(r'\[(/mnt/[^\]]+\.mp4)\]', args.warning_log.read_text()))
    warned = [r for r in records if r['mp4_path'] in paths]
    assert {r['mp4_path'] for r in warned} == paths
    other = [r for r in records if r['mp4_path'] not in paths]
    control = random.Random(20260912).sample(other, min(args.controls, len(other)))
    selected = [dict(r, has_seek_warning=r['mp4_path'] in paths) for r in warned+control]
    print(f'Checking {len(warned)} warned windows + {len(control)} random controls', flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        for row in pool.map(functools.partial(check, cache_dir=cache_dir, output_dir=args.output_dir), selected):
            results.append(row)
            print(json.dumps({k: row[k] for k in ('sample_id', 'has_seek_warning', 'changed_frames')}), flush=True)
    report = dict(sample_manifest_sha256=manifest_hash, warning_count=len(warned),
                  controls=len(control), windows=results)
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(checked=len(results), changed=sum(bool(r['changed_frames']) for r in results),
                         changed_controls=sum(bool(r['changed_frames']) for r in results if not r['has_seek_warning']))), flush=True)


if __name__ == '__main__':
    main()
