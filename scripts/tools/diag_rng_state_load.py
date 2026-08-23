#!/usr/bin/env python3
"""Find the minimal safe-globals allowlist needed to read HF Trainer rng_state files.

Trainer._load_rng_state calls torch.load(..., weights_only=True) with no way to pass
extra globals, so the allowlist has to be registered process-wide beforehand. This
verifies which entries are actually required for our checkpoints.

Usage:
    python scripts/tools/diag_rng_state_load.py <checkpoint-dir>
"""

import importlib
import sys

import numpy as np
import torch


def candidates():
    """Build the allowlist, registering _reconstruct under both spellings.

    torch keys the allowlist by f"{obj.__module__}.{obj.__name__}". numpy 1.26 ships
    numpy/_core/ purely as a forwarding shim, so the function it re-exports still
    reports __module__ == "numpy.core.multiarray" and registering it plainly does not
    match a checkpoint pickled under numpy 2.x, which names numpy._core.multiarray.
    The (obj, name) tuple form pins the qualified name explicitly.
    """
    out = [np.ndarray, np.dtype]
    for path in ("numpy._core.multiarray", "numpy.core.multiarray"):
        try:
            fn = importlib.import_module(path)._reconstruct
        except (ImportError, AttributeError):
            continue
        out.append((fn, f"{path}._reconstruct"))

    # numpy >= 2 pickles an array's dtype as a dedicated class (the MT19937 state is
    # uint32, so UInt32DType is the one actually needed here). These are inert type
    # descriptors, so allowlisting the whole family costs nothing.
    dtypes_mod = getattr(np, "dtypes", None)
    if dtypes_mod is not None:
        out.extend(
            getattr(dtypes_mod, n)
            for n in dir(dtypes_mod)
            if n.endswith("DType") and isinstance(getattr(dtypes_mod, n), type)
        )
    return out


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "."
    files = sorted(__import__("glob").glob(f"{ckpt}/rng_state_*.pth"))
    if not files:
        print(f"no rng_state_*.pth under {ckpt}")
        return 1
    print(f"found {len(files)} rng_state files")

    allow = candidates()
    print("registering safe globals:")
    for g in allow:
        if isinstance(g, tuple):
            print(f"    {g[1]}  (pinned name)")
        else:
            print(f"    {g.__module__}.{g.__name__}")
    torch.serialization.add_safe_globals(allow)

    # Load every file, not just one: ranks were saved independently and could in
    # principle differ in what they pickled.
    bad = 0
    for path in files:
        try:
            state = torch.load(path, weights_only=True)
        except Exception as exc:
            bad += 1
            msg = str(exc)
            # The actionable part is buried in the middle of a long advisory blurb.
            hit = [ln for ln in msg.splitlines() if "Unsupported global" in ln or "GLOBAL" in ln]
            detail = hit[0].strip() if hit else msg[-300:]
            print(f"FAIL {path.split('/')[-1]}: {detail}")
            continue
        if path == files[0]:
            print(f"keys in {path.split('/')[-1]}: {sorted(state)}")
            cuda = state.get("cuda")
            print(f"    cuda entry: {type(cuda).__name__}"
                  + (f", len={len(cuda)}" if hasattr(cuda, "__len__") else ""))

    print()
    if bad:
        print(f"RESULT: {bad}/{len(files)} files still FAIL")
        return 1
    print(f"RESULT: all {len(files)} rng_state files load OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
