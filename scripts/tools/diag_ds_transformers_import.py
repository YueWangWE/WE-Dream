#!/usr/bin/env python3
"""Reproduce the deepspeed <-> transformers circular import in a single process.

The 32-rank training log interleaves tracebacks from every rank, which makes the
root cause unreadable. This isolates it:

    transformers.trainer
      -> transformers.integrations.deepspeed  (imports deepspeed because it is installed)
        -> deepspeed/__init__.py             -> runtime.hybrid_engine
          -> transformers.models.opt.modeling_opt
            -> needs PreTrainedModel from the still-initialising modeling_utils

The lazy-module machinery wraps that failure in a RuntimeError, which slips past
hybrid_engine's `except (ImportError, AttributeError)`.

Exit code 0 means the import chain is healthy and training can start.
"""

import argparse
import importlib.util
import sys
import traceback


def install_import_tracer(target):
    """Report the first import of `target` and who triggered it.

    A meta_path finder that returns None is a no-op for resolution, so this only
    observes; it does not change which module gets loaded.
    """
    seen = []

    class Tracer:
        def find_spec(self, name, path=None, target=None):
            if name == "deepspeed" and not seen:
                seen.append(name)
                print(f"=== first import of {name!r}, triggered by: ===", flush=True)
                for frame in traceback.extract_stack()[:-1]:
                    if "importlib" in frame.filename or "frozen" in frame.filename:
                        continue
                    print(f"    {frame.filename}:{frame.lineno}  {frame.line}", flush=True)
                print("=== end ===", flush=True)
            return None

    sys.meta_path.insert(0, Tracer())


def probe(label, fn):
    print(f"--- {label} ---", flush=True)
    try:
        fn()
    except BaseException:
        print(f"FAIL: {label}", flush=True)
        traceback.print_exc()
        return False
    print(f"OK:   {label}", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--preimport-deepspeed",
        action="store_true",
        help="Import deepspeed before transformers. deepspeed/__init__ then gets to run its "
        "ops imports before hybrid_engine reaches back into transformers, which may break "
        "the cycle without touching the environment.",
    )
    ap.add_argument(
        "--trace",
        action="store_true",
        help="Print the stack that first pulls in deepspeed, to identify which transformers "
        "or accelerate module starts the cycle.",
    )
    args = ap.parse_args()

    for pkg in ("transformers", "deepspeed", "accelerate", "torch"):
        spec = importlib.util.find_spec(pkg)
        try:
            from importlib.metadata import version

            print(f"  {pkg:14s} {version(pkg)}")
        except Exception:
            print(f"  {pkg:14s} {'installed' if spec else 'NOT INSTALLED'}")

    # Installed after the version probe above, whose own find_spec calls would
    # otherwise be reported as the first import.
    if args.trace:
        install_import_tracer("deepspeed")

    ok = True
    if args.preimport_deepspeed:
        ok = probe("import deepspeed (first)", lambda: __import__("deepspeed"))

    if ok:
        ok = probe(
            "from transformers.trainer import TrainerState  (what base.py:38 does)",
            lambda: __import__("transformers.trainer", fromlist=["TrainerState"]),
        )
    if ok and not args.preimport_deepspeed:
        ok = probe("import deepspeed", lambda: __import__("deepspeed"))
    if ok:
        ok = probe(
            "import groot.vla.experiment.base",
            lambda: __import__("groot.vla.experiment.base", fromlist=["x"]),
        )

    print()
    print("RESULT: import chain healthy" if ok else "RESULT: import chain BROKEN")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
