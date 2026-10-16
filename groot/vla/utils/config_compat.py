"""Normalize serialized model targets from earlier package layouts.

Tensor names and weights are unchanged. Only recognized model class paths are
rewritten; dataset tags, prompt tokens and user-defined targets are preserved.
"""
from __future__ import annotations

import re
from collections.abc import Mapping

_TARGET = re.compile(r"^groot\.vla\.model\.[^.]+\.(.+)$")
_COMPONENTS = (
    "base_vla.", "backbone.identity.", "backbone.base_backbone.",
    "action_head.wan_flow_matching_action_tf.", "modules.wan_", "modules.wan2_1_",
)


def canonical_target(target: str) -> str:
    match = _TARGET.match(target)
    if match is None:
        return target
    suffix = match.group(1)
    if re.match(r"transform\.[^.]+_cotrain\.(DefaultDataCollator|DreamTransform)$", suffix):
        suffix = re.sub(r"^transform\.[^.]+_cotrain\.", "transform.we_dream_cotrain.", suffix)
    elif not suffix.startswith(_COMPONENTS):
        return target
    return "groot.vla.model.we_dream." + suffix


def normalize_model_targets(value):
    """Return a plain config copy with recognized Hydra targets migrated."""
    if isinstance(value, Mapping):
        return {k: canonical_target(v) if k == "_target_" and isinstance(v, str)
                else normalize_model_targets(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize_model_targets(v) for v in value]
    return value
