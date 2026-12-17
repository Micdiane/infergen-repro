"""Optional sum-of-products reduction for depthwise single-step convolution."""

import torch
from . import runtime


def depthwise(old, x, w, b, groups, width):
    if (
        old is None
        or x.size(-1) != 1
        or groups != x.size(1)
        or groups != w.size(0)
        or w.size(1) != 1
    ):
        return runtime.conv(old, x, w, b, groups, width)
    z = torch.cat((old, x), -1)
    out = (z * w[:, 0, :]).sum(-1)
    if b is not None:
        out = out + b
    return out.unsqueeze(-1), z[:, :, -width:].clone()


def match_reduction(engine):
    for n in engine.graph.graph.nodes:
        if n.target == runtime.conv:
            n.target = depthwise
    engine.graph.recompile()
    return engine
