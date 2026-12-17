"""Vectorize single-token packed updates across independent requests with full windows."""

import torch, copy
from . import segments as seg, Unsupported
from .operators import correction


def shift(x, dim, prev):
    return prev.clone(), x.clone()


def gather(x, dim, n, offset):
    return x.index_select(dim, offset)


def skip(x, dim, offset):
    return x.narrow(dim, 0, 0)


def keep(x, dim, offset):
    return x


def window(q, k, v, width, scale, old):
    import flash_attn_interface as fa

    b = old[0].size(0)

    def split(z):
        return z.reshape(b, -1, *z.shape[1:])

    k, v = [torch.cat((past, split(z)), 1) for past, z in zip(old, (k, v))]
    y = fa.flash_attn_func(
        split(q), k, v, causal=True, window_size=(width, 0), softmax_scale=scale
    )
    if isinstance(y, tuple):
        y = y[0]
    return y.reshape_as(q).contiguous(), (k[:, -width:].clone(), v[:, -width:].clone())


def mix(base, q, k, v, w1, w2, scale, width, old):
    k, v = [torch.cat((past, z.transpose(0, 1)), 1) for past, z in zip(old, (k, v))]
    return correction(
        base,
        q.transpose(0, 1),
        k,
        v,
        w1.transpose(0, 1),
        w2.transpose(0, 1),
        scale,
        width,
    ), (k[:, 1 - width :].clone(), v[:, 1 - width :].clone())


class Batch:
    def __init__(self, p):
        graph = copy.deepcopy(p.graph.graph)
        self.layout = []
        self.limit = 2**63 - 1
        for n in graph.nodes:
            if n.target == seg.position:
                self.limit = min(
                    self.limit, int(n.args[0].meta["val"].shape[n.args[1]])
                )
            if n.target == seg.shift:
                self.layout.append(("shift", n.args[1]))
            if n.target == seg.window:
                self.layout.append(("window", n.args[3]))
            if n.target == seg.mix:
                self.layout.append(("mix", n.args[-2] - 1))
            if n.target in (
                seg.shift,
                seg.position,
                seg.start,
                seg.tail,
                seg.window,
                seg.mix,
            ):
                n.target = {
                    seg.shift: shift,
                    seg.position: gather,
                    seg.start: skip,
                    seg.tail: keep,
                    seg.window: window,
                    seg.mix: mix,
                }[n.target]
        self.module = torch.fx.GraphModule(p.graph, graph)

    def pack(self, states):
        rows = []
        for (kind, d), items in zip(
            self.layout, zip(*(s[1] for s in states), strict=True), strict=True
        ):
            if kind == "shift":
                rows.append(torch.cat(items, d))
                continue
            if any(
                t.size(0 if kind == "window" else 1) != d
                for item in items
                for t in item
            ):
                raise Unsupported("not enough history")
            rows.append(
                tuple(
                    (torch.stack if kind == "window" else torch.cat)(t, 0)
                    for t in zip(*items)
                )
            )
        return torch.tensor([s[0] for s in states], device=states[0][1][0].device), rows

    def step(self, ids, state):
        offsets, rows = state
        if ids.shape != (len(offsets), 1):
            raise Unsupported("one token per request")
        y, s = self.module(ids.T.contiguous(), offsets, rows)
        return y.transpose(0, 1), (offsets + 1, s)
