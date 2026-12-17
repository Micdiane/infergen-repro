"""CUDA replay for a single packed stream after all finite windows fill."""

import torch
from torch.utils._pytree import tree_map, tree_leaves
from .segments import position, start, tail
from . import Unsupported


def gather_position(x, dim, n, offset):
    return torch.index_select(x, dim, offset.reshape(1))


def skip_start(x, dim, offset):
    return x.narrow(dim, 0, 0)


def all_tail(x, dim, offset):
    return x


class Replay:
    @torch.inference_mode()
    def __init__(self, program, example, state):
        base, cache = state
        if base < 1 or example.shape != (1, 1):
            raise Unsupported("nonempty prefill and a single token required")
        import copy

        graph = copy.deepcopy(program.graph.graph)
        bound = 2**63 - 1
        for n in list(graph.nodes):
            if (
                n.target == torch.ops.aten.detach_.default
                and not n.users
                and n.args[0].target == torch.ops.aten.to.device
                and len(n.args[0].users) == 1
                and n.args[0].args[0].target == torch.ops.aten.stack.default
            ):
                graph.erase_node(n)
        graph.eliminate_dead_code()
        for node in graph.nodes:
            if node.op == "placeholder" and node.target == "offset":
                for user in list(node.users):
                    if user.target == position:
                        x, dim, _, _ = user.args
                        bound = min(bound, int(x.meta["val"].shape[dim]))
                        user.target = gather_position
                    elif user.target == start:
                        user.target = skip_start
                    elif user.target == tail:
                        user.target = all_tail
                    else:
                        raise Unsupported("dynamic offset escapes position operators")
        self.module = torch.fx.GraphModule(program.graph, graph)
        self.bound = bound
        self.ids = example.clone()
        self.offset = torch.tensor([base], device=example.device)
        self.storage = tree_map(torch.clone, cache)
        self.initial = base
        self.cursor = base

        def run():
            logits, updates = self.module(self.ids, self.offset, self.storage)
            for dst, src in zip(
                tree_leaves(self.storage), tree_leaves(updates), strict=True
            ):
                if dst.shape != src.shape:
                    raise Unsupported("window not saturated")
                dst.copy_(src)
            self.offset.add_(1)
            return logits

        if base + 4 > bound:
            raise Unsupported("position table too short")
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(s)
        self.reset(state)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = run()
        self.reset(state)

    @torch.inference_mode()
    def reset(self, state):
        base, cache = state
        if base != self.initial:
            raise Unsupported("prefill length changed")
        for dst, src in zip(tree_leaves(self.storage), tree_leaves(cache), strict=True):
            if dst.shape != src.shape:
                raise Unsupported("state shape changed")
            dst.copy_(src)
        self.cursor = base
        self.offset.fill_(base)

    @torch.inference_mode()
    def step(self, x):
        if x.shape != self.ids.shape or self.cursor >= self.bound:
            raise Unsupported("invalid replay input")
        self.cursor += 1
        self.ids.copy_(x)
        self.graph.replay()
        return self.output.clone()
