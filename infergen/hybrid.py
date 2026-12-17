"""Generic gated depthwise causal convolution + paged SDPA lowering (TP=1)."""

import operator, time, torch
from torch import nn
from types import SimpleNamespace
from . import normalize, A, require, runtime, shape, Unsupported
from .backend import (
    Generated,
    Execute,
    paged,
    ParallelLMHead,
    LogitsProcessor,
    AutoModelForCausalLM,
)
from vllm.model_executor.layers.mamba.short_conv import ShortConv
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateShapeCalculator,
    MambaStateDtypeCalculator,
    MambaStateCopyFuncCalculator,
)
from vllm.model_executor.models.interfaces import IsHybrid, HasInnerState


class Source(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.net = m

    def forward(self, ids, pos):
        return self.net(ids, position_ids=pos, use_cache=False).logits


class GatedConv(nn.Module):
    def __init__(self, idx, win, w, wout, cfg):
        super().__init__()
        d, _, k = w.shape
        self.op = ShortConv(
            SimpleNamespace(conv_L_cache=k, conv_bias=False),
            d,
            idx,
            model_config=cfg.model_config,
            cache_config=cfg.cache_config,
            prefix=f"conv.layers.{idx}.mix",
        )
        for mod, src in [
            (self.op.in_proj, win),
            (self.op.conv, w),
            (self.op.out_proj, wout),
        ]:
            mod.weight.copy_(src)

    def forward(self, x):
        y = torch.empty_like(x[0])
        self.op(x[0], y)
        return y.unsqueeze(0)


def lower_conv(plan, cfg):
    gm = plan.graph
    g = gm.graph
    count = 0

    def only(n, op):
        require(len(n.users) == 1, n)
        u = next(iter(n.users))
        require(u.target == op, u)
        return u

    for node in list(g.nodes):
        if node.target != runtime.conv:
            continue
        _, x, w, b, groups, width = node.args
        d = int(shape(w)[0])
        require(
            b is None and groups == d and shape(w)[1] == 1 and x.target == A.mul.Tensor,
            node,
        )
        require(
            d == cfg.model_config.hf_config.conv_dim
            and width + 1 == cfg.model_config.hf_config.conv_L_cache,
            node,
        )
        (conv,) = [
            u for u in node.users if u.target == operator.getitem and u.args[1] == 0
        ]
        gate = only(conv, A.mul.Tensor)
        other = next(u for u in gate.args if u != conv)
        trans = only(gate, A.transpose.int)
        out = only(trans, A.linear.default)
        require(trans.args[1:] == (-1, -2) and len(out.args) == 2, out)
        parts = (x.args[0], other, x.args[1])
        t = parts[0].args[0]
        for i, z in enumerate(parts):
            require(
                z.target == A.slice.Tensor and z.args == (t, 1, i * d, (i + 1) * d), z
            )
        require(t.target == A.transpose.int and t.args[1:] == (-1, -2), t)
        lin = t.args[0]
        require(lin.target == A.linear.default and len(lin.args) == 2, lin)
        weights = [gm.get_parameter(v.target) for v in (lin.args[1], w, out.args[1])]
        require(weights[0].shape == (3 * d, d) and weights[2].shape == (d, d), lin)
        name = f"causal_conv_{count}"
        gm.add_module(name, GatedConv(count, *weights, cfg))
        with g.inserting_before(out):
            replacement = g.call_module(name, (lin.args[0],))
        out.replace_all_uses_with(replacement)
        g.erase_node(out)
        count += 1
    require(count > 0, node)
    print("CONV_MAPPED", count, flush=True)
    placeholders = [n for n in g.nodes if n.op == "placeholder"]
    with g.inserting_before(placeholders[-1]):
        g.placeholder("mask_unused")
    return paged(plan, cfg)


class Hybrid(Generated, IsHybrid, HasInnerState):
    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        c = vllm_config.model_config.hf_config
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=vllm_config.parallel_config.tensor_parallel_size,
            intermediate_size=c.conv_dim,
            conv_kernel=c.conv_L_cache,
        )

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            vllm_config.model_config.dtype, vllm_config.cache_config.mamba_cache_dtype
        )

    @classmethod
    def get_mamba_state_copy_func(cls):
        return MambaStateCopyFuncCalculator.short_conv_state_copy_func()

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        net = AutoModelForCausalLM.from_pretrained(
            vllm_config.model_config.model,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
            local_files_only=True,
        ).eval()
        self.embedding = net.get_input_embeddings()
        x = torch.arange(17, device="cuda")[None].repeat(2, 1)
        start = time.monotonic()
        plan = normalize.compile(Source(net), (x, x.clone()))
        graph, w = lower_conv(plan, vllm_config)
        print("LOWERING_SECONDS", time.monotonic() - start, flush=True)
        self.model = Execute(vllm_config=vllm_config, graph=graph)
        vocab, width = w.shape
        self.lm_head = ParallelLMHead(vocab, width)
        self.lm_head.weight[:vocab].copy_(w)
        self.logits_processor = LogitsProcessor(vocab)
