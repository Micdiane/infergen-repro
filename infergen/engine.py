"""Choose the engine ABI from training modules. Runtime lowering verifies each graph pattern."""

import torch
from transformers import AutoConfig, AutoModelForCausalLM
from . import Unsupported


def register(path):
    from vllm import ModelRegistry

    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    with torch.device("meta"):
        net = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
    conv = {
        (m.in_channels, m.out_channels, m.groups, m.kernel_size[0])
        for m in net.modules()
        if isinstance(m, torch.nn.Conv1d)
    }
    if conv:
        if len(conv) != 1:
            raise Unsupported("heterogeneous depthwise state layouts")
        d, out, g, k = next(iter(conv))
        if d != out or g != d or k <= 1:
            raise Unsupported("non-depthwise or trivial convolution")
        from .hybrid import Hybrid as model

        overrides = dict(conv_dim=d, conv_L_cache=k)
    else:
        from .backend import Generated as model

        overrides = {}
    print("ENGINE_ABI", model.__name__, conv, flush=True)
    ModelRegistry.register_model("Generated", model)
    return dict(architectures=["Generated"], **overrides)
