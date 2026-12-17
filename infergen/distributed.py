"""Static residual program interpreter. The backend supplies region kernels and checkpoint unpacking."""

import torch, json
from torch import nn
from vllm.model_executor.models import deepseek_v2 as d
from vllm.config import VllmConfig
from vllm.compilation.decorators import support_torch_compile


@support_torch_compile
class Program(nn.Module):
    load_weights = d.DeepseekV2Model.load_weights

    def __init__(self, vllm_config, spec, prefix):
        super().__init__()
        c = self.config = vllm_config.model_config.hf_config
        self.use_mha = False
        self.num_redundant_experts = 0
        q = vllm_config.quant_config
        assert (
            q is not None
            and list(q.weight_block_size) == spec["quant"]["weight_block_size"]
        )
        assert d.get_tensor_model_parallel_world_size() == spec["tp"]
        self.embed_tokens = d.VocabParallelEmbedding(
            c.vocab_size, c.hidden_size, quant_config=q, prefix=prefix + ".embed_tokens"
        )
        self.layers = nn.ModuleList([nn.Module() for _ in range(c.num_hidden_layers)])
        self.steps = []
        for op in spec["ops"]:
            i = op["layer"]
            layer = self.layers[i]
            kind = op["kind"]
            norm = op["norm"]
            setattr(layer, norm, d.RMSNorm(c.hidden_size, eps=c.rms_norm_eps))
            name = "self_attn" if kind == "mla" else "mlp"
            args = dict(config=c, quant_config=q, prefix=f"{prefix}.layers.{i}.{name}")
            if kind == "mla":
                assert op["width"] == op["rank"] + op["rope"] == 576
                kernel = d.DeepseekV2MLAAttention(
                    **args,
                    vllm_config=vllm_config,
                    hidden_size=c.hidden_size,
                    num_heads=op["h"],
                    qk_nope_head_dim=op["dk"],
                    qk_rope_head_dim=op["rope"],
                    v_head_dim=op["dv"],
                    q_lora_rank=c.q_lora_rank,
                    kv_lora_rank=op["rank"],
                    max_position_embeddings=c.max_position_embeddings,
                    cache_config=vllm_config.cache_config,
                )
            elif kind == "dense":
                args.pop("config")
                kernel = d.DeepseekV2MLP(
                    **args,
                    hidden_size=c.hidden_size,
                    intermediate_size=op["ff"],
                    hidden_act=c.hidden_act,
                )
            elif kind == "moe":
                assert (
                    op["experts"] == c.n_routed_experts
                    and op["ff"] == c.moe_intermediate_size
                )
                kernel = d.DeepseekV2MoE(
                    **args, parallel_config=vllm_config.parallel_config
                )
            else:
                raise ValueError(kind)
            setattr(layer, name, kernel)
            self.steps.append((i, norm, name, kind == "mla"))
        self.norm = d.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ):
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        residual = None
        for i, norm, name, positional in self.steps:
            layer = self.layers[i]
            normalize = getattr(layer, norm)
            if residual is None:
                residual = x
                x = normalize(x)
            else:
                x, residual = normalize(x, residual)
            fn = getattr(layer, name)
            x = fn(positions, x, None) if positional else fn(x)
        return self.norm(x, residual)[0]


class GeneratedLatent(nn.Module):
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        spec = json.load(open("plan.json"))
        c = self.config = vllm_config.model_config.hf_config
        self.model = Program(
            vllm_config=vllm_config, spec=spec, prefix=d.maybe_prefix(prefix, "model")
        )
        self.lm_head = d.ParallelLMHead(
            c.vocab_size,
            c.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=d.maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = d.LogitsProcessor(c.vocab_size)
        print(
            "PROGRAM",
            d.get_tensor_model_parallel_rank(),
            spec["graph_sha256"],
            len(self.model.steps),
            flush=True,
        )

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids)

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights):
        loaded = d.AutoWeightsLoader(self).load_weights(weights)
        fp = [
            (n, list(w.shape))
            for n, w in self.named_parameters()
            if w.dtype == torch.float8_e4m3fn
        ]
        print(
            "SHARD",
            d.get_tensor_model_parallel_rank(),
            len(loaded),
            len(fp),
            [a for a in fp if "layers.3." in a[0]],
            flush=True,
        )
        assert len(fp) > 0
        return loaded
