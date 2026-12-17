import json, hashlib
from pathlib import Path
from . import A, require, shape
from .latent import reference, packed


def emit(plan, c):
    nodes = list(plan.graph.graph.nodes)
    (x,) = [n for n in nodes if n.target == A.embedding.default]
    ops = []
    while True:
        skip = [u for u in x.users if u.target == A.add.Tensor and u.args[0] is x]
        if not skip:
            break
        (y,) = skip
        seen = set()

        def visit(n):
            if n in seen or n is x:
                return
            seen.add(n)
            for a in n.all_input_nodes:
                visit(a)

        visit(y.args[1])

        def find(op):
            return [n for n in seen if n.target == op]

        i = len(ops) // 2
        prefix = f"net.model.layers.{i}."
        weights = [
            n.target for n in seen if n.op == "get_attr" and ".layers." in n.target
        ]
        require(weights and all(w.startswith(prefix) for w in weights), y)
        norms = [
            w[len(prefix) : -7]
            for w in weights
            if w.endswith("layernorm.weight") and w[len(prefix) :].count(".") == 1
        ]
        (norm,) = norms
        if find(reference):
            (att,) = find(reference)
            (z,) = find(packed)
            _, _, w, h, dk, dv, scale = att.args
            rank = shape(w)[1]
            rope = shape(z.args[-1])[-1]
            require(
                (rank, rope, h, dk, dv)
                == (
                    c.kv_lora_rank,
                    c.qk_rope_head_dim,
                    c.num_attention_heads,
                    c.qk_nope_head_dim,
                    c.v_head_dim,
                ),
                y,
            )
            op = dict(
                kind="mla",
                rank=rank,
                rope=rope,
                h=h,
                dk=dk,
                dv=dv,
                scale=scale,
                width=rank + rope,
            )
            require(len(ops) % 2 == 0 and y.args[1].target == A.linear.default, y)
        else:
            require(len(ops) % 2 == 1 and len(find(A.silu.default)) >= 1, y)
            if find(A.histc.default):
                (hist,) = find(A.histc.default)
                require(
                    len(find(A._grouped_mm.default)) == 2
                    and hist.args[1] == c.n_routed_experts,
                    y,
                )
                op = dict(kind="moe", experts=hist.args[1], ff=c.moe_intermediate_size)
            else:
                require(len(find(A.linear.default)) == 3, y)
                op = dict(kind="dense", ff=shape(y.args[1].args[1])[1])
        ops.append(dict(layer=i, norm=norm, node=y.name, **op))
        x = y
    assert len(ops) == 2 * c.num_hidden_layers == 2 * len(plan.slots)
    quant = c.quantization_config
    assert quant["quant_method"] == "fp8" and quant["weight_block_size"] == [128, 128]
    for tp in (1, 2, 4, 8):
        if all(
            o["h"] % tp == 0 if o["kind"] == "mla" else o["ff"] % (128 * tp) == 0
            for o in ops
        ):
            world = tp
    spec = dict(
        tp=world,
        quant=quant,
        ops=ops,
        graph_sha256=hashlib.sha256(plan.graph.code.encode()).hexdigest(),
    )
    Path("plan.json").write_text(json.dumps(spec, indent=2))
    print("EMIT", world, len(ops), spec["graph_sha256"])
