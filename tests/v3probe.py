import os, torch
from pathlib import Path
from transformers import AutoConfig, AutoModelForCausalLM
from infergen import export, lower
from training import Train

p = Path(os.environ["V3"])
if not p.is_dir():
    raise ValueError("V3 must point to a local checkpoint")
cfg = AutoConfig.from_pretrained(p)
with torch.device("meta"):
    m = AutoModelForCausalLM.from_config(
        cfg, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()
    x = torch.arange(17)[None].repeat(2, 1)
    mask = torch.ones(2, 1, 17, 17, dtype=torch.bool).tril()
    print("MODEL", type(m), sum(t.numel() for t in m.parameters()))
    with torch.no_grad():
        gm = export(Train(m), (x, x.clone(), mask))
        print("CAPTURED", len(list(gm.graph.nodes)))

        plan = lower(gm, last=True)
        print("LOWERED", len(plan.slots))
        from collections import Counter

        counts = Counter(str(n.target) for n in plan.graph.graph.nodes)
        print("STATE", Counter(k[0] for k in plan.slots))
        print(
            "EXPERT HISTOGRAMS",
            counts["aten.histc.default"],
            "LOCAL CUMSUM",
            counts["aten.cumsum.default"],
            "GROUPED_MM",
            counts["aten._grouped_mm.default"],
        )
        assert len(plan.slots) == 61 and all(k[0] == "latent" for k in plan.slots)
        assert (
            counts["aten.histc.default"] == counts["aten.cumsum.default"] == 58
            and counts["aten._grouped_mm.default"] == 116
        )

from infergen.schedule import emit

emit(plan, cfg)
