import torch, os
from training import Train
from transformers import AutoConfig, AutoModelForCausalLM
import infergen as ig
from infergen.moe import recognize


class Scan(torch.nn.Module):
    def forward(self, x):
        return x.cumsum(dim=1)


x = torch.arange(34).reshape(2, 17)
e = ig.compile(Scan(), x)
y, s = e.step(x[:, :6])
z, _ = e.step(x[:, 6:], s)
assert torch.equal(torch.cat((y, z), 1), Scan()(x)) and e.slots[0][0] == "carry"
print("temporal scan preserved", e.slots)
cfg = AutoConfig.from_pretrained(os.environ["V3"])
cfg.num_hidden_layers = 1
cfg.first_k_dense_replace = 0
with torch.device("meta"), torch.no_grad():
    m = AutoModelForCausalLM.from_config(
        cfg, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()
    x = torch.arange(17)[None].repeat(2, 1)
    mask = torch.ones(2, 1, 17, 17, dtype=torch.bool).tril()
    gm = ig.export(Train(m), (x, x.clone(), mask))
    nodes = list(gm.graph.nodes)
    inputs = [n for n in nodes if n.op == "placeholder"]
    scan = next(n for n in nodes if n.target == ig.A.cumsum.default)
    local = recognize(scan, inputs)

    def reject(label, n, args):
        old = n.args
        n.args = args
        try:
            recognize(scan, inputs)
        except ig.Unsupported:
            print("rejected", label)
        else:
            raise AssertionError(label)
        finally:
            n.args = old

    summ = next(
        n for n in local if n.target == ig.A.sum.dim_IntList and n.args[1] == [1]
    )
    reject("mix tokens", summ, (summ.args[0], [0]))
    hist = scan.args[0]
    reject("wrong histogram", hist, (*hist.args[:3], 254))
    idx = next(n for n in local if n.target == ig.A.index_put_.default)
    reject("wrong inverse permutation", idx, (idx.args[0], [idx.args[2]], idx.args[2]))
    with gm.graph.inserting_after(scan):
        leak = gm.graph.call_function(ig.A.clone.default, (scan,))
    try:
        recognize(scan, inputs)
    except ig.Unsupported:
        print("rejected escaping offset")
    else:
        raise AssertionError("leak")
