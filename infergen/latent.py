import operator
import torch
from . import A, require, shape
from .runtime import attend


def match(k, v):
    if k.target != A.cat.default or v.target != operator.getitem:
        return None
    kn, ex = k.args[0]
    if ex.target != A.expand.default or kn.target != operator.getitem:
        return None
    rope = ex.args[0]
    split = v.args[0]
    require(
        kn.args == (split, 0)
        and v.args[1] == 1
        and split.target == A.split_with_sizes.default
        and split.args[2] == k.args[1] == -1,
        k,
    )
    tr, (dk, dv), _ = split.args
    require(tr.target == A.transpose.int and tr.args[1:] == (1, 2), tr)
    view = tr.args[0]
    require(view.target == A.view.default and view.args[1][-2:] == [-1, dk + dv], view)
    proj = view.args[0]
    require(proj.target == A.linear.default and len(proj.args) == 2, proj)
    latent, w = proj.args
    h = shape(k)[1]
    require(
        w.op == "get_attr"
        and shape(w) == (h * (dk + dv), shape(latent)[-1])
        and shape(rope)[1] == 1
        and len(shape(latent)) == 3,
        k,
    )
    return latent, rope, w, h, dk, dv


def packed(old, x, r):
    z = torch.cat((x, r.squeeze(1)), -1)
    if old is not None:
        z = torch.cat((old, z), 1)
    return z, z


def reference(q, z, w, h, dk, dv, scale):
    # Portable reference, materializes expanded operands temporarily only.
    x, r = z.split((w.size(1), z.size(-1) - w.size(1)), -1)
    a = torch.nn.functional.linear(x, w).view(*x.shape[:2], h, dk + dv).transpose(1, 2)
    k, v = a.split((dk, dv), -1)
    return attend(
        q, torch.cat((k, r[:, None].expand(-1, h, -1, -1)), -1), v, scale, None
    )
