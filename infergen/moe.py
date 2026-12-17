"""Conservative recognition of token-local top-k routing with grouped matmuls.
No runtime replacement: the original dispatch and inverse permutation stay intact.
"""

import operator
import torch
from . import A, shape, require, Unsupported


def recognize(scan, inputs):
    region = set()

    def take(n, op, *tail):
        require(
            isinstance(n, torch.fx.Node) and n.target == op and n.args[1:] == tail, scan
        )
        region.add(n)
        return n.args[0]

    def user(n, op):
        matches = [u for u in n.users if u.target == op]
        require(len(matches) == 1, n)
        return matches[0]

    def param(n):
        require(n.op == "get_attr", n)
        return n

    def cast(n):
        return take(n, A.to.dtype, n.args[1])

    def idx(n, order):
        return take(n, A.index.Tensor, [order])

    def flat(n):
        return take(n, A.reshape.default, [-1])

    hist = take(scan, A.cumsum.default, 0)
    E = hist.args[1]
    src = take(hist, A.histc.default, E, 0, E - 1)
    sorted_ids = cast(src)
    order = sorted_ids.args[1][0]
    ids = idx(sorted_ids, order)
    require(take(order, A.argsort.default) is ids, order)
    pick = flat(ids)
    top = take(pick, operator.getitem, 1)
    K = top.args[1]
    masked = take(top, A.topk.default, K, -1, True, False)
    mask = masked.args[1]
    scores = take(masked, A.masked_fill.Scalar, mask, 0.0)
    groupmask = cast(take(mask, A.bitwise_not.default))
    expanded = take(groupmask, A.reshape.default, [-1, E])
    G, D = expanded.args[1][1:]
    require(G * D == E and 0 < K <= E, top)
    scatter = take(
        take(expanded, A.expand.default, [-1, G, D]), A.unsqueeze.default, -1
    )
    groups = scatter.args[2]
    zero = take(scatter, A.scatter_.value, 1, groups, 1)
    summed = take(zero, A.zeros_like.default)
    gt = take(groups, operator.getitem, 1)
    require(take(gt, A.topk.default, gt.args[1], -1, True, False) is summed, gt)
    values = take(summed, A.sum.dim_IntList, [-1])
    local = take(values, operator.getitem, 0)
    blocks = take(local, A.topk.default, local.args[1])
    require(take(blocks, A.view.default, [-1, G, D]) is scores, blocks)
    bias = param(scores.args[1])
    require(shape(bias) == (E,), bias)
    prob = take(scores, A.add.Tensor, bias)
    logits = take(prob, A.sigmoid.default)
    gate = logits.args[1]
    weight = param(cast(gate))
    require(len(shape(weight)) == 2 and shape(weight)[0] == E, weight)
    H = shape(weight)[1]
    x = take(cast(take(logits, A.linear.default, gate)), A.view.default, [-1, H])
    require(tuple(map(str, shape(x))) == tuple(map(str, (*shape(inputs[0]), H))), x)

    def size(n, axis):
        require(
            n.target == A.sym_size.int
            and n.args[0] in inputs[:2]
            and n.args[1] == axis,
            n,
        )

    mm1, mm2 = list(scan.users) if len(scan.users) == 2 else (None, None)
    for mm in [mm1, mm2]:
        require(mm is not None and mm.target == A._grouped_mm.default, scan)
        w = mm.args[1]
        require(shape(param(take(w, A.transpose.int, -2, -1)))[0] == E, w)
        take(mm, A._grouped_mm.default, w, scan)
    tokens = cast(mm1.args[0])
    reorder = tokens.args[1][0]
    require(take(idx(tokens, reorder), A.view.default, [-1, H]) is x, tokens)
    ranks = take(
        take(flat(idx(reorder, order)), A.expand.default, [-1, K]),
        A.unsqueeze.default,
        1,
    )
    count = take(ranks, A.arange.default)
    b = take(count, operator.mul, count.args[1])
    t = count.args[1]
    size(b, 0)
    size(t, 1)
    product = cast(mm2.args[0])
    right = product.args[1]
    left = take(take(product, A.mul.Tensor, right), A.silu.default)
    chunk = take(left, operator.getitem, 0)
    require(
        take(right, operator.getitem, 1) is chunk
        and take(chunk, A.chunk.default, 2, -1) is mm1,
        chunk,
    )
    weighted = user(mm2, A.mul.Tensor)
    scale = weighted.args[1]
    require(take(weighted, A.mul.Tensor, scale) is mm2, weighted)
    factor = flat(idx(take(scale, A.unsqueeze.default, -1), order))
    require(isinstance(factor.args[1], (float, int)), factor)
    div = take(factor, A.mul.Tensor, factor.args[1])
    den = div.args[1]
    gather = take(div, A.div_.Tensor, den)
    require(take(gather, A.gather.default, 1, pick) is prob, gather)
    require(
        take(take(den, A.add.Tensor, 1e-20), A.sum.dim_IntList, [-1], True) is gather,
        den,
    )
    restored = user(weighted, A.index.Tensor)
    inv = restored.args[1][0]
    require(idx(restored, inv) is weighted, restored)
    seq = inv.args[2]
    empty = take(inv, A.index_put_.default, [order], seq)
    require(take(empty, A.empty_like.default) is order, empty)
    total = take(seq, A.arange.default)
    require(take(take(total, operator.mul, t), operator.mul, b) == K, total)
    v = user(restored, A.view.default)
    require(take(v, A.view.default, [count, K, H]) is restored, v)
    reduce = user(v, A.sum.dim_IntList)
    require(take(reduce, A.sum.dim_IntList, [1]) is v, reduce)
    y = user(reduce, A.to.dtype)
    require(cast(y) is reduce, y)
    out = user(y, A.view.default)
    require(take(out, A.view.default, [b, t, H]) is y, out)
    for n in region:
        if n is not out and n.target != operator.mul:
            require(
                all(
                    u in region
                    or u.target == A._assert_tensor_metadata.default
                    or (u.target == operator.getitem and not u.users)
                    for u in n.users
                ),
                n,
            )
        require(set(n.kwargs) <= {"dtype", "device", "pin_memory"}, n)
    return region
