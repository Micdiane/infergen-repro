"""Optional canonicalization of cropped conv, feature chunks and absolute-position causal masks."""

from . import A, require, shape, export, lower
import torch, operator


def verify_mask(mask, ids, pos):
    def args(n, fn):
        require(n.target == fn, n)
        return n.args

    def strip(n):
        while n.target in (A.slice.Tensor, A.unsqueeze.default):
            if n.target == A.slice.Tensor:
                require(n.args[2:] == (0, 2**63 - 1), n)
            n = n.args[0]
        return n

    x, dims = args(mask, A.expand.default)
    left, right = args(x, A.__and__.Tensor)
    ones, cmp = args(left, A.__and__.Tensor)
    require(
        args(ones, A.new_ones.default)[1] == [] and ones.kwargs["dtype"] == torch.bool,
        ones,
    )
    k, q = args(args(cmp, A.to.dtype_layout)[0], A.le.Tensor)
    for n, j in [(k, 3), (q, 2)]:
        require(
            len(shape(n)) == 4
            and str(shape(n)[j]) == str(shape(ids)[1])
            and all(str(d) == "1" for i, d in enumerate(shape(n)) if i != j),
            n,
        )
        r, z = args(strip(n), A.add.Tensor)
        require(z == 0, n)
        (t,) = args(r, A.arange.default)
        require(args(t, A.sym_size.int) == (ids, 1), t)
    a, b = args(args(right, A.to.dtype_layout)[0], A.eq.Tensor)
    scan, ai = args(a, A.index.Tensor)
    scan2, bi = args(b, A.index.Tensor)
    require(scan is scan2 and ai[0] is bi[0] and ai[1] is q and bi[1] is k, mask)
    ne, d = args(scan, A.cumsum.default)
    diff, v = args(ne, A.ne.Scalar)
    require(d == -1 and v == 1 and args(diff, A.diff.default)[:3] == (pos, 1, -1), mask)
    # Consecutive absolute positions make all differences except possibly the first exactly one.


def compile(source, example, *, last=False):
    ids, pos = example
    if not torch.equal(
        pos, torch.arange(ids.size(1), device=ids.device)[None].expand_as(ids)
    ):
        raise ValueError("absolute positions required")
    gm = export(source, example)
    g = gm.graph
    ids, pos = [n for n in g.nodes if n.op == "placeholder"]
    for n in list(g.nodes):
        a = n.args
        op = n.target
        if op == A._assert_tensor_metadata.default:
            g.erase_node(n)
            continue
        if (
            op == A.scaled_dot_product_attention.default
            and len(a) == 4
            and a[3] is not None
        ):
            verify_mask(a[3], ids, pos)
            n.args = (*a[:3], None, 0.0, True)
        if op == A.chunk.default:
            x, num, dim = a
            dim %= len(shape(x))
            width = shape(x)[dim]
            require(type(width) == int and width % num == 0, n)
            width //= num
            for u in list(n.users):
                require(u.target == operator.getitem and 0 <= u.args[1] < num, u)
                lo = u.args[1] * width
                with g.inserting_before(u):
                    y = g.call_function(A.slice.Tensor, (x, dim, lo, lo + width))
                y.meta.update(u.meta)
                u.replace_all_uses_with(y)
                g.erase_node(u)
            g.erase_node(n)
        if op == A.conv1d.default and len(a) >= 5 and a[4][0] > 0:
            w = a[4][0]
            require(len(n.users) == 1 and w == shape(a[1])[-1] - 1, n)
            crop = next(iter(n.users))
            require(
                crop.target == A.slice.Tensor
                and crop.args[1:3] == (2, None)
                and len(crop.args) == 4,
                n,
            )
            t = crop.args[3]
            require(
                t.target == A.sym_size.int
                and t.args == (ids, 1)
                and str(shape(a[0])[2]) == str(shape(ids)[1]),
                n,
            )
            with g.inserting_before(n):
                pad = g.call_function(A.pad.default, (a[0], [w, 0]))
            n.args = (pad, *a[1:4], [0], *a[5:])
            n.meta.update(crop.meta)
            crop.replace_all_uses_with(n)
            g.erase_node(crop)
    g.eliminate_dead_code()
    g.lint()
    return lower(gm, last)
