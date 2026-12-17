import torch, operator, math
from . import runtime as rt

A = torch.ops.aten


class Unsupported(ValueError):
    pass


def require(ok, n):
    if not ok:
        raise Unsupported(n.format_node())


def shape(n):
    return tuple(getattr(n.meta.get("val"), "shape", ()))


def export(source, args):
    dims = tuple({i: torch.export.Dim.AUTO for i in range(a.ndim)} for a in args)
    return torch.export.export(
        source.eval(), args, dynamic_shapes=dims, strict=False
    ).module()


def compile(source, example, *, last=False):
    args = (example,) if isinstance(example, torch.Tensor) else example
    if len(args) not in (1, 2, 3) or args[0].ndim != 2:
        raise Unsupported("expected B,T token IDs")
    ids = args[0]
    if len(args) >= 2 and not torch.equal(
        args[1], torch.arange(ids.size(1), device=ids.device)[None].expand_as(ids)
    ):
        raise Unsupported("expected absolute positions")
    if len(args) == 3:
        mask = args[2]
        if (
            mask.dtype != torch.bool
            or mask.shape != (ids.size(0), 1, ids.size(1), ids.size(1))
            or not torch.equal(mask, torch.ones_like(mask).tril())
        ):
            raise Unsupported("expected dense causal mask")
    return lower(export(source, args), last)


def lower(root, last=False):
    # Input ABI: token ids, optional absolute positions and optional dense causal mask.
    g = root.graph
    inputs = [n for n in g.nodes if n.op == "placeholder"]
    if len(inputs) == 3:
        for user in inputs[2].users:
            require(
                user.target
                in (
                    A.scaled_dot_product_attention.default,
                    "_guards_fn",
                    A._assert_tensor_metadata.default,
                ),
                user,
            )
    from .latent import packed, reference
    from .moe import recognize

    local = set()
    for n in g.nodes:
        if n.target == A.cumsum.default and n.args[0].target == A.histc.default:
            try:
                local.update(recognize(n, inputs))
            except (IndexError, TypeError, AttributeError, ValueError) as err:
                raise Unsupported(n.format_node()) from err
    t = str(shape(inputs[0])[1])
    require(not t.isdigit(), inputs[0])
    axes = {n.name: [i for i, d in enumerate(shape(n)) if str(d) == t] for n in g.nodes}
    out = next(n for n in g.nodes if n.op == "output")
    (result,) = out.args[0]
    for n in list(g.nodes):
        if n.target in ("_guards_fn", A._assert_tensor_metadata.default):
            g.erase_node(n)
    with g.inserting_after(inputs[-1]):
        state = g.placeholder("state")
    slots = []
    updates = []
    histories = {}

    def call(fn, *a):
        return g.call_function(fn, a)

    def store(key, fn, *a):
        old = call(operator.getitem, state, len(slots))
        slots.append(key)
        pair = call(fn, old, *a)
        updates.append(call(operator.getitem, pair, 1))
        return call(operator.getitem, pair, 0)

    def axis(n):
        ax = axes[n.name]
        require(len(ax) == 1, n)
        return ax[0]

    def kv(n, w):
        require(axis(n) == 2 and len(shape(n)) == 4, n)
        key = (n, w)
        if key not in histories:
            histories[key] = store(("history", n.name, w), rt.history, n, w)
        return histories[key]

    def unwrap(n):
        if n.target != A.reshape.default or n.args[0].target != A.expand.default:
            return n
        x = n.args[0]
        s = shape(x)
        if len(s) != 5 or axis(x) != 3:
            return n
        y = x.args[0]
        while (
            y.target == A.slice.Tensor
            and len(y.args) >= 4
            and y.args[2:4] == (0, 9223372036854775807)
        ):
            y = y.args[0]
        if (
            y.target == A.unsqueeze.default
            and y.args[1] == 2
            and shape(n)[1] == s[1] * s[2]
        ):
            return y.args[0]
        return n

    for n in list(g.nodes):
        if n in local:
            continue
        a = n.args
        fn = n.target
        with g.inserting_before(n):
            if fn == A.scaled_dot_product_attention.default:
                q, k, v = a[:3]
                mask = a[3] if len(a) > 3 else None
                require(
                    (len(a) < 5 or a[4] == 0)
                    and (
                        (len(a) > 5 and a[5] and mask is None)
                        or (len(inputs) == 3 and mask is inputs[2])
                    ),
                    n,
                )
                require(axis(q) == 2 and len(shape(q)) == 4, q)
                from .latent import match, packed, reference

                rule = match(k, v)
                if rule:
                    x, r, w, h, dk, dv = rule
                    require(axis(x) == 1 and axis(r) == 2, n)
                    z = store(
                        ("latent", x.name, shape(x)[-1] + shape(r)[-1]), packed, x, r
                    )
                    y = call(reference, q, z, w, h, dk, dv, n.kwargs.get("scale"))
                else:
                    y = call(
                        rt.attend,
                        q,
                        kv(unwrap(k), None),
                        kv(unwrap(v), None),
                        n.kwargs.get("scale"),
                        None,
                    )
            elif fn == A.matmul.default and a[0].target == A.tril.default:
                tri, v = a
                score = tri.args[0]
                require(len(tri.args) == 1 and score.target == A.matmul.default, n)
                q, kt = score.args
                require(kt.target == A.transpose.int and kt.args[1:] == (-1, -2), n)
                k = kt.args[0]
                require(all(axis(z) == len(shape(z)) - 2 for z in (q, k, v)), n)
                y = store(("summary", n.name), rt.contraction, q, k, v)
            elif fn == A.conv1d.default:
                x, w = a[:2]
                pad = x.args[1] if x.target == A.pad.default else ()
                require(
                    len(pad) == 2
                    and pad[0] == shape(w)[-1] - 1 > 0
                    and pad[1] == 0
                    and len(x.args) == 2,
                    n,
                )
                require(
                    axis(x.args[0]) == 2
                    and all(list(i) == [j] for i, j in zip(a[3:6], [1, 0, 1])),
                    n,
                )
                y = store(
                    ("window", x.name, pad[0]),
                    rt.conv,
                    x.args[0],
                    w,
                    a[2] if len(a) > 2 else None,
                    a[6] if len(a) > 6 else 1,
                    pad[0],
                )
            elif fn == A.cumsum.default and a[1] % len(shape(a[0])) == axis(a[0]):
                y = store(("carry", n.name), rt.scan, a[0], a[1], n.kwargs.get("dtype"))
            else:
                continue
        y.meta.update(n.meta)
        axes[y.name] = axes[n.name]
        n.replace_all_uses_with(y)
        g.erase_node(n)
        if result is n:
            result = y
    if last and result.target == A.linear.default:
        with g.inserting_before(result):
            z = call(A.slice.Tensor, result.args[0], 1, -1, 9223372036854775807)
            z.meta.update(result.args[0].meta)
            axes[z.name] = [1]
            result.args = (z,) + result.args[1:]
    out.args = ((result, tuple(updates)),)
    g.eliminate_dead_code()
    for n in g.nodes:
        if (
            n in local
            or n.op != "call_function"
            or n.target
            in (
                operator.getitem,
                rt.attend,
                rt.history,
                packed,
                reference,
                rt.scan,
                rt.conv,
                rt.contraction,
            )
        ):
            continue
        op = str(n.target).split(".")[1]
        a = n.args
        if op == "sym_size":
            require(
                all(
                    u in local
                    or u.target in (A.view.default, A.reshape.default, A.expand.default)
                    for u in n.users
                ),
                n,
            )
            continue
        if (
            op
            in "embedding add mul sub pow rsqrt silu relu gelu tanh sigmoid neg to cos sin unsqueeze transpose contiguous clone".split()
        ):
            continue
        if op in ("view", "reshape", "expand", "flatten"):
            require(
                (
                    op == "expand"
                    and len(shape(a[0])) == len(shape(n))
                    and len(axes[n.name]) == 1
                    and axes[a[0].name] == axes[n.name]
                )
                or (
                    len(axes[a[0].name]) == len(axes[n.name]) == 1
                    and str(math.prod(shape(a[0])[: axis(a[0])]))
                    == str(math.prod(shape(n)[: axis(n)]))
                    and op in ("view", "reshape")
                )
                or (len(shape(a[0])) == 5 and axis(a[0]) == 3 and axis(n) == 2)
                or axes[a[0].name] == axes[n.name]
                and (
                    not axes[n.name]
                    or tuple(map(str, shape(n)[: axis(n)]))
                    == tuple(map(str, shape(a[0])[: axis(n)]))
                    or len(shape(a[0])) == 5
                ),
                n,
            )
        elif op == "split_with_sizes":
            require(a[2] % len(shape(a[0])) != axis(a[0]), n)
        elif op == "rms_norm":
            require(axis(a[0]) < len(shape(a[0])) - len(a[1]), n)
        elif op == "linear":
            require(axis(a[0]) != len(shape(a[0])) - 1, n)
        elif op == "mean":
            require(axis(a[0]) not in [d % len(shape(a[0])) for d in a[1]], n)
        elif op == "cat":
            require((a[1] if len(a) > 1 else 0) % len(shape(n)) != axis(n), n)
        elif op == "slice":
            require(
                n.name not in axes
                or tuple(map(str, shape(n))) == tuple(map(str, shape(a[0])))
                or (axes[a[0].name] and a[1] % len(shape(a[0])) != axis(a[0])),
                n,
            )
        elif op == "matmul":
            require(not axes[a[0].name] and axis(a[1]) == len(shape(a[1])) - 1, n)
        else:
            raise Unsupported(n.format_node())
    g.set_codegen(torch.fx.graph.CodeGen())
    g.lint()
    gm = torch.fx.GraphModule(root, g)
    return rt.Engine(gm, slots, axes, len(inputs))
