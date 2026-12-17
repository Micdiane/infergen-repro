"""FX lowering for packed single-document sequences, causal windows and shifted slices."""

import operator
import torch
from . import A, shape, require, Unsupported
from .operators import correction, reference_window


def shift(x, dim, prev):
    left = x.narrow(dim, 0, x.size(dim) - 1)
    out = left.clone() if prev is None else torch.cat((prev, left), dim)
    return out, x.narrow(dim, x.size(dim) - 1, 1).clone()


def window(q, k, v, width, scale, old):
    import flash_attn_interface as fa

    if old is not None:
        k, v = [torch.cat((a, b), 0) for a, b in zip(old, (k, v))]
    y = (
        reference_window(q, k, v, width, scale)[None]
        if q.dtype == torch.float32
        else fa.flash_attn_func(
            q[None],
            k[None],
            v[None],
            causal=True,
            window_size=(width, 0),
            softmax_scale=scale,
        )
    )
    if isinstance(y, tuple):
        y = y[0]
    return y[0].contiguous(), (k[-width:].clone(), v[-width:].clone())


def mix(base, q, k, v, w1, w2, scale, width, old):
    if old is not None:
        k, v = [torch.cat((a, b), 1) for a, b in zip(old, (k, v))]
    return correction(base, q, k, v, w1, w2, scale, width), (
        k[:, 1 - width :].clone(),
        v[:, 1 - width :].clone(),
    )


def start(x, dim, offset):
    return x.narrow(dim, 0, int(offset == 0))


def tail(x, dim, offset):
    return x.narrow(dim, int(offset == 0), x.size(dim) - int(offset == 0))


def position(x, dim, n, offset):
    return x.narrow(dim, offset, n)


class Program:
    def __init__(self, gm, slots):
        self.graph = gm
        self.slots = slots

    @torch.inference_mode()
    def step(self, x, state=None):
        if x.ndim != 2 or x.size(0) != 1 or not x.size(1):
            raise ValueError("one nonempty packed sequence required")
        offset, prev = state if state is not None else (0, [None] * len(self.slots))
        y, states = self.graph(x, offset, prev)
        return y, (offset + x.size(1), states)


@torch.no_grad()
def synthesize(gm):
    g = gm.graph
    (inp,) = [n for n in g.nodes if n.op == "placeholder"]
    symbol = str(shape(inp)[1])
    require(not symbol.isdigit(), inp)
    with g.inserting_after(inp):
        cache = g.placeholder("cache")
    with g.inserting_after(inp):
        off = g.placeholder("offset")
    slots = []
    updates = []

    def call(fn, *args):
        return g.call_function(fn, args)

    def save(fn, *args):
        old = call(operator.getitem, cache, len(slots))
        slots.append((fn.__name__, n.name))
        pair = call(fn, *args, old)
        updates.append(call(operator.getitem, pair, 1))
        return call(operator.getitem, pair, 0)

    for n in list(g.nodes):
        a = n.args
        op = n.target
        if n.op == "output":
            n.args = ((a[0][0], tuple(updates)),)
            continue
        if op in ("_guards_fn", A._assert_tensor_metadata.default):
            g.erase_node(n)
            continue
        if n.op != "call_function":
            continue
        with g.inserting_before(n):
            if op == torch.ops.streaming.window_attention.default:
                require(a[3] > 0, n)
                y = save(window, *a)
            elif op == torch.ops.streaming.postmix.default:
                y = save(mix, *a)
            elif (
                op == A.new_full.default
                and list(a[1]) == [1]
                and all(
                    u.target == A.cat.default and u.args[0][0] == n for u in n.users
                )
            ):
                with g.inserting_after(n):
                    y = call(start, n, 0, off)
                for u in list(n.users):
                    if u != y:
                        u.replace_input_with(n, y)
                continue
            elif op == A.slice.Tensor:
                x, d, l, r = a[:4]
                t = str(shape(x)[d])
                require(len(a) == 4, n)
                if (
                    isinstance(r, torch.fx.Node)
                    and r.target == A.sym_numel.default
                    and l is None
                ):
                    y = call(position, x, d, r, off)
                elif t != symbol:
                    continue
                elif (
                    l == -1
                    and r == 2**63 - 1
                    and len(n.users) == 1
                    and next(iter(n.users)).target
                    in (A.matmul.default, A.linear.default)
                ):
                    u = next(iter(n.users))
                    while u.op != "output":
                        require(len(u.users) == 1, n)
                        u = next(iter(u.users))
                        require(
                            u.op == "output"
                            or u.target
                            in (
                                A.add.Tensor,
                                A.mul.Tensor,
                                A.div.Tensor,
                                A.sigmoid.default,
                            ),
                            n,
                        )
                    continue
                elif l == 0 and r == -1:
                    y = save(shift, x, d)
                elif l == 1 and r == 2**63 - 1:
                    y = call(tail, x, d, off)
                elif l == 0 and r == 1:
                    y = call(start, x, d, off)
                elif l == 0 and r == 2**63 - 1:
                    continue
                else:
                    raise Unsupported(n.format_node())
            elif op in (operator.mul, operator.getitem):
                continue
            elif op in (A.copy_.default, A.sub_.Tensor):
                dst = a[0]
                while dst.target in (A.slice.Tensor, tail, start):
                    dst = dst.args[0]
                require(
                    dst.target in (A.add.Tensor, A.clone.default, A.zeros_like.default)
                    and tuple(map(str, shape(a[0]))) == tuple(map(str, shape(a[1]))),
                    n,
                )
                continue
            elif op == A.matmul.default:
                require(
                    all(type(d) == int for d in shape(a[1]))
                    and type(shape(a[0])[-1]) == int,
                    n,
                )
                continue
            elif op == A.flip.default:
                require(all(type(shape(a[0])[d]) == int for d in a[1]), n)
                continue
            elif op == A.select.int:
                require(type(shape(a[0])[a[1]]) == int, n)
                continue
            elif op == A.index.Tensor:
                require(all(type(d) == int for d in shape(a[0])), n)
                continue
            elif str(op).split(".")[1] in ("mean", "sum", "linalg_vector_norm"):
                ds = a[2] if op == A.linalg_vector_norm.default else a[1]
                require(all(str(shape(a[0])[i]) != symbol for i in ds), n)
                continue
            elif (
                str(op).split(".")[1]
                in "mul add unsqueeze view type_as linear rms_norm chunk cat neg sigmoid numpy_T relu square flatten view_as scalar_tensor sym_numel stack to detach_ div alias unbind gelu reshape clamp_min expand_as tanh sub __xor__ remainder embedding split new_full zeros_like clone repeat_interleave contiguous".split()
            ):
                continue
            else:
                raise Unsupported(n.format_node())
        y.meta.update(n.meta)
        n.replace_all_uses_with(y)
        g.erase_node(n)
    g.eliminate_dead_code()
    g.set_codegen(torch.fx.graph.CodeGen())
    g.lint()
    return Program(torch.fx.GraphModule(gm, g), slots)
