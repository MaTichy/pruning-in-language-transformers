"""Paired L1 and first-order Taylor ranking of structured transformer components."""

import torch
from torch.nn import functional as F

from .packing import validate


@torch.no_grad()
def residual_scores(net):
    """Balance incoming and outgoing magnitude across all residual interfaces."""

    def contribution(write, read):
        product = write.double().abs().mean(1) * read.double().abs().mean(0)
        return product / product.mean().clamp_min(1e-30)

    scores = [contribution(net.tokens.weight.T, net.head.weight)]
    for b in net.blocks:
        scores.append(contribution(b.out.weight, b.qkv.weight))
        scores.append(contribution(b.down.weight, b.up.weight))
    channels = torch.stack(scores).mean(0)
    return channels.reshape(2, -1).mean(0)


@torch.no_grad()
def magnitude(net):
    """Multiply the L1 norms of connected rows and columns."""
    values = {"residual": residual_scores(net), "ff": [], "qk": [], "vo": []}
    for b in net.blocks:
        q, k, v = b.qkv.weight.double().abs().sum(1).view(3, net.cfg.heads, -1)
        values["qk"].append(q * k)
        values["vo"].append(v * b.out.weight.double().abs().sum(0).view_as(v))
        values["ff"].append(
            b.up.weight.double().abs().sum(1) * b.down.weight.double().abs().sum(0)
        )
    for k in ("ff", "qk", "vo"):
        values[k] = torch.stack(values[k])
    return values


def gates(net, batch, mask=None):
    """One scalar per sequence and paired structure. Residual gates span all blocks."""
    c = net.cfg
    x = net.tokens.weight
    fill = 1 if mask is None else 0
    values = {
        "residual": x.new_full((batch, c.width // 2), fill),
        "ff": x.new_full((batch, c.layers, c.ff), fill),
        "qk": x.new_full((batch, c.layers, c.heads, c.coord), fill),
        "vo": x.new_full((batch, c.layers, c.heads, c.coord), fill),
    }
    if mask is not None:
        validate(c, mask)
        values["residual"][:, mask["width"][: len(mask["width"]) // 2]] = 1
        for i, block in enumerate(mask["blocks"]):
            values["ff"][:, i, block["ff"]] = 1
            for part in ("qk", "vo"):
                for h, row in enumerate(block[part]):
                    values[part][:, i, h, row] = 1
    return values


def weighted_norm(x, norm, weight, count):
    """At binary gates, normalize only survivors and suppress all inactive reads."""
    centered = x - (weight * x).sum(-1, keepdim=True) / count
    variance = (centered.square() * weight).sum(-1, keepdim=True) / count
    return weight * (
        norm.weight * centered * torch.rsqrt(variance + norm.eps) + norm.bias
    )


def gated(net, tokens, g):
    if net.training:
        raise ValueError("Gate comparisons require evaluation mode")
    cfg = net.cfg
    b, t = tokens.shape
    weights = g["residual"].repeat(1, 2).unsqueeze(1)
    count = weights.sum(-1, keepdim=True)
    x = net.tokens(tokens) + net.position[:t]
    for i, layer in enumerate(net.blocks):
        y = weighted_norm(x, layer.norm1, weights, count)
        q, k, v = (
            layer.qkv(y)
            .view(b, t, 3, cfg.heads, cfg.coord)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        # Gate one factor of each product so a pair contributes exactly once.
        q = q * g["qk"][:, i, :, None, :]
        logits = (q @ k.transpose(-2, -1)) * cfg.scale_width**-0.5
        att = logits.masked_fill(net.future[:t, :t], -torch.inf).softmax(-1)
        out = (att @ v) * g["vo"][:, i, :, None, :]
        x = x + layer.out(out.transpose(1, 2).reshape(b, t, -1))
        y = weighted_norm(x, layer.norm2, weights, count)
        x = x + layer.down(net.act(layer.up(y)) * g["ff"][:, i, None, :])
    return net.head(weighted_norm(x, net.norm, weights, count))


def taylor(net, batches):
    """Sum absolute per-window gate gradients, then divide by the valid target count."""
    total = {k: v[0].double().zero_() for k, v in gates(net, 1).items()}
    targets = 0
    for x, y in batches:
        g = {k: v.requires_grad_() for k, v in gates(net, len(x)).items()}
        pred = gated(net, x, g)
        loss = F.cross_entropy(
            pred.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="sum"
        )
        grad = torch.autograd.grad(loss, tuple(g.values()))
        for k, raw in zip(g, grad, strict=True):
            total[k].add_(raw.double().abs().sum(0))
        targets += int(y.ne(-100).sum())
    if not targets:
        raise ValueError("Calibration requires valid next-character targets")
    return {k: v / targets for k, v in total.items()}


def select(values, dims):
    """Keep the highest scores per group, preserving the original index order."""

    def take(scores, n):
        if not 0 < n <= scores.shape[-1] or not torch.isfinite(scores).all():
            raise ValueError("Invalid target dimensions or non-finite scores")
        return (
            scores.argsort(descending=True, stable=True)[..., :n].sort().values.tolist()
        )

    width, ff, d = dims
    if width % 2:
        raise ValueError("Residual channels must retain complete sine/cosine pairs")
    ids = take(values["residual"], width // 2)
    return dict(
        width=ids + [i + len(values["residual"]) for i in ids],
        blocks=[
            dict(ff=take(f, ff), qk=take(q, d), vo=take(v, d))
            for f, q, v in zip(values["ff"], values["qk"], values["vo"], strict=True)
        ],
    )
