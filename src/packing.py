"""Compose survivor sets and physically slice every residual read and write."""

import copy
from dataclasses import replace

import torch

from .model import GELUModel


def keep_rows(old, local):
    # A negative Python index would silently select a valid parent coordinate.
    check_ids(local, len(old), len(local))
    check_ids(old, None, len(old))
    return [old[j] for j in local]


def compose(old, local):
    """Map new relative indices back to the original parent, always in ascending order."""
    if old is None:
        # The dense upper bounds are only known at extraction time.
        check_ids(local["width"], None, len(local["width"]))
        for block in local["blocks"]:
            for row in (block["ff"], *block["qk"], *block["vo"]):
                check_ids(row, None, len(row))
        return copy.deepcopy(local)
    blocks = []
    for a, b in zip(old["blocks"], local["blocks"], strict=True):
        result = {"ff": keep_rows(a["ff"], b["ff"])}
        for key in ("qk", "vo"):
            result[key] = [keep_rows(p, q) for p, q in zip(a[key], b[key], strict=True)]
        blocks.append(result)
    return dict(width=keep_rows(old["width"], local["width"]), blocks=blocks)


def check_ids(ids, n, k):
    if (
        not isinstance(ids, list)
        or not ids
        or len(ids) != k
        or any(type(i) is not int for i in ids)
        or sorted(set(ids)) != ids
        or ids[0] < 0
        or (n is not None and ids[-1] >= n)
    ):
        raise ValueError("Invalid survivor set")


def validate(c, mask):
    w = mask["width"]
    check_ids(w, c.width, len(w))
    mid = len(w) // 2
    if [v + c.width // 2 for v in w[:mid]] != w[mid:]:
        raise ValueError("Broken position pairs")
    if len(mask["blocks"]) != c.layers:
        raise ValueError("Wrong block count")
    first = mask["blocks"][0]
    if not first["qk"]:
        raise ValueError("Missing query/key coordinates")
    f, d = len(first["ff"]), len(first["qk"][0])
    for b in mask["blocks"]:
        check_ids(b["ff"], c.ff, f)
        for key in ("qk", "vo"):
            if len(b[key]) != c.heads:
                raise ValueError("Invalid head count")
            for row in b[key]:
                check_ids(row, c.coord, d)
    return replace(c, width=len(w), ff=f, coord=d)


@torch.no_grad()
def extract(net, mask):
    """Slice the attention and FF axes, then every residual read and write."""
    cfg = validate(net.cfg, mask)
    dst = GELUModel(cfg).to(net.tokens.weight)
    j = mask["width"]
    dst.position.copy_(net.position[:, j])
    dst.tokens.weight.copy_(net.tokens.weight[:, j])
    dst.head.weight.copy_(net.head.weight[:, j])
    dst.head.bias.copy_(net.head.bias)

    def norm(a, b):
        b.weight.copy_(a.weight[j])
        b.bias.copy_(a.bias[j])

    norm(net.norm, dst.norm)

    def flatten(rows):
        return [h * net.cfg.coord + i for h, row in enumerate(rows) for i in row]

    span = net.cfg.heads * net.cfg.coord
    for a, b, ids in zip(net.blocks, dst.blocks, mask["blocks"], strict=True):
        norm(a.norm1, b.norm1)
        norm(a.norm2, b.norm2)
        qk, vo = flatten(ids["qk"]), flatten(ids["vo"])
        rows = qk + [span + i for i in qk] + [2 * span + i for i in vo]
        b.qkv.weight.copy_(a.qkv.weight[rows][:, j])
        b.out.weight.copy_(a.out.weight[j][:, vo])
        ff = ids["ff"]
        b.up.weight.copy_(a.up.weight[ff][:, j])
        b.up.bias.copy_(a.up.bias[ff])
        b.down.weight.copy_(a.down.weight[j][:, ff])
        b.down.bias.copy_(a.down.bias[j])
    return dst.eval()
