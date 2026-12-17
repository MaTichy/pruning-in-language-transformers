"""Calibrate static INT8 projections and benchmark the two reloaded CPU models."""

import argparse
import copy
import hashlib
import itertools
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.ao.nn import quantized as nnq
from torch.ao.quantization import MinMaxObserver
from torch.nn import functional as F

from src.model import GELUModel, Shape

CHECKSUM = "35fd52547fc134f18a5506d23a959b0008440527b76c3228bd780184fc62c4d2"
CORPUS = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
CONFIG = Shape(width=168, ff=320, coord=8)


def architecture():
    return GELUModel(CONFIG)


def from_checkpoint(saved):
    if saved["cfg"] != vars(CONFIG) or saved["masked"]:
        raise ValueError("Expected the compact Taylor continuation model")
    model = architecture()
    weights = dict(saved["weights"])
    for i in range(CONFIG.layers):
        for key in ("ff", "qk", "vo"):
            mask = weights.pop(f"blocks.{i}.{key}")
            if not bool(mask.all()):
                raise ValueError("Residual mask in compressed checkpoint")
    model.load_state_dict(weights, strict=True)
    return model.eval()


def dataset(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CORPUS:
        raise ValueError("Unexpected Tiny Shakespeare corpus")
    train = raw[:1003854]
    valid = raw[1003854:1059624]
    table = torch.full((256,), -1, dtype=torch.long)
    table[sorted(set(train))] = torch.arange(CONFIG.vocab)

    def encode(text):
        return table[torch.frombuffer(bytearray(text), dtype=torch.uint8).long()]

    size = CONFIG.context
    windows = encode(train[:-1]).unfold(0, size, size)
    # Use 128 evenly spaced, non-overlapping training windows.
    selected = windows[torch.linspace(0, len(windows) - 1, 128).long()]
    ids = encode(valid)
    pad = -(len(ids) - 1) % size
    x = F.pad(ids[:-1], (0, pad)).view(-1, size)
    y = F.pad(ids[1:], (0, pad), value=-100).view(-1, size)
    return selected.split(8), list(zip(x.split(8), y.split(8), strict=True))


def check_reference(scores):
    if (
        scores["total"] != 55769
        or abs(scores["bpc"][0] - 2.03538288) > 1e-5
        or scores["correct"][0] != round(55769 * 0.5765030751851387)
    ):
        raise ValueError("Validation differs from the original seed-42 checkpoint")


def check_prefix(models, sample):
    altered = sample.clone()
    altered[:, 64:] = (altered[:, 64:] + 1) % CONFIG.vocab
    for model in models:
        torch.testing.assert_close(model(sample)[:, :64], model(altered)[:, :64], rtol=0, atol=0)


def linear_block(layer, bounds=None):
    """Insert explicit float boundaries around one INT8 linear operator."""
    q = nnq.Linear(layer.in_features, layer.out_features, bias_=layer.bias is not None)
    scale, zero = 1.0, 0
    if bounds is not None:
        inp, out = bounds
        scale, zero = inp.calculate_qparams()
        y_scale, y_zero = out.calculate_qparams()
        q.scale, q.zero_point = float(y_scale), int(y_zero)
        w = layer.weight.detach()
        scales = (w.abs().amax(dim=1) / 127).clamp_min(torch.finfo(w.dtype).eps)
        packed = torch.quantize_per_channel(
            w, scales, torch.zeros_like(scales, dtype=torch.long), 0, torch.qint8
        )
        q.set_weight_bias(packed, None if layer.bias is None else layer.bias.detach())
    return nn.Sequential(nnq.Quantize(float(scale), int(zero), torch.quint8), q, nnq.DeQuantize())


def replace_projections(model, stats=None):
    for name, layer in list(model.named_modules()):
        if isinstance(layer, nn.Linear):
            parent, _, key = name.rpartition(".")
            setattr(
                model.get_submodule(parent),
                key,
                linear_block(layer, None if stats is None else stats[name]),
            )
    return model.eval()


@torch.no_grad()
def calibrate(model, batches):
    """Observe FP32 activations on training inputs only. Never change the reference."""
    if model.training:
        raise ValueError("Calibration requires an evaluation model")
    stats = {}
    hooks = []

    def observer(name):
        def observe(layer, inputs, output):
            stats[name][0](inputs[0])
            stats[name][1](output)

        return observe

    for name, layer in model.named_modules():
        if isinstance(layer, nn.Linear):
            # Leave headroom for x86 kernels that sum pairs of integer products.
            stats[name] = (
                MinMaxObserver(dtype=torch.quint8, quant_min=0, quant_max=127),
                MinMaxObserver(dtype=torch.quint8, quant_min=0, quant_max=255),
            )
            hooks.append(layer.register_forward_hook(observer(name)))
    try:
        for x in batches:
            model(x)
    finally:
        for hook in hooks:
            hook.remove()
    if not stats or any(
        not torch.isfinite(o.min_val) or not torch.isfinite(o.max_val)
        for pair in stats.values()
        for o in pair
    ):
        raise ValueError("Missing or non-finite calibration data")
    return replace_projections(copy.deepcopy(model), stats)


def save_export(model, path):
    """Keep weights_only loading compatible with older PyTorch INT8 readers."""
    state = model.state_dict()
    for key, value in state.items():
        if value is torch.qint8:
            state[key] = "qint8"
        elif isinstance(value, tuple):
            w, bias = value
            if w.q_per_channel_axis() != 0 or w.dtype != torch.qint8:
                raise ValueError("Expected signed per-output-channel weights")
            state[key] = dict(
                codes=w.int_repr(),
                scales=w.q_per_channel_scales(),
                zeros=w.q_per_channel_zero_points(),
                bias=bias,
            )
    torch.save(state, path)


def load_export(path, *, int8):
    model = architecture()
    state = torch.load(path, map_location="cpu", weights_only=True)
    if int8:
        replace_projections(model)
        for key, value in state.items():
            if isinstance(value, str) and value == "qint8":
                state[key] = torch.qint8
            elif isinstance(value, dict):
                codes, scales, zeros = value["codes"], value["scales"], value["zeros"]
                weights = (codes.float() - zeros.float()[:, None]) * scales.float()[:, None]
                q = torch.quantize_per_channel(weights, scales, zeros, 0, torch.qint8)
                if not torch.equal(q.int_repr(), codes):
                    raise ValueError("INT8 codes changed on reload")
                state[key] = (q, value["bias"])
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.inference_mode()
def validate(models, batches):
    correct = [0, 0]
    loss = [0.0, 0.0]
    count = changes = 0
    for idx, (x, y) in enumerate(batches):
        if idx and idx % 100 == 0:
            print("Validated", count, "targets", flush=True)
        y = y.flatten()
        valid = y != -100
        count += int(valid.sum())
        pred = []
        for i, net in enumerate(models):
            logits = net(x).reshape(y.numel(), -1)
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite output")
            pred.append(logits.argmax(-1))
            correct[i] += int((pred[i] == y).sum())
            loss[i] += float(F.cross_entropy(logits, y, reduction="sum"))
        changes += int(((pred[0] != pred[1]) & valid).sum())
    if not count:
        raise ValueError("No validation targets")
    return dict(
        total=count,
        correct=correct,
        changes=changes,
        bpc=[round(s / count / math.log(2), 8) for s in loss],
    )


@torch.inference_mode()
def timings(models, sample):
    """Alternate FP32/INT8 order. Inputs are ready in memory before timing."""
    series = {}
    for batch in (1, 8):
        x = sample[:batch].contiguous()
        if len(x) != batch:
            raise ValueError("Need at least eight inputs")
        runs = [[], []]
        for j in range(50):
            for i in (0, 1) if j % 2 == 0 else (1, 0):
                start = time.perf_counter_ns()
                models[i](x)
                elapsed = time.perf_counter_ns() - start
                if j >= 10:
                    runs[i].append(elapsed / 1e6)
        series[str(batch)] = dict(
            median_ms=[round(statistics.median(r), 4) for r in runs],
            p90_ms=[round(sorted(r)[35], 4) for r in runs],
        )
    return series


def cpu_name():
    cpu = Path("/proc/cpuinfo")
    if cpu.exists():
        for line in cpu.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


@torch.inference_mode()
def resident_kib(path):
    """Linux RSS of a fresh process with one model after batch-eight warmup."""
    model = load_export(path, int8=path.name == "int8.pt")
    sample = torch.zeros(8, 128, dtype=torch.long)
    for _ in range(10):
        model(sample)
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise RuntimeError("RSS unavailable")


def run(checkpoint, data, out):
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != CHECKSUM:
        raise ValueError("Expected the archived final compressed checkpoint")
    fp = from_checkpoint(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    inputs, validation = dataset(data)
    quant = calibrate(fp, inputs)
    out.mkdir(parents=True, exist_ok=True)
    files = [out / "fp32.pt", out / "int8.pt"]
    if any(p.exists() for p in [*files, out / "cpu.json"]):
        raise FileExistsError("Choose a fresh output directory")
    for model, path in zip((fp, quant), files, strict=True):
        save_export(model, path)
    models = [load_export(files[0], int8=False), load_export(files[1], int8=True)]
    validation = iter(validation)
    first = next(validation)
    sample = first[0][:8]
    with torch.inference_mode():
        for before, after in zip((fp, quant), models, strict=True):
            torch.testing.assert_close(before(sample), after(sample), rtol=0, atol=0)
        check_prefix(models, sample)
    results = dict(
        cpu=cpu_name(),
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        engine=torch.backends.quantized.engine,
        checkpoint_sha256=digest,
        parameters=sum(p.numel() for p in fp.parameters()),
        int8_linear=sum(isinstance(m, nnq.Linear) for m in quant.modules()),
        state_bytes=[p.stat().st_size for p in files],
    )
    if sys.platform == "linux":
        results["rss_kib"] = [
            int(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-m",
                        "benchmarks.cpu",
                        "--rss",
                        str(p),
                        "--threads",
                        str(torch.get_num_threads()),
                    ],
                    text=True,
                ).strip()
            )
            for p in files
        ]
    results["timing"] = timings(models, sample)
    print("Timing complete. Validating both models.", flush=True)
    results["validation"] = validate(models, itertools.chain([first], validation))
    check_reference(results["validation"])
    (out / "cpu.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rss", type=Path, help=argparse.SUPPRESS)
    for arg in ("checkpoint", "data", "out"):
        parser.add_argument("--" + arg, type=Path)
    args = parser.parse_args()
    if args.threads < 1 or "x86" not in torch.backends.quantized.supported_engines:
        parser.error("Use positive threads and a build with the x86 quantized backend")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = "x86"
    if args.rss:
        print(resident_kib(args.rss))
    elif args.checkpoint and args.data and args.out:
        run(args.checkpoint, args.data, args.out)
    else:
        parser.error("--checkpoint, --data and --out are required")


if __name__ == "__main__":
    main()
