"""Run the packed INT4 release or the static INT8 export on CPU."""

import argparse
import hashlib
import statistics
import time
from pathlib import Path

import torch

from benchmarks import cpu, precision

INT4_SHA256 = "d60f692cf0c3e52ae1bdcad61d249c2641ec013bf7494247bf7938fa6ca8437b"
INT8_SHA256 = "519d79489b74ded9d93d46c02ef5c56fc19717e52051d1da3b9a20c4c76ca6ad"
WEIGHTS = Path(__file__).with_name("int4.pt")


def load_model(path):
    if not path.is_file():
        raise ValueError("Extract the INT4 release or pass --weights PATH to the exported state.")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest == INT4_SHA256:
        return precision.load(path, "int4"), "INT4 weights · FP32 inference"
    if digest != INT8_SHA256:
        raise ValueError("Unexpected weights. Check the SHA-256 against the documented exports.")
    if "x86" not in torch.backends.quantized.supported_engines:
        raise ValueError("The static INT8 export requires the x86 quantized engine.")
    torch.backends.quantized.engine = "x86"
    return cpu.load_export(path, int8=True), "Static INT8 · x86"


@torch.inference_mode()
def benchmark(model, sample):
    for _ in range(10):
        model(sample)
    elapsed = []
    for _ in range(40):
        start = time.perf_counter_ns()
        model(sample)
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
    print(
        f"Eager CPU · one 128-character window · {torch.get_num_threads()} threads · "
        f"{statistics.median(elapsed):.2f} ms median over 40 forwards"
    )


# Sorted distinct bytes from the training split, in token ID order.
ALPHABET = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def encode(prompt):
    if not prompt:
        raise ValueError("Provide a non-empty prompt")
    unknown = sorted(set(prompt) - set(ALPHABET))
    if unknown:
        raise ValueError(f"Outside the Tiny Shakespeare alphabet: {unknown!r}")
    return torch.tensor([[ALPHABET.index(ch) for ch in prompt[-cpu.CONFIG.context :]]])


@torch.inference_mode()
def run(args):
    if args.length < 1:
        raise ValueError("Length must be positive")
    ids = encode(args.prompt)
    model, mode = load_model(args.weights)
    print(mode)
    generator = torch.Generator().manual_seed(args.seed)
    output = [args.prompt]
    for _ in range(args.length):
        logits = model(ids)[0, -1]
        scores = (logits / 0.8).softmax(-1)
        idx = torch.multinomial(scores, 1, generator=generator)
        output.append(ALPHABET[idx.item()])
        ids = torch.cat((ids, idx[None]), 1)[:, -cpu.CONFIG.context :]
    print("".join(output))
    if args.benchmark:
        benchmark(model, torch.zeros((1, cpu.CONFIG.context), dtype=torch.long))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        default=WEIGHTS,
        help="INT4 release state (default) or static INT8 export",
    )
    parser.add_argument(
        "--benchmark", action="store_true", help="Time 40 eager forwards after 10 warmups"
    )
    parser.add_argument("--prompt", default="ROMEO:\n")
    parser.add_argument("--length", type=int, default=160, help="Number of new characters")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(4)
    try:
        run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
