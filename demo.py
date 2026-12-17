"""Run a trained INT8 model locally with the PyTorch x86 CPU engine."""

import argparse
import hashlib
import statistics
import time
from pathlib import Path

import torch

from benchmarks import cpu

DIGEST = "519d79489b74ded9d93d46c02ef5c56fc19717e52051d1da3b9a20c4c76ca6ad"
WEIGHTS = Path(__file__).with_name("int8.pt")


def load_model(path):
    if not path.is_file():
        raise ValueError(
            "Missing int8.pt. Extract the complete INT8 release or pass --weights PATH."
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected INT8 file. Check its SHA-256 against the release.")
    if "x86" not in torch.backends.quantized.supported_engines:
        raise ValueError("This demo requires a PyTorch CPU build with the x86 quantized engine.")
    torch.backends.quantized.engine = "x86"
    return cpu.load_export(path, int8=True)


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
        f"Eager INT8 · one 128-character window · {torch.get_num_threads()} threads · "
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
    model = load_model(args.weights)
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
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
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
