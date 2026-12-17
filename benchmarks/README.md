# Post-training precision and CPU inference

[Research overview](../README.md) · [Calibration and validation](cpu.py) · [Latency](runtime.py) · [Process memory](memory.py)

## Checkpoint and calibration

I calibrated the seed 42 Experiment 10 checkpoint using 128 evenly spaced, nonoverlapping training windows of 128 characters. The model inherited positions and was selected at its best validation epoch, 87. I evaluated 55,769 validation targets once each, excluding padding, and reported BPC. The SHA-256 check fixes the original corpus and the train/validation boundaries. Calibration uses fixed scales so that later characters cannot change earlier logits through a shared dynamic range. I changed the second half of a window and checked the first 64 outputs for exact equality.

I applied static post-training INT8 to every linear layer after compression and final training, without fine-tuning. Weights use signed per-output-channel quantization. I calibrated activation scales from training minima and maxima, mapping the observed input range to codes 0–127 and the output range to 0–255. Projection outputs are dequantized. Layer normalization, attention products and nonlinearities remain FP32.

I compared the reloaded FP32 and INT8 models over all validation targets. Within each format, the first eight inputs produced identical logits before and after saving. INT8 changed 2,837 of 55,769 top predictions. Correct predictions went from 32,151 to 32,062.

## Forward latency

On a shared Paperspace Xeon Gold 5315Y, I used Linux, PyTorch 2.1.1+cu121, CPU inference mode and the x86 engine. The first run used four-thread eager execution. The follow-up used one and four threads. I alternated formats on the same first preprocessed validation inputs per batch, with 10 warmups and 40 timed forwards per format. Median and nearest-rank p90 exclude I/O and compilation.

I used `torch.jit.trace` followed by `torch.jit.freeze` with numeric optimizations disabled. I checked exact eager and frozen logit matches only on the first validation batches of 1 and 8, at fixed input geometry. The frozen models also reproduced the complete validation summary.

**Milliseconds per batch · Speedup = median FP32 time / median INT8 time**

| Threads | Execution | Batch | FP32 | INT8 | Speedup | FP32 p90 | INT8 p90 |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Eager | 1 | 6.99 | 7.23 | 0.97× | 7.69 | 8.28 |
| 1 | Eager | 8 | 60.49 | 58.50 | 1.03× | 65.37 | 64.08 |
| 1 | Frozen | 1 | 5.57 | 4.48 | 1.24× | 5.86 | 4.93 |
| 1 | Frozen | 8 | 49.17 | 44.81 | 1.10× | 52.78 | 48.06 |
| 4 | Eager | 1 | 4.23 | 4.99 | 0.85× | 4.96 | 5.71 |
| 4 | Eager | 8 | 25.16 | 24.23 | 1.04× | 27.78 | 28.01 |
| 4 | Frozen | 1 | 3.27 | 2.88 | 1.14× | 3.76 | 3.37 |
| 4 | Frozen | 8 | 17.13 | 15.36 | 1.12× | 19.43 | 17.76 |

The table and [figure](../assets/cpu-latency.svg) use the [follow-up measurements](../results/runtime.json). The [first run](../results/cpu.json) includes a separate eager timing sample and one memory reading per format. All paired arrays list FP32 first and INT8 second.

## Process memory

For each format, I used three fresh Linux processes and recorded `VmRSS` from `/proc/self/status` after imports and again after ten eager forwards of eight zero inputs on four threads. `VmHWM` includes the load. These process measurements include runtime and allocator memory and do not isolate model RAM.

**Median and range in MiB · [Three independent processes per format](../results/memory.json)**

| Format | Before load | After warmup | Peak including load |
| :--- | ---: | ---: | ---: |
| FP32 | 337.0 (336.8–337.1) | 393.9 (371.6–399.3) | 402.8 (402.7–406.9) |
| INT8 | 337.0 (337.0–337.1) | 381.6 (380.5–395.5) | 409.0 (408.0–410.7) |

Warm RSS ranges overlapped across three processes. Peak RSS rose from 412,388–416,624 to 417,804–420,516 KiB, even as state storage fell from 3.85 to 1.23 MB.

## Precision comparison

I independently converted the same trained FP32 checkpoint without fine-tuning. For CPU INT8, I quantized linear weights and activations statically with the x86 engine. FP16 stores floating state in half precision. INT4 and INT2 pack linear weights with unsigned affine min-max ranges including zero, in groups of 32 input weights per output row, with zero-padded tails, FP16 scales, and uint8 zero points. Other tensors remain unchanged. I decode INT4 and INT2 to FP32 for inference. Native FP16 runs in CUDA half precision.

**55,769 validation targets · Seed 42 · Changed predictions relative to FP32 on the same device**

| State and execution | MB | Correct | Accuracy | BPC | Changed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 3.850 | 32,151 | 57.650% | 2.035383 | 0 |
| FP16 · CUDA | 1.943 | 32,149 | 57.647% | 2.035389 | 44 |
| FP16 · restored to FP32 | 1.943 | 32,147 | 57.643% | 2.035387 | 13 |
| INT8 · x86 | 1.234 | 32,062 | 57.491% | 2.041302 | 2,837 |
| INT4 | 0.793 | 31,961 | 57.310% | 2.051958 | 4,045 |
| INT2 | 0.545 | 25,351 | 45.457% | 2.710281 | 21,681 |

I measured INT8 validation on an Intel Xeon Gold 5315Y CPU with four threads and the x86 PyTorch engine. I measured the other plotted formats on an NVIDIA RTX A4000. The [figure](../assets/precision.svg) compares decimal state file sizes with validation quality for the same trained checkpoint. Sizes include padding, metadata and unconverted tensors. The FP16 rows use the same file. Restoring its weights to FP32 isolates the effect of rounding them before the forward pass. INT8 also quantizes activations, so this comparison changes more than weight precision alone.

[GPU measurements](../results/precision.json) · [CPU measurements](../results/cpu.json) · [Conversion and evaluation](precision.py) · [Plot script](../figures/precision.py)

## Reproduction

Weights stay outside Git. Reproduction requires the archived checkpoint with its matching SHA-256. CPU tests run without the checkpoint. Run from the repository root with an x86 PyTorch build. The memory study requires Linux.

```sh
python -m pip install -r requirements.txt
python -m benchmarks.cpu --checkpoint checkpoints/final_best.pt --data data/input.txt --out checkpoints/cpu
python -m benchmarks.runtime --folder checkpoints/cpu --data data/input.txt
python -m benchmarks.memory --folder checkpoints/cpu
```

| Artifact | SHA-256 |
| :--- | :--- |
| Source checkpoint | `35fd52547fc134f18a5506d23a959b0008440527b76c3228bd780184fc62c4d2` |
| INT4 release state | `d60f692cf0c3e52ae1bdcad61d249c2641ec013bf7494247bf7938fa6ca8437b` |
| INT8 export | `519d79489b74ded9d93d46c02ef5c56fc19717e52051d1da3b9a20c4c76ca6ad` |

To run the static INT8 export from the reproduction step, use `checkpoints/cpu/int8.pt`.

```python
import torch

from benchmarks.cpu import load_export

torch.backends.quantized.engine = "x86"
model = load_export("checkpoints/cpu/int8.pt", int8=True)
```

[Rebuild the figure](../figures/cpu.py) with `python -m figures.cpu` using the plotting dependencies in [figures/plot.py](../figures/plot.py).

### Rebuild the precision comparison

I use the precision script with `--device cpu` by default or `--device cuda` for A4000 measurements. Both run FP32 and decoded FP16, INT4, and INT2 in FP32. CUDA additionally measures native FP16. INT8 is separate. Use a new output directory and the original FP32 checkpoint. File sizes can vary with the PyTorch version.

```sh
python -m benchmarks.precision --checkpoint checkpoints/final_best.pt --data data/input.txt --device cuda --out checkpoints/precision
python -m figures.precision
```

### Run the INT4 demo

The [INT4 release](https://github.com/MaTichy/pruning-in-language-transformers/releases/tag/int4-v1) contains `shakespeare-int4-cpu.zip`. I packed linear weights at 4 bits in groups of 32 with a scale and zero point. The demo includes the trained state, model definition and loader, and unpacks weights once into FP32 for CPU inference.

The `--benchmark` option measures median latency across 40 eager FP32 forward passes on four threads after ten warmups. It times one 128-character window, excluding generation. The [demo](../demo.py) checks the SHA-256 before loading. To run the archived static INT8 export on x86 instead, pass `--weights checkpoints/cpu/int8.pt`.
