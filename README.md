# Pruning in Language Transformers

**03 / 03** · Tiny Shakespeare · Independent study · December 2026

[Experiment guide](results/README.md) · [Model](src/model.py) · [Ranking](src/ranking.py) · [Packing](src/packing.py) · [Quick check](#quick-check)

I studied model compression as a student research assistant at TU Darmstadt’s [AIML Lab](https://www.aiml.informatik.tu-darmstadt.de/). A subsequent [independent vision study](https://github.com/MaTichy/lottery-tickets-as-dense-networks-imagenette) showed I could compress a pruned vision transformer without changing its predicted classes on my validation set.

Does this transfer to next-character prediction? Do the original starting weights confer an advantage?

I chose [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) for a **proof of concept**. I could cover the entire training split each epoch and repeat the comparisons across initializations before committing to larger, more expensive language models.

I trained a causal transformer to predict the next character using six blocks, eight attention heads and 128 characters of context. I report loss in **bits per character (BPC)**. Lower BPC means the model assigned more probability to the correct next character.

## Would packing preserve next-character predictions?

I started with seed 42 and a shared learnable rational activation. I made three cuts to feed-forward network (FFN) neurons and attention coordinates, keeping connected groups paired. After each cut, I rewound all surviving trainable values to their original initialization and trained for ten epochs. After the third recovery, I packed the network by removing disabled rows and columns.

| Seed 42 | Parameters | Validation BPC | Test BPC | Test accuracy |
| :--- | ---: | ---: | ---: | ---: |
| Dense · 35 epochs | 12,672,073 | 2.4793 | 2.6431 | 47.75% |
| Masked · after round 3 | 12,672,073 | 3.1381 | 3.1689 | 35.36% |
| Packed · before further training | 3,480,895 | 3.1381 | 3.1689 | 35.36% |
| Packed · 80 more epochs | 3,480,895 | 2.3951 | 2.5737 | 48.22% |

The masked and packed models agreed on the next character at **all 55,769 validation positions**. Their maximum absolute logit difference was `2.96e-5`. The compact model trained for another 80 epochs, so its lower final test loss included extra training. Did the surviving starting values help, or was the compact architecture enough?

[Pilot measurements](results/earlier/pilot.csv) · [Packing and reload checks](results/packing.csv)

## Did the selected network learn faster?

I started a new series with GELU, dropout and AdamW. I ranked connected rows and columns by the product of their L1 norms. The L1 and random subsets inherited values at different locations from the same untrained parent. I also trained a fresh model at the compact width. I trained each model for 90 epochs and selected checkpoints by validation loss.

**12.67M dense parameters · 3.48M per compact model**

| GELU · seed 42 parent | Best epoch | Validation BPC | Test BPC | Test accuracy | Seconds to 2.2 validation BPC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| D · Dense parent | 20 | 2.0912 | 2.3384 | 53.69% | 58.9 |
| A · L1 selection | 78 | 2.1025 | 2.3836 | 53.73% | 79.7 |
| B · Fresh compact | 87 | 2.0970 | 2.3541 | 53.92% | 85.6 |
| C · Random subset | 81 | 2.0965 | 2.3722 | 53.99% | 79.4 |

The selected model ran faster per epoch. Even excluding mask discovery, it took 79.7 seconds to reach 2.2 validation BPC, compared with 58.9 for the dense model. All three compact models finished close together. Would survivor selection matter more with less capacity?

## How small could I make the model?

I kept the residual stream at 512 channels across all six blocks and changed only feed-forward and attention widths. At 2.63M parameters, all three compact models stayed within my chosen tolerance of 0.05 validation BPC above the dense parent. At 1.79M, none did.

**Best validation BPC · 90 training epochs · Peak allocated tensor memory**

| Parameters | A · L1 | B · Fresh | C · Random | A · 90 epochs (s) | A · Peak (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 3,480,887 | 2.1025 | 2.0970 | 2.0965 | 275.4 | 346.9 |
| 2,632,955 | 2.1244 | 2.1139 | 2.1154 | 252.4 | 321.5 |
| 1,785,023 | 2.1620 | 2.1567 | 2.1659 | 245.9 | 293.9 |
| 930,941 | 2.3316 | 2.3382 | 2.3331 | 224.3 | 262.5 |
| 506,975 | 2.5104 | 2.5279 | 2.5159 | 278.5 | 365.7 |

The 0.51M model used more memory and trained more slowly than the 0.93M model. [A follow-up](results/README.md#attention-and-memory) traced this to four coordinates per head triggering a less efficient attention implementation on the RTX A4000.

At 0.93M parameters, each block had only ten feed-forward units left. Narrowing the 512-wide residual stream consistently across blocks hurt by itself, but using the freed parameters to widen feed-forward layers helped every initialization.

[Capacity sweep](results/earlier/capacity.csv) · [Residual width and hardware measurements](results/README.md#residual-width)

### How should I divide a fixed parameter budget?

In Experiment 1, I held eight heads at eight coordinates each and varied residual and feed-forward widths. I trained three fresh models from scratch with seed 42, each near 0.93M parameters. I chose **168 residual channels and 320 feed-forward units** for the next comparisons because this model had the lowest validation loss of the three.

| Residual channels | FFN units | Parameters | Best validation BPC |
| :--- | ---: | ---: | ---: |
| 96 | 664 | 931,985 | 2.1549 |
| 128 | 464 | 932,897 | 2.1481 |
| 168 | 320 | 932,369 | **2.1411** |

[Experiment 1 · Widths](results/widths.csv) · [How the channels stay aligned](results/README.md#residual-width)

## Did original values or selected connections matter?

In Experiment 2, I used the same 932,369-parameter shape with three independent parent seeds, 42 through 44. I held the L1-selected locations and positional columns fixed and replaced the original values with entries from an independently initialized full-width model. For each model, I took the best validation BPC over 90 final epochs per seed and averaged those three scores.

| Starting weights | Seed 42 | Seed 43 | Seed 44 | Mean BPC |
| :--- | ---: | ---: | ---: | ---: |
| A · L1, original values | 2.1576 | 2.1342 | 2.1334 | 2.1417 |
| A-new · Same indices, replacement values | 2.1608 | 2.1439 | 2.1622 | 2.1556 |
| B · Fresh compact | 2.1420 | 2.1487 | 2.1429 | 2.1445 |
| C · Random subset, original values | 2.1258 | 2.1356 | 2.1426 | 2.1347 |

Original values beat replacements on all three seeds. The random subset had the lowest mean, but won on only one seed.

[Experiment 2 · Starting values and seeds](results/initializations.csv)

## How did positional information affect the result?

Changing residual channels also changed the frequencies in the sinusoidal positional encoding. Should I inherit the selected sine and cosine columns from the original table, or generate a common table at the compact width?

In Experiment 3, I compared L1 and random residual masks, keeping feed-forward and attention groups fixed within each pair. Changing only the positional table reversed the winner in all six comparisons across one-shot and iterative selection with three seeds each.

In Experiment 4, I used random residuals with inherited positions and swapped attention and feed-forward choices separately. Across matched swaps, random attention reduced best validation BPC by 0.00656 on average, and random feed-forward selection by 0.00009.

Experiments 5 and 6 kept one-shot L1 masks and starting values identical. Regenerating the table lowered mean BPC from **2.1525 to 2.1375**. The advantage persisted when I shuffled both sets of frequency pairs. Replacing twelve frequency pairs to fill a gap in the spectrum did worse than replacing twelve pairs within the high-frequency band.

In Experiment 7, I returned to the attention comparison with the regenerated table.

**Mean best validation BPC · Random residual channels and L1-selected feed-forward neurons**

| Position table | L1 attention | Random attention |
| :--- | ---: | ---: |
| Inherited · Experiment 4 | 2.1413 | **2.1357** |
| Regenerated · Experiment 7 | **2.1386** | 2.1455 |

Random attention won with inherited positions on every seed. L1-selected attention won with regenerated positions on every seed.

[Experiments 3–7 · Residual channels, attention and positional frequencies](results/README.md#positional-encoding)

## Which pruning rule worked best after rewinding?

In Experiments 8 and 9, I rewound after each cut and used a common regenerated position table for final training. I compared [paired L1](src/ranking.py) with first-order Taylor scoring, which estimates loss sensitivity to weakening each group using all training windows. Taylor gave the lowest mean BPC immediately after each cut.

**Mean best validation BPC after training · Regenerated final positions**

| Cuts 1 and 2 | Cut 3 | Mean best validation BPC |
| :--- | :--- | ---: |
| L1 | L1 | **2.1380** |
| Taylor | L1 | 2.1428 |
| L1 | Taylor | 2.1458 |
| Taylor | Taylor | 2.1460 |
| Random | Random | 2.1486 |
| Fresh compact | No pruning | 2.1445 |

L1 throughout gave the lowest mean loss and won on all three seeds, even after I tried two hybrid schedules that switched methods after cut two. Was rewinding discarding precisely what Taylor protected?

[Experiments 8–9 · Scores after each cut and after recovery](results/README.md#ranking-and-rewinding)

## What happens if I keep the trained weights?

In Experiment 10, I compared rewinding all surviving weights after each cut with keeping their trained values. Both approaches restarted AdamW. I inherited the surviving position columns in all four cases.

![Causal attention and paired residual channels feed three pruning rounds. L1 or Taylor selects groups, followed by rewinding or continued training with a fresh optimizer.](assets/architecture.svg) 

![One cut step by step: causal attention, sine and cosine pairs, rank and pack with L1 or Taylor, then rewind or continue training with a fresh optimizer.](assets/figure.svg)

**Mean best validation BPC · Experiments 8–10**

| Final positions | Training after cuts | L1 | Taylor |
| :--- | :--- | ---: | ---: |
| Regenerated | Rewind | **2.1380** | 2.1460 |
| Inherited | Rewind | 2.1417 | **2.1201** |
| Inherited | Continue | 2.0533 | **2.0367** |

Among the rewound models, changing only the final position table reversed the L1 versus Taylor ranking on all three seeds. Within each method, the final masks and initialization stayed the same across position settings. I did not test continuation with regenerated positions.

Taylor with continued training had the lowest validation loss on all three seeds. Mean BPC rose from 2.0984 to 3.9663 at cut three, then recovered to 2.1883 after ten epochs. Packing preserved every top prediction across [21 new checks](results/packing.csv).

![Full and late-training panels show mean validation bits per character across seeds 42 to 44, with shaded minimum to maximum ranges. Continued training recovers faster than rewinding for L1 and Taylor.](assets/recovery.svg)

[View the plotting script](figures/plot.py)

The two Taylor runs for each seed made the same first cut. As training diverged, later cuts changed. By the third cut, the two models shared just [24.7% of the surviving parameter locations](results/overlap.csv) on average. Both the learned values and the selected connections differed.

Taylor continuation matched the dense parent’s BPC six epochs earlier than L1 on every seed. Including scoring and earlier training, L1 continuation was faster overall with a trained parent available (**127.3 vs 146.1 seconds**).

[Experiment 10 · Schedule, overlap and timings](results/README.md#experiment-10) · [Per-seed results](results/summary.csv) · [All 1,320 epochs](results/epochs.csv)

## Did INT8 speed up the compressed language model?

I took the seed-42 Taylor continuation model from Experiment 10, with inherited positions and the best validation score at epoch 87. Could the same final quantization step I tried on vision models also help here? I converted all 25 linear layers to static INT8 without further training.

**932,369 parameters · Xeon Gold 5315Y · Four CPU threads · Median times per batch**

| Measure | Compressed FP32 | Compressed INT8 |
| :--- | ---: | ---: |
| Saved model state (MB) | 3.85 | 1.23 |
| Next-character accuracy | 57.65% | 57.49% |
| Bits per character | 2.0354 | 2.0413 |
| Eager · one 128-character window (ms) | 4.23 | 4.99 |
| Frozen · one 128-character window (ms) | 3.27 | 2.88 |
| Frozen · batch of eight (ms) | 17.13 | 15.36 |
| Median peak process memory · eager (MiB) | 402.8 | 409.0 |

For one window, INT8 was slower in eager execution. Freezing both models for inference reversed the result. INT8 delivered a **1.14× speedup** at batch one and **1.12×** at batch eight. These timings cover full windows. Generating one character at a time is a separate workload.

![Median forward latency at four threads compares FP32 and INT8 in eager and frozen execution. Separate panels show batches of one and eight.](assets/cpu-latency.svg)

INT8 reduced the saved state by **67.9%**. The process already used about 337 MiB before loading. Restoring the INT8 state briefly creates FP32 tensors. Peak process memory includes these temporary allocations, the runtime and inference. Warm memory ranges overlapped across three runs per format. I used one seed and selected the checkpoint on the same validation split. There was no fresh test set or direct speed baseline against the unpruned model.

**Implications for larger models.** A larger model could benefit more if linear projections dominate latency. I would measure prompt processing and cached token generation separately, including memory for the key–value cache. If activation outliers hurt quality, I would compare [SmoothQuant](https://proceedings.mlr.press/v202/xiao23c.html) as a calibration alternative.

[Read the methods](benchmarks/README.md) · [View benchmark code](benchmarks/cpu.py) · [View plot script](figures/cpu.py)

## How does lower precision affect character prediction?

I converted the same trained FP32 model independently to each format without fine-tuning. I ran static INT8 on the Xeon CPU and the other formats on an RTX A4000. FP16 ran in half precision. For **INT4 and INT2**, I packed the linear weights and restored them to FP32 before inference.

![Saved model size and bits per character. FP32 uses 3.85 MB at 2.0354 BPC, FP16 1.94 MB at 2.0354, INT8 1.23 MB at 2.0413, INT4 0.79 MB at 2.0520 and INT2 0.55 MB at 2.7103.](assets/precision.svg)

At **0.79 MB**, INT4 increased validation loss from 2.0354 to 2.0520 bits per character. INT2 saved another 0.25 MB, but loss rose to **2.7103**. I selected this checkpoint on the same validation split, so the comparison needs confirmation on independent data.

The packed formats measure storage and validation quality. To test speed and memory on larger models, I would benchmark kernels that operate directly on the packed weights.

[Precision methods](benchmarks/README.md#precision-comparison) · [Measurements](results/precision.json) · [INT8 measurements](results/cpu.json) · [Plot script](figures/precision.py)

## What transferred, and what remains open before scaling?

On Tiny Shakespeare, paired pruning and dense packing worked at 932,369 parameters, **92.64% fewer** than the original 12,672,065. Original starting values helped when I held the mask fixed. The best result came from retaining learned weights. These measurements do not establish a faster-training winning ticket.

The final comparison used three seeds and the same validation split throughout. The models had different training budgets. The dense reference averaged **2.0981 validation BPC** at epoch 20. I collected no test scores for Experiment 10.

Before claiming transfer to larger models, I would evaluate independently on a larger corpus under matched compute, count discovery and scoring costs, and include direct compact and random controls.

## Quick check

The CPU tests [recompute the final validation means](tests/test_results.py) and [compare masked and packed logits](tests/test_pruning.py) on synthetic tokens. They run without training or downloading checkpoints.

Python 3.10+ · CPU · [PyTorch](requirements.txt)

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Try the text generator

[Download the INT4 demo](https://github.com/MaTichy/pruning-in-language-transformers/releases/tag/int4-v1) · `shakespeare-int4-cpu.zip` · [Python source](demo.py)

The ZIP includes the model definition, trained weights and loader. The loader unpacks the 4-bit linear weights once into FP32 for CPU inference. No GPU or training data is required.

Extract the ZIP and run the provided commands in the directory containing `demo.py` using Python 3.10 or later and a CPU build of PyTorch.

```sh
python -m pip install -r requirements.txt
python demo.py --benchmark
```

The demo continues a prompt one character at a time using up to 128 characters of context and seed 42 by default. Run `python demo.py` to start with `ROMEO:`. Try `python demo.py --prompt "JULIET:" --length 200 --seed 42`.

---

[01 · Bachelor’s thesis](https://github.com/MaTichy/harnessing-the-power-of-pruning-and-learnable-activations-in-transformer-networks)  ·  [02 · Lottery Tickets as Dense Networks](https://github.com/MaTichy/lottery-tickets-as-dense-networks-imagenette)  ·  **03 · Language pruning**
