# Tiny Shakespeare experiments

[Project overview](../README.md) · [Experiment 10 histories](epochs.csv) · [FP32 packing checks](packing.csv)

I split the text into contiguous training (90%), validation (5%) and test (5%) segments. A full training epoch contains 1,003,853 next-character targets, and validation contains 55,769. The pilot has a scheduled endpoint, while later comparisons use each seed's validation-selected minimum. Only early exploratory work reports test scores. Some tables reuse controls from earlier experiments.

## Pilot and GELU controls

In the pilot, I used seed 42 and trained the dense model for 35 epochs. I then repeated a paired cut, full rewind and ten masked epochs three times, before packing and training for 80 compact epochs. The recipe used Adam, no dropout and a shared eight-parameter rational activation. Several training settings changed in the GELU series, so I cannot isolate the effect of the activation.

**Pilot validation BPC · Seed 42**

| Round | After cut | After rewind | After 10 epochs |
| :--- | ---: | ---: | ---: |
| 1 | 4.2763 | 6.5078 | 2.8653 |
| 2 | 3.9778 | 6.4450 | 3.0014 |
| 3 | 4.2356 | 6.4630 | 3.1381 |

[All 15 pilot measurements](earlier/pilot.csv) · [Packing and reload checks](packing.csv)

D is the dense reference. A uses paired L1 selection with original values. A-new keeps A’s locations and replaces the values from an independent parent initialization. B is a fresh small model initialized at its own fan-in. C draws a random structured subset of the untrained parent and keeps the original values at those locations. At a fixed budget, all compact arms have the same dimensions.

For GELU selection, I used the dense model at epoch 20, with two intermediate ten-epoch recoveries before the final reset. All three compact models trained for 90 epochs from their respective starts. Compact timings exclude dense training and mask discovery. In the recorded GELU schedule, discovery included the 90-epoch dense run and both intermediate training stages.

[GELU controls and size sweep](earlier/capacity.csv) · `seconds_at_2_2` and `epoch_at_2_2` · First crossing of 2.2 validation BPC

## Attention and memory

In the A4000 follow-up, the four-coordinate math implementation retained full attention buffers totaling an extra 120 MiB. Temporarily padding to eight coordinates restored efficient attention. Each reported time is the median of seven groups of four BF16 autocast forward/backward passes, without an optimizer.

| Parameters | Coordinates per head | Attention | Time (ms) | Peak (MiB) | Full buffers (MiB) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| 930,941 | 8 · default | efficient | 42.0 | 238.4 | 0 |
| 930,941 | 8 · forced math | math | 55.7 | 355.4 | 120 |
| 506,975 | 4 · default | math | 58.7 | 344.9 | 120 |
| 506,975 | 4 · padded to 8 | efficient | 50.9 | 233.1 | 0 |

[Attention profiles](earlier/attention.csv) · NVIDIA RTX A4000 · PyTorch 2.1.1 · CUDA 12.1

## Residual width

I kept shared residual channel identities aligned from embedding to output, including both branches of every residual addition, and applied LayerNorm over survivors. Each feed-forward neuron kept its incoming row, bias and outgoing column. Within each head, I paired query with key and value with output, using an attention scale of 1/8.

**A · Selected model · Seed 42 · 90 compact epochs · Peak allocated tensor memory during training and validation**

| A · Parameters | Residual | FFN | Per head | Validation BPC | Train (s) | Peak (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 930,941 | 512 | 10 | 8 | 2.3316 | 224.3 | 262.5 |
| 232,829 | 128 | 10 | 8 | 2.6751 | 210.9 | 109.9 |
| 932,897 | 128 | 464 | 8 | 2.1534 | 199.2 | 163.1 |
| 506,975 | 512 | 5 | 4 | 2.5104 | 278.5 | 365.7 |
| 505,841 | 96 | 296 | 8 | 2.2737 | 195.5 | 126.3 |

[Residual width controls](earlier/residual.csv) · [Experiment 1 · Fresh models at comparable sizes](widths.csv) · [Experiment 2 · Initialization controls](initializations.csv)

## Positional encoding

**Experiments 3–7 · Mean best validation BPC · Seeds 42, 43 and 44**

[Experiments 3–9 by seed](earlier/controls.csv) · `fixed` and `compact` refer to the regenerated table.

| CSV condition | First selection | Second selection |
| :--- | :--- | :--- |
| Experiment 4 · e.g. `L1/random` | FFN | Attention |
| Experiment 7 · e.g. `L1/random` | Residual | Attention |
| Experiment 9 · e.g. `Taylor-L1` | Cuts 1 and 2 | Cut 3 |

### Experiment 3 · Residual channels

In Experiment 3, I compared L1 and random residual pairs while holding feed-forward and attention groups fixed within each selection schedule. I repeated each comparison with one common position table generated at width 168.

| FFN and attention selection | Positions | L1 residuals | Random residuals |
| :--- | :--- | ---: | ---: |
| Iterative | Inherited | 2.1417 | **2.1413** |
| Iterative | Regenerated | **2.1380** | 2.1386 |
| One shot | Inherited | 2.1525 | **2.1431** |
| One shot | Regenerated | **2.1375** | 2.1398 |

### Experiment 4 · Feed-forward and attention groups

In Experiment 4, I used random residuals with inherited positions and swapped attention and feed-forward choices separately. Across matched swaps, random attention reduced best validation BPC by 0.00656 on average, and random feed-forward selection by 0.00009.

| FFN selection | L1 attention | Random attention |
| :--- | ---: | ---: |
| L1 | 2.1413 | **2.1357** |
| Random | 2.1421 | **2.1347** |

### Experiments 5 and 6 · Frequencies

Experiments 5 and 6 kept one-shot L1 masks and starting values identical. A common shuffle of positional pairs still favored compact frequencies. Restoring twelve pairs in an underrepresented frequency band did worse than replacing twelve pairs within the high-frequency band on all three seeds. I could not explain the result through one missing band.

| Position table | Seed 42 | Seed 43 | Seed 44 | Mean BPC |
| :--- | ---: | ---: | ---: | ---: |
| Inherited | 2.1534 | 2.1553 | 2.1487 | 2.1525 |
| Regenerated | 2.1331 | 2.1404 | 2.1389 | 2.1375 |
| Inherited · shuffled | 2.1496 | 2.1487 | 2.1579 | 2.1520 |
| Regenerated · shuffled | 2.1362 | 2.1435 | 2.1423 | 2.1407 |
| Restore 12 pairs | 2.1502 | 2.1487 | 2.1579 | 2.1523 |
| Replace 12 fast pairs | 2.1457 | 2.1423 | 2.1452 | 2.1444 |

### Experiment 7 · Residual and attention groups

In Experiment 7, I changed attention and residual selection while keeping L1 feed-forward survivors and shared compact positions. On random residuals, the attention ranking reversed for all three seeds relative to Experiment 4.

| Residual selection | L1 attention | Random attention |
| :--- | ---: | ---: |
| L1 | **2.1380** | 2.1395 |
| Random | **2.1386** | 2.1455 |

## Ranking and rewinding

Experiments 8 and 9 use inherited positions for two intermediate rounds and regenerate only the final table. Experiment 9 reuses both unchanged policies from Experiment 8 to compare switching after the second cut.

| Mean BPC before rewind | L1 | Taylor | Random |
| :--- | ---: | ---: | ---: |
| Cut 1 | 4.0641 | **3.6851** | 4.0369 |
| Cut 2 | 3.8172 | **3.6184** | 3.7606 |
| Cut 3 | 3.8141 | **3.6803** | 3.7626 |

[Experiment 8 · Before and after each cut](earlier/ranking-cuts.csv) · [Experiment 9 · Both switches and their controls](earlier/controls.csv)

## Experiment 10

[All 36 cuts](cuts.csv) · `source_bpc` before pruning · `cut_bpc` after pruning · `restart_bpc` after the weight decision · `end_bpc` at the last epoch

[GELU transformer](../src/model.py) · Six blocks · Eight heads · 65 characters · Context 128 · [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) · 90/5/5 split

| Stage | Residual width | Feed-forward width | Coordinates per head | Parameters | Epochs |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Dense checkpoint | 512 | 1,024 | 64 | 12,672,065 | Selected at 20 |
| R1 | 354 | 695 | 32 | 5,188,919 | 10 |
| R2 | 244 | 472 | 16 | 2,174,009 | 10 |
| Final | 168 | 320 | 8 | 932,369 | 90 |

- Per epoch · 1,003,853 training targets · 55,769 validation targets · Batch 32 · Four gradient accumulation steps
- AdamW · Dropout 0.20 · Cosine decay from 0.001 to 0.0001 · Warmup 12 updates in R1 and R2, 110 in the final stage
- [Selection](../src/ranking.py) · Paired residual channels, feed-forward neurons, query/key and value/output coordinates within each head · Taylor calibration over the full training split
- [Packing](../src/packing.py) · Inherited sine/cosine columns · Attention scale 1/8 · Layer normalization over surviving channels

I reused the L1 rewind results from Experiment 2. For Taylor rewinding, I took the first two rounds and the final mask from Experiment 8, then repeated the final stage with inherited position columns. I ran both continuation experiments from the dense checkpoints. AdamW resets at each cut, so optimizer moments do not transfer.

### The third cut

| Mean validation BPC | Before cut 3 | After cut | After weight decision | Epoch 1 | Epoch 10 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| L1 · rewind | 2.8280 | 3.8141 | 6.2599 | 4.0780 | 2.8615 |
| L1 · continue | 2.1062 | 4.1463 | 4.1463 | 2.9394 | 2.2025 |
| Taylor · rewind | 2.7748 | 3.6803 | 6.1189 | 4.0311 | 2.8049 |
| Taylor · continue | 2.0984 | 3.9663 | 3.9663 | 2.8409 | 2.1883 |

### Validation after recovery

The dense reference averaged **2.0981 validation BPC** at epoch 20 with a different training budget. Experiment 10 used validation scores only.

[Per-seed results](summary.csv) · Best validation BPC in 90 final epochs · Mean validation accuracy at the selected checkpoints

| Policy | Seed 42 | Seed 43 | Seed 44 | Mean BPC | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| L1 · rewind | 2.1576 | 2.1342 | 2.1334 | 2.1417 | 55.40% |
| L1 · continue | 2.0539 | 2.0533 | 2.0527 | 2.0533 | 57.45% |
| Taylor · rewind | 2.1214 | 2.1170 | 2.1219 | 2.1201 | 55.90% |
| Taylor · continue | 2.0354 | 2.0346 | 2.0401 | 2.0367 | 57.58% |

Across 21 new comparisons in Experiment 10, all 1,171,149 FP32 top next-character predictions matched between masked and packed models. The same 55,769 validation targets recur in each check, so they are not independent samples. The largest absolute logit difference was at most `8.59e-6`.

### Which locations survived?

[Shared parameter locations](overlap.csv) · Intersection in original coordinates divided by the number retained in one model · Mean over three seeds

| Rewind vs continue | After cut 1 | After cut 2 | After cut 3 |
| :--- | ---: | ---: | ---: |
| L1 | 100.00% | 51.25% | 26.35% |
| Taylor | 100.00% | 45.53% | 24.68% |

### Time to match the dense parent

Starting from the trained parent, I counted two ten-epoch recovery phases, calibration and final training until the parent's own validation minimum was matched. I excluded parent training, validation, packing, other setup, I/O and ordinary ranking. A4000 timings came from different sessions.

| Policy | Early rounds (s) | Taylor calibration (s) | First match · epochs for 42 / 43 / 44 | Total to match (s) |
| :--- | ---: | ---: | ---: | ---: |
| L1 · rewind | 59.9 | 0.0 | — / — / — | — |
| L1 · continue | 59.3 | 0.0 | 36 / 30 / 28 | 127.3 |
| Taylor · rewind | 59.0 | 30.3 | — / — / — | — |
| Taylor · continue | 59.8 | 31.4 | 30 / 24 / 22 | 146.1 |

[Recovery and scoring times by seed](costs.csv) · A dash means the model never matched its dense parent in 90 final epochs.

## Quick check

This repository contains the measurements, core model code and CPU checks. It omits the full training runner. The checks run without large weights or data downloads.

[CPU example of three cuts and both weight policies](../tests/test_pruning.py) · [Metric checks](../tests/test_results.py)
