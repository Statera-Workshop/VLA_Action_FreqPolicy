# VLA_Action_FreqPolicy

**PAI-SG Phase 11 `FreqPolicy` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| FreqPolicy | `control.action_policy` | supervised (imitation) | from_scratch action expert on a frozen public VLM, S budget | pass | 0.985 | 6 / 6 |

## Method

End points predicted at two flow times must agree in the frequency domain (adaptive weights); actions are generated in ONE step. Reference: perfect motion to a random block and a random plate, i.e. the instruction is ignored; minimum = reference + 0.20. Base shared by the VLA repositories of this phase: frozen public SmolVLM-256M-Instruct (first 12 language layers, Apache-2.0) and a flow-matching action expert (4 layers, 384 wide), the layout of SmolVLA at a smaller size. In all of them two pointer queries made from the instruction attend to the image tokens, trained with an auxiliary loss on the demonstrated block and plate positions (not part of the papers). **These are not the SmolVLA weights and not the authors' base model.**

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Su et al., FreqPolicy: Efficient flow-based visuomotor policy via frequency consistency, NeurIPS 2025

## Results

Data: synthetic 2D table world written for this check (3 blocks and 2 plates of 5 different colours, instruction "put the <colour> block on the <colour> plate"); 6,000 frames from a noisy scripted expert; 200 fixed test scenes in closed loop.

Value: closed-loop success rate (right block released on the right plate within 48 steps).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `va_freqpolicy` | 0.985 | 0.165 | 0.365 | 0.472 -> 0.005 | pass |
| 778 | `va_freqpolicy_s778` | 1.000 | 0.165 | 0.365 | 0.449 -> 0.005 | pass |
| 779 | `va_freqpolicy_s779` | 0.660 | 0.165 | 0.365 | 0.677 -> 0.037 | pass |
| 780 | `va_freqpolicy_s780` | 0.995 | 0.165 | 0.365 | 0.441 -> 0.005 | pass |
| 781 | `va_freqpolicy_s781` | 0.995 | 0.165 | 0.365 | 0.424 -> 0.005 | pass |
| 782 | `va_freqpolicy_s782` | 0.675 | 0.165 | 0.365 | 0.657 -> 0.037 | pass |

All 6 finished seeds: mean 0.885, range 0.660 - 1.000 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| trained_params | 14618117 |
| base | SmolVLM-256M-Instruct (first 12 language layers, frozen) + flow-matching expert |
| bs | 32 |
| demos | 6000 |
| simple_reference | 0.165 |
| train_min | 15.0 |
| peak_vram_gb | 2.23 |

</details>

One synthetic task with simple graphics and idealised gripping. This says nothing about LIBERO, SimplerEnv or real robots, and speed-ups claimed in the paper were not measured.

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `va_freqpolicy_model.pth` (117.0 MB), SHA-256 `35617bb3f5d671feac3801c44404f398869f28a1cae83b5ea2421e1dbdf74bc9`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_vla.py --model freqpolicy --name va_freqpolicy
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
