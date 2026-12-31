# RMDM v2

This repository has been updated to RMDM v2, the upgraded version of [Physics-Informed Representation Alignment for Sparse Radio-Map Reconstruction](https://arxiv.org/abs/2501.19160) (ACM MM 2025). v1 is no longer supported.

[Interactive demo](https://hxxxz0.github.io/RMDM/) · [CPU ONNX download](https://hxxxz0.github.io/RMDM/mini.onnx?v=5253ef6) · [Export and benchmarks](web/README.md)

## Results

[RadioMapSeer](https://radiomapseer.github.io/) test set:

| Task | NMSE | RMSE | SSIM | Checkpoint |
|---|---:|---:|---:|---|
| Static maps (SRM) | 0.00214 | 0.0085 | 0.9766 | [srm.pt](https://github.com/Hxxxz0/RMDM/releases/download/v2.0/srm.pt) |
| With cars (DRM) | 0.00266 | 0.0095 | 0.9692 | [drm.pt](https://github.com/Hxxxz0/RMDM/releases/download/v2.0/drm.pt) |
| Sparse, 1–10% measured | 0.00073 | 0.0053 | 0.9945 | [sparse.pt](https://github.com/Hxxxz0/RMDM/releases/download/v2.0/sparse.pt) |

Predictions are averaged over the 8 rotations and reflections of the map. Maps are shuffled with seed 42 and split 500 / 100 / 100 (train / validation / test), 80 transmitters each. Gain is `max(0, png / 255 - 0.2) / 0.8` and metrics are averaged per field. For the sparse task, each block of a 4×4 grid is sampled at its own random rate between 1% and 10%.

## Usage

Linux, Python 3.10–3.12, [uv](https://docs.astral.sh/uv/), and a CUDA GPU for training.

```bash
uv sync --locked --python 3.11 --group compile
source .venv/bin/activate
phyrmdm prepare --download data/raw --out data/packed   # about 25 GB
```

```bash
# predict one map from 256×256 PNGs (add --cars, or --samples and --sample-mask)
phyrmdm predict --checkpoint srm.pt --buildings buildings.png --tx tx.png --out map.png

# reproduce a row of the table
phyrmdm evaluate --checkpoint srm.pt --data data/packed --split test --out results/srm
```

```bash
# train: static maps first, the other two tasks start from it
run() { python -m torch.distributed.run --standalone --nproc_per_node "$1" -m phyrmdm.train \
    --data data/packed --compile "${@:2}"; }

run 3 --task srm    --out runs/srm    --steps 50000 --lr 3e-4
run 2 --task drm    --out runs/drm    --steps 30000 --lr 2e-4 --init runs/srm/ema.pt
run 2 --task sparse --out runs/sparse --steps 24000 --lr 2e-4 --init runs/srm/ema.pt
```

## Small models

`mini` (1.0M parameters) and `small` (7.9M) predict a map with one forward pass of a single network. They are trained on the training maps plus extra layouts labelled by the released SRM model (distillation). `phyrmdm synth` builds the layouts from quadrants of training maps only.

The six regression models were trained at [5253ef6](https://github.com/Hxxxz0/RMDM/tree/5253ef621eedee63bfcffcbc49808d551f6746a3) with seed 42. We froze the final EMA checkpoints before testing. The table uses the same 8,000 test fields and eight views as v2 above. Sparse measurements cover 5.505% of pixels on average. The [browser demo](web/README.md) uses the mini SRM checkpoint with a single view.

| Model | Task | NMSE | RMSE | SSIM | Unobserved NMSE |
|---|---|---:|---:|---:|---:|
| mini | SRM | 0.0038139 | 0.0116720 | 0.96159 | — |
| mini | DRM | 0.0048166 | 0.0131430 | 0.94919 | — |
| mini | Sparse | 0.0015997 | 0.0078736 | 0.98787 | 0.0016926 |
| small | SRM | 0.0025520 | 0.0093935 | 0.97214 | — |
| small | DRM | 0.0032625 | 0.0106359 | 0.96271 | — |
| small | Sparse | 0.0009445 | 0.0060091 | 0.99230 | 0.0009994 |

```bash
phyrmdm synth --data data/packed --teacher srm.pt --out data/synth --first 0 --count 1000
phyrmdm synth --data data/packed --teacher srm.pt --out data/synth --first 1000 --count 1000

# `run` as defined above; use --size mini for the 1.0M model
run 1 --task srm    --out runs/small        --size small --objective none --synth data/synth --batch 48 --steps 50000 --lr 3e-4
run 1 --task drm    --out runs/small-drm    --size small --objective none --batch 48 --steps 30000 --lr 2e-4 --init runs/small/ema.pt
run 1 --task sparse --out runs/small-sparse --size small --objective none --batch 48 --steps 24000 --lr 2e-4 --init runs/small/ema.pt
```

For the one-million-parameter SRM controls, use the same static training command with the appropriate pair of options below. Give each run its own output directory. Use training seeds 42, 43 and 44, and keep the evaluation seed fixed at 42.

| Model | Size | Objective |
|---|---|---|
| Regression | mini | none |
| Single-network flow | mini-flow | flow-single |
| Residual diffusion | mini-diffusion | diffusion |

In the experimental SRM controls, one-step validation NMSE averaged over three training seeds was 0.0038850 for regression, 0.0039877 for flow and 0.0041989 for diffusion (one view each). Regression without synthetic layouts averaged 0.0041033. These validation runs used the experimental training implementation. The test table uses independent retraining with the repository code.

Remove `--synth data/synth` for the paired regression baseline. The teacher uses v2 SRM weights with the initial prediction clipped only after residual addition when making synthetic labels. The released v2 evaluator retains its original pre-denoising clipping.

Run `phyrmdm evaluate --checkpoint runs/small/ema.pt --data data/packed --split val --views 1 --out results/small-val-1` and repeat with 8 views in a separate directory. Each full validation run uses 8,000 fields. The short training checks use 800 by default. Report the mean of per-field NMSE separately from pooled NMSE. For sparse reconstruction, report errors on unobserved pixels alongside full-field metrics. The [paper, Section 4.1](https://arxiv.org/pdf/2501.19160) uses 500 training and 200 test maps. The 500/100/100 protocol here reserves a validation partition, so these results should not be ranked against the paper as a matched experiment.

## Citation

```bibtex
@inproceedings{jia2025physics,
  title     = {Physics-Informed Representation Alignment for Sparse Radio-Map Reconstruction},
  author    = {Jia, Haozhe and Chen, Wenshuo and Huang, Zhihui and Wang, Lei and Xiao, Hongru and Jia, Nanqian and Wu, Keming and Lai, Songning and Tian, Bowen and Yue, Yutao},
  booktitle = {Proceedings of the 33rd ACM International Conference on Multimedia},
  year      = {2025},
  doi       = {10.1145/3746027.3758161}
}
```

Released under the [Academic Free License 3.0](LICENSE).
