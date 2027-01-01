<a href="https://hxxxz0.github.io/RMDM/">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/images/studio-mobile.png">
    <img src="docs/images/studio.png" width="100%" alt="Open the RMDM v2 online demo. Predict a radio map locally on your CPU.">
  </picture>
</a>

<p align="center">
  <strong><a href="https://hxxxz0.github.io/RMDM/">Open online demo ↗</a></strong> &nbsp; · &nbsp;
  <a href="https://hxxxz0.github.io/RMDM/mini.onnx?v=5253ef6">Download CPU model</a> &nbsp; · &nbsp;
  <a href="#results">Results</a> &nbsp; · &nbsp;
  <a href="https://arxiv.org/abs/2501.19160">Paper</a>
</p>

# RMDM v2 · Radio map reconstruction

**Try it on your phone or computer.** The [online demo](https://hxxxz0.github.io/RMDM/) runs entirely on your **CPU** in the browser. No GPU or installation required. Your map stays on your device.

Drag the transmitter to a street corner. Use **Build** to add a building, then **Probe** the signal behind it. Save the heatmap as a PNG.

The demo uses synthetic layouts. Colors show predicted gain on a **0–1** scale, without dBm calibration.

<details>
<summary><strong>Run the same model in Python on CPU</strong> · 6.8 MiB ONNX</summary>

Download the standalone model and install the two Python dependencies. You can skip the training environment and dataset.

```bash
curl -fL 'https://hxxxz0.github.io/RMDM/mini.onnx?v=5253ef6' -o mini.onnx
python -m pip install numpy onnxruntime
```

Use two binary float32 arrays in row, column order. Set exactly one transmitter pixel.

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("mini.onnx", providers=["CPUExecutionProvider"])
buildings = np.zeros((1, 1, 256, 256), dtype=np.float32)
buildings[0, 0, 40:80, 60:100] = 1
tx = np.zeros_like(buildings)
tx[0, 0, 127, 92] = 1  # y = 127, x = 92
(gain,) = session.run(["gain"], {"buildings": buildings, "tx": tx})
print(gain.shape, gain.min(), gain.max())
```

The standalone file includes feature extraction. The browser computes the same features in JavaScript and runs the network with ONNX Runtime Web on a single WebAssembly thread.

[Export instructions, benchmarks and checksums](web/README.md)

</details>

## Results

RMDM v2 builds on [Physics-Informed Representation Alignment for Sparse Radio-Map Reconstruction](https://arxiv.org/abs/2501.19160) (ACM MM 2025). The following results use [RadioMapSeer](https://radiomapseer.github.io/).

**The demo runs mini SRM with one view** (1.02M parameters, 256 × 256 pixels). Both test tables average predictions over eight rotations and reflections.

### Full models

| Task | NMSE | RMSE | SSIM | v2 checkpoint |
|---|---:|---:|---:|---|
| Static maps (SRM) | 0.00214 | 0.0085 | 0.9766 | [srm.pt](https://github.com/Hxxxz0/RMDM/releases/download/v2.0/srm.pt) |
| With cars (DRM) | 0.00266 | 0.0095 | 0.9692 | [drm.pt](https://github.com/Hxxxz0/RMDM/releases/download/v2.0/drm.pt) |
| Sparse, 1–10% measured | 0.00073 | 0.0053 | 0.9945 | [sparse.pt](https://github.com/Hxxxz0/RMDM/releases/download/v2.0/sparse.pt) |

### Small models

The six regression models were trained at [5253ef6](https://github.com/Hxxxz0/RMDM/tree/5253ef621eedee63bfcffcbc49808d551f6746a3) with seed 42. We froze the final EMA checkpoints before testing on the same 8,000 fields as v2.

| Model | Task | NMSE | RMSE | SSIM | Unobserved NMSE |
|---|---|---:|---:|---:|---:|
| mini | SRM | 0.0038139 | 0.0116720 | 0.96159 | — |
| mini | DRM | 0.0048166 | 0.0131430 | 0.94919 | — |
| mini | Sparse | 0.0015997 | 0.0078736 | 0.98787 | 0.0016926 |
| small | SRM | 0.0025520 | 0.0093935 | 0.97214 | — |
| small | DRM | 0.0032625 | 0.0106359 | 0.96271 | — |
| small | Sparse | 0.0009445 | 0.0060091 | 0.99230 | 0.0009994 |

<details>
<summary><strong>Evaluation protocol</strong> · splits, normalization and sparse sampling</summary>

We shuffled the maps with seed 42 and assigned 500 to training, 100 to validation and 100 to testing. Each map has 80 transmitter positions. Gain is `max(0, png / 255 - 0.2) / 0.8` and metrics are averaged per field. For the sparse task, each block of a 4×4 grid is sampled at its own random rate between 1% and 10%. Sparse measurements cover 5.505% of pixels on average.

The [paper, Section 4.1](https://arxiv.org/pdf/2501.19160) uses 500 training and 200 test maps. The 500/100/100 protocol here reserves a validation partition, so these results should not be ranked against the paper as a matched experiment.

</details>

<a name="usage"></a>

## Training and evaluation

For training, use Linux, Python 3.10–3.12, [uv](https://docs.astral.sh/uv/) and a CUDA GPU. For browser or standalone CPU inference, use the [demo and ONNX guide](web/README.md).

```bash
uv sync --locked --python 3.11 --group compile
source .venv/bin/activate
phyrmdm prepare --download data/raw --out data/packed   # about 25 GB
```

```bash
# Download srm.pt from the full models table above.
# Predict one map from 256×256 PNGs (add --cars, or --samples and --sample-mask)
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

### Train mini and small

`mini` (1.0M parameters) and `small` (7.9M) predict a map with one forward pass of a single network. They are trained on the training maps plus extra layouts labelled by the released SRM model (distillation). `phyrmdm synth` builds the layouts from quadrants of training maps only.

```bash
phyrmdm synth --data data/packed --teacher srm.pt --out data/synth --first 0 --count 1000
phyrmdm synth --data data/packed --teacher srm.pt --out data/synth --first 1000 --count 1000

# Use the run function above. For mini, change --size and use separate output and init paths.
run 1 --task srm    --out runs/small        --size small --objective none --synth data/synth --batch 48 --steps 50000 --lr 3e-4
run 1 --task drm    --out runs/small-drm    --size small --objective none --batch 48 --steps 30000 --lr 2e-4 --init runs/small/ema.pt
run 1 --task sparse --out runs/small-sparse --size small --objective none --batch 48 --steps 24000 --lr 2e-4 --init runs/small/ema.pt
```

### Regression, flow and diffusion

For the one-million-parameter SRM controls, use the same static training command with the appropriate pair of options below. Give each run its own output directory. Use training seeds 42, 43 and 44, and keep the evaluation seed fixed at 42.

| Model | `--size` | `--objective` | Validation NMSE ↓ |
|---|---|---|---:|
| Regression | `mini` | `none` | **0.0038850** |
| Single-network flow | `mini-flow` | `flow-single` | 0.0039877 |
| Residual diffusion | `mini-diffusion` | `diffusion` | 0.0041989 |

The table reports mean SRM validation NMSE over the three training seeds with one view and one inference step. Regression without synthetic layouts averaged 0.0041033. These validation runs used the experimental training implementation. The test table uses independent retraining with the repository code.

Remove `--synth data/synth` for the paired regression baseline. The teacher uses v2 SRM weights with the initial prediction clipped only after residual addition when making synthetic labels. The released v2 evaluator retains its original pre-denoising clipping.

Run `phyrmdm evaluate --checkpoint runs/small/ema.pt --data data/packed --split val --views 1 --out results/small-val-1` and repeat with 8 views in a separate directory. Each full validation run uses 8,000 fields. The short training checks use 800 by default. Report the mean of per-field NMSE separately from pooled NMSE. For sparse reconstruction, report errors on unobserved pixels alongside full-field metrics.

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

Released under the [Academic Free License 3.0](LICENSE). Support for v1 has ended.
