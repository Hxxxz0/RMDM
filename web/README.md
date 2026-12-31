# Radio map studio

[Open the demo](https://hxxxz0.github.io/RMDM/) or [download the standalone CPU model](https://hxxxz0.github.io/RMDM/mini.onnx?v=5253ef6).

The demo and CPU download use the same mini SRM regression weights trained at [5253ef6](https://github.com/Hxxxz0/RMDM/tree/5253ef621eedee63bfcffcbc49808d551f6746a3) (1,022,801 parameters, seed 42, final EMA). The browser runs one view locally. The test table in the repository uses eight views. The editor sends no maps to a server.

## CPU inference

Use ONNX Runtime with two float32 arrays of shape (1, 1, 256, 256). The first is binary building occupancy, the second has one transmitter pixel. Use row y, column x, origin at top left. No reflection, transposition, normalization or dilation of these inputs is required. The output is normalized gain of the same shape. It is not calibrated in dBm.

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("mini.onnx", providers=["CPUExecutionProvider"])
buildings = np.zeros((1, 1, 256, 256), np.float32)
buildings[0, 0, 40:80, 60:100] = 1
tx = np.zeros_like(buildings)
tx[0, 0, 127, 92] = 1
(gain,) = session.run(["gain"], {"buildings": buildings, "tx": tx})
```

## Export and benchmark

From the repository root with the training environment installed, use a static regression EMA checkpoint. Export checks four asymmetric and boundary cases against single-view PyTorch with an absolute tolerance of 0.0001. The complete CPU model emulates fused accumulation for bilinear sampling near the 0.5 obstruction threshold.

```sh
uv run --with onnx==1.17.0 --with onnxruntime==1.21.1 phyrmdm export --checkpoint mini.pt --out mini.onnx
uv run --with onnx==1.17.0 --with onnxruntime==1.21.1 phyrmdm export --checkpoint mini.pt --network-only --out network.onnx
uv run --with onnxruntime==1.21.1 phyrmdm benchmark --backend onnx --checkpoint mini.onnx --threads 2
uv run phyrmdm benchmark --backend graph --checkpoint mini.pt
```

The benchmark reports the median and 95th percentile of 100 synchronized batch-one predictions after 10 warmups. It includes feature construction, excludes disk I/O and rendering, and uses fixed device-resident input buffers for CUDA graphs. Use an idle device for performance comparisons. The browser reports elapsed feature and model time after session creation.

## Browser build

To serve the exact deployed bundle locally, check out the gh-pages branch in a separate directory and run `python -m http.server 8080` there. For a custom build, copy the files in this directory into a new folder together with both exports. From onnxruntime-web 1.22.0 copy the files below from dist/ plus the runtime license and third-party notices. Serve via HTTP or HTTPS.

- ort.wasm.min.js
- ort-wasm-simd-threaded.mjs
- ort-wasm-simd-threaded.wasm

The worker uses single-threaded WebAssembly. It builds the 30 SRM planes locally to avoid large ray tensors on phones. The smaller network.onnx accepts one (1, 30, 256, 256) float32 input named planes. It cannot be substituted for mini.onnx in the CPU example. The heatmap uses a fixed scale. PNG export saves an illustration with overlays. Use the CPU output for numerical work.

## Verification

Single-view PyTorch mean NMSE was 0.00388110 across 8,000 validation fields. We compared CPU ONNX and PyTorch on one transmitter per validation map (index `37*i % 80` for zero-based map position i). The maximum absolute difference in normalized gain was 0.00003328. The browser feature implementation matched the reference within 0.00000012 on these cases. For the default scene, Chromium and WebKitGTK at desktop and mobile viewport sizes agreed with PyTorch within 0.00002364. These checks used desktop hardware.

| File | SHA-256 |
|---|---|
| Training EMA | `80513ba1978488f8b5317f2a142350a6e02c39b36f52e368cf71992375249482` |
| mini.onnx | `634516d30f3737b53895b4f64f4e860cff36b6a14977d725c8a949a0148d3aa2` |
| network.onnx | `5694e0d58f9767bcd81b5a4b83a9a336046ad3b7550192f7ffd9ca62064423cd` |
