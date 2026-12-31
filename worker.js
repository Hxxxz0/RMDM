importScripts('ort.wasm.min.js', 'features.js')
ort.env.wasm.numThreads = 1
ort.env.wasm.wasmPaths = new URL('.', self.location.href).href
const session = ort.InferenceSession.create('network.onnx?v=5253ef6', {
  executionProviders: ['wasm'],
})
session.catch((error) => postMessage({ error: String(error) }))
onmessage = async ({ data: { id, cells, tx, ty } }) => {
  try {
    const model = await session
    const start = performance.now()
    const input = new ort.Tensor(
      'float32',
      features(cells, tx, ty),
      [1, 30, 256, 256],
    )
    const result = await model.run({ planes: input })
    const gain = result.gain.data.slice()
    if (
      gain.length !== 65536 ||
      gain.some((v) => !Number.isFinite(v) || v < 0 || v > 1)
    )
      throw Error('Invalid gain')
    postMessage({ id, gain, ms: performance.now() - start }, [gain.buffer])
    input.dispose()
    result.gain.dispose()
  } catch (error) {
    postMessage({ error: String(error) })
  }
}
