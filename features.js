// Static task, native orientation. Layout and channel order follow phyrmdm/features.py.
// Round each float32 operation, including the multiply-adds in CPU grid_sample.
function features(cells, tx, ty) {
  const N = 65536,
    f = Math.fround,
    planes = new Float32Array(30 * N)
  const occupancy = new Float32Array(258 * 258)
  for (let i = 0; i < N; i++) {
    const x = i % 256,
      y = i >> 8,
      l = i - (x > 0),
      d = y < 255 ? 256 : 0
    planes[i] = cells[l]
    planes[N + i] = cells[i]
    planes[2 * N + i] = cells[l + d]
    planes[3 * N + i] = cells[i + d]
    occupancy[(y + 1) * 258 + x + 1] =
      (cells[l] + cells[i] + cells[l + d] + cells[i + d]) * 0.25
  }
  planes[8 * N + ty * 256 + tx] = 1
  planes.fill(1, 22 * N, 23 * N)
  const scale = f(2 / 255),
    norm = f(Math.log1p(Math.hypot(256, 256)))
  // Precompute the sample coordinates once per row and column.
  function axis(t) {
    const coord = new Float32Array(256 * 64),
      start = f(f(t * scale) - 1)
    for (let i = 0; i < 256; i++)
      for (let k = 0; k < 64; k++) {
        const delta = f((i - t) * scale),
          offset = f(delta * f((k + 1) / 65))
        coord[i * 64 + k] = f(f(f(start + offset) + 1) * 127.5)
      }
    return coord
  }
  const xs = axis(tx),
    ys = axis(ty)
  for (let i = 0; i < N; i++) {
    const x = i % 256,
      y = i >> 8,
      dx = x - tx,
      dy = y - ty,
      r = f(Math.sqrt(dx * dx + dy * dy))
    planes[11 * N + i] = f(Math.log1p(r)) / norm
    planes[12 * N + i] = dx / f(r + 1)
    planes[13 * N + i] = dy / f(r + 1)
    let sum = 0,
      max = 0,
      first = 0,
      last = 0
    for (let k = 0; k < 64; k++) {
      const u = xs[x * 64 + k],
        v = ys[y * 64 + k],
        a = Math.floor(u),
        b = Math.floor(v)
      const s = (b + 1) * 258 + a + 1,
        w = f(a + 1 - u),
        e = f(u - a),
        n = f(b + 1 - v),
        d = f(v - b)
      let z = f(occupancy[s] * f(w * n))
      z = f(z + occupancy[s + 1] * f(e * n))
      z = f(z + occupancy[s + 258] * f(w * d))
      z = f(z + occupancy[s + 259] * f(e * d))
      sum += z
      max = Math.max(max, z)
      if (z > 0.5) {
        if (!first) first = 1 - f((k + 1) / 65)
        last = f((k + 1) / 65)
      }
    }
    planes[14 * N + i] = sum / 64
    planes[15 * N + i] = max
    planes[16 * N + i] = first
    planes[17 * N + i] = last
  }
  return planes
}
if (typeof module !== 'undefined') module.exports = features
