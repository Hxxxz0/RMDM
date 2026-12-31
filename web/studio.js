'use strict'
const $ = (id) => document.getElementById(id)
const text = {
  en: {
    lab: 'Radio map studio',
    title: 'Explore radio propagation',
    lead: 'Move the transmitter or draw buildings to see how the signal changes.',
    cpu: 'Runs locally on your CPU',
    scene: 'Scene',
    edit: 'Map tools',
    empty: 'Blank map',
    tx: 'Transmitter (x, y)',
    probe: 'Probe gain',
    reading: 'Live readout',
    gain: 'Normalized gain',
    undo: 'Undo',
    reset: 'Reset',
    layer: 'Heatmap',
    move: 'Move TX',
    draw: 'Build',
    erase: 'Erase',
    sample: 'Probe',
    city: 'Downtown',
    campus: 'Campus',
    old: 'Courtyard',
    retry: 'Reload',
    ready: 'Prediction',
    busy: 'Computing…',
    start: 'Loading model…',
    failed: 'Model unavailable',
    blocked: 'Choose an open pixel',
    about: 'How it works',
    note: 'Single-view static prediction from a 256 × 256 building mask and one transmitter. Colors show normalized gain from 0 to 1, not dBm. The layouts are synthetic. This is a model demonstration, not a measured coverage map. Inference runs locally via WebAssembly. PNG saves the current visualization.',
    moveTip:
      'Tap open space or drag the transmitter. Arrow keys move it one pixel.',
    drawTip: 'Drag a rectangle to add a building. Tap to place a small block.',
    eraseTip:
      'Drag across buildings to clear a rectangle. Tap to erase a small area.',
    sampleTip: 'Tap the map to inspect predicted gain at a single pixel.',
  },
  zh: {
    lab: '无线电地图实验室',
    title: '探索无线信号传播',
    lead: '移动发射机或绘制建筑，观察信号如何随环境变化。',
    cpu: '本机 CPU 推理',
    scene: '场景',
    edit: '编辑地图',
    empty: '空白地图',
    tx: '发射机 (x, y)',
    probe: '探针增益',
    reading: '实时读数',
    gain: '归一化增益',
    undo: '撤销',
    reset: '重置',
    layer: '热力图',
    move: '发射机',
    draw: '绘制建筑',
    erase: '擦除',
    sample: '探针',
    city: '城市街区',
    campus: '开放园区',
    old: '庭院',
    retry: '重新加载',
    ready: '预测完成',
    busy: '正在计算…',
    start: '加载模型中…',
    failed: '无法加载模型',
    blocked: '请选择空地',
    about: '关于这张地图',
    note: '模型根据 256 × 256 建筑栅格和一个发射机位置，单次预测静态无线电地图。颜色表示 0 到 1 的归一化增益，单位不是 dBm。场景为人工构建，预测仅供演示，不能当作实测覆盖。浏览器通过 WebAssembly 在本地推理。PNG 保存当前可视化。',
    moveTip: '轻点空地放置发射机，也可以拖动。方向键可逐像素移动。',
    drawTip: '拖出矩形添加建筑，也可以轻点放置小方块。',
    eraseTip: '拖出矩形清除建筑，也可以轻点擦除小区域。',
    sampleTip: '轻点地图，查看该像素的预测增益。',
  },
}
let lang =
  localStorage.getItem('rmdm-lang') ||
  (navigator.language.startsWith('zh') ? 'zh' : 'en')
const tr = (k) => text[lang][k]
const paths = {
  move: 'M12 12v9m-4 0h8M8 7a5 5 0 0 0 0 8m8-8a5 5 0 0 1 0 8M5 4a10 10 0 0 0 0 14M19 4a10 10 0 0 1 0 14M11 11h2v1h-2z',
  draw: 'M3 21h18M5 21V4h9v17M14 10h5v11M8 8h2m-2 4h2m-2 4h2',
  erase: 'M9 20l-6-6L14 3l7 7-10 10H9zm-2-10 7 7m-3 3h10',
  sample:
    'M12 2v5m0 10v5M2 12h5m10 0h5M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0M11 12h2',
  undo: 'M9 5l-6 6 6 6M3 11h12q6 0 6 7',
  reset: 'M4 9V3m0 6h6M4 9a8.5 8.5 0 1 1 0 7',
  eye: 'M2 12Q12 -3 22 12Q12 27 2 12ZM15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  save: 'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  external: 'M6 18 18 6M7 6h11v11',
  empty: 'M3 3h18v18H3zM8 12h8m-4-4v8',
  cpu: 'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3m-6 14v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
}
const tools = ['move', 'draw', 'erase', 'sample'],
  names = ['city', 'campus', 'old']
$('tools').innerHTML = tools
  .map(
    (k) =>
      '<button id="' +
      k +
      '"><span data-i="' +
      k +
      '"></span><span data-t="' +
      k +
      '"></span></button>',
  )
  .join('')
$('presets').innerHTML = names
  .map(
    (k) =>
      '<button id="' +
      k +
      '"><canvas width="220" height="130"></canvas><span data-t="' +
      k +
      '"></span></button>',
  )
  .join('')
document
  .querySelectorAll('[data-i]')
  .forEach(
    (el) =>
      (el.innerHTML =
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="' +
        paths[el.dataset.i] +
        '"/></svg>'),
  )
const map = $('map'),
  ctx = map.getContext('2d'),
  raster = document.createElement('canvas')
raster.width = raster.height = 256
const rc = raster.getContext('2d'),
  image = rc.createImageData(256, 256)
const palette = [
  '121935',
  '273d9a',
  '1e9ab1',
  '73deaa',
  'f4e469',
  'ff853b',
  'fa4348',
].map((h) => [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)))
const lut = Array.from({ length: 1025 }, (_, i) => {
  const t = (i * 6) / 1024,
    j = Math.min(5, Math.floor(t))
  return palette[j].map((v, c) => v + (palette[j + 1][c] - v) * (t - j))
})
const N = 65536,
  clamp = (n) => Math.max(0, Math.min(255, n))
function rect(c, x, y, w, h, v = 1) {
  for (let j = Math.max(y, 0); j < Math.min(y + h, 256); j++)
    c.fill(v, j * 256 + Math.max(0, x), j * 256 + Math.min(256, x + w))
}
function scene(name) {
  const c = new Uint8Array(N)
  let tx = 128,
    ty = 127
  if (name === 'city') {
    const blocks = [
      [3, 33],
      [47, 32],
      [95, 27],
      [139, 39],
      [192, 24],
      [229, 27],
    ]
    let seed = 8
    const rand = (n) => {
      seed = (seed * 16807) % 2147483647
      return seed % n
    }
    for (const [x, w] of blocks) {
      for (const [y, h] of [
        [-2, 32],
        [43, 27],
        [83, 33],
        [140, 28],
        [181, 37],
        [231, 28],
      ]) {
        const cut = rand(4),
          b = x + rand(4),
          d = y + rand(4)
        if (cut === 0) {
          rect(c, b, d, w - 4, 10)
          rect(c, b, d + 9, 10, h - 13)
        } else if (cut === 1) {
          rect(c, b, d, 10, h - 3)
          rect(c, b + 16, d, w - 19, h - 8)
        } else if (cut === 2) {
          rect(c, b, d, w - 4, 10)
          rect(c, b, d + 16, w - 6, h - 19)
        } else {
          rect(c, b, d, w - 5, h - 6)
          rect(c, b + 9, d + 8, 9, 7, 0)
        }
      }
    }
    tx = 104
    ty = 128
  } else if (name === 'campus') {
    for (let k = 0; k < 3; k++) {
      rect(c, 18, 18 + k * 32, 58, 14)
      rect(c, 180, 161 + k * 31, 59, 13)
    }
    for (const box of [
      [120, 12, 19, 61],
      [162, 30, 58, 12],
      [203, 42, 17, 42],
      [96, 109, 67, 16],
      [96, 125, 17, 23],
      [94, 200, 39, 27],
      [27, 165, 18, 64],
      [45, 205, 21, 24],
      [170, 107, 39, 22],
    ])
      rect(c, ...box)
    tx = 78
    ty = 151
  } else if (name === 'old') {
    for (const [x, y] of [
      [12, 11],
      [145, 11],
      [12, 145],
      [145, 145],
    ]) {
      rect(c, x, y, 97, 98)
      rect(c, x + 14, y + 15, 69, 69, 0)
      rect(c, x + 38, y < 100 ? y + 77 : y, 20, 24, 0)
    }
    tx = 64
    ty = 81
  }
  return { c, tx, ty, name }
}
let state,
  tool = 'move',
  layer = true,
  gain = null,
  probe = null,
  history = [],
  drag = null,
  status = 'start',
  id = 0,
  pending = false,
  busy = false,
  failed = false
function preview(name) {
  const { c, tx, ty } = scene(name),
    p = $(name).querySelector('canvas').getContext('2d')
  p.fillStyle = '#0e141e'
  p.fillRect(0, 0, 220, 130)
  p.scale(0.86, 0.86)
  p.translate(0, -53)
  p.fillStyle = '#66778c'
  for (let i = 0; i < N; i++) if (c[i]) p.fillRect(i % 256, i >> 8, 1.5, 1.5)
  p.beginPath()
  p.arc(tx, ty, 7, 0, 7)
  p.fillStyle = '#bdfa81'
  p.fill()
}
function update() {
  $('coords').value = state.tx + ', ' + state.ty
  $('value').value =
    probe && gain ? gain[probe.y * 256 + probe.x].toFixed(4) : '—'
  $('undo').disabled = !history.length
  $('layer').setAttribute('aria-pressed', layer)
  $('download').disabled = !gain || !!drag
  $('status').className = failed ? 'error' : gain ? '' : 'busy'
  $('status').textContent = tr(status)
  $('hint').textContent = tr(tool + 'Tip')
  tools.forEach((k) => $(k).setAttribute('aria-pressed', k === tool))
  names.forEach((k) => $(k).setAttribute('aria-pressed', k === state.name))
}
function repaint() {
  const { c, tx, ty } = state
  for (let i = 0; i < N; i++) {
    let v = layer && gain ? lut[Math.round(gain[i] * 1024)] : [22, 31, 49]
    if (c[i]) {
      const top = i < 256 || !c[i - 256] || i % 256 === 0 || !c[i - 1]
      const bottom = i >= 65280 || !c[i + 256] || i % 256 === 255 || !c[i + 1]
      v = top ? [150, 164, 179] : bottom ? [31, 39, 58] : [62, 72, 91]
    }
    const j = i * 4
    image.data[j] = v[0]
    image.data[j + 1] = v[1]
    image.data[j + 2] = v[2]
    image.data[j + 3] = 255
  }
  rc.putImageData(image, 0, 0)
  ctx.imageSmoothingEnabled = false
  ctx.drawImage(raster, 0, 0, 768, 768)
  if (drag && ['draw', 'erase'].includes(tool)) {
    const [x, y, w, h] = bounds(drag.a, drag.b)
    ctx.fillStyle = tool === 'draw' ? '#bdfa8177' : '#ff996677'
    ctx.fillRect(x * 3, y * 3, w * 3, h * 3)
    ctx.strokeStyle = '#fff'
    ctx.lineWidth = 2
    ctx.strokeRect(x * 3, y * 3, w * 3, h * 3)
  }
  const pos = { x: tx, y: ty }
  if (drag && tool === 'move') {
    const px = 3 * drag.b.x + 1.5,
      py = 3 * drag.b.y + 1.5
    ctx.beginPath()
    ctx.moveTo(tx * 3 + 1.5, ty * 3 + 1.5)
    ctx.lineTo(px, py)
    ctx.strokeStyle = '#fff9'
    ctx.lineWidth = 2
    ctx.stroke()
    dot(px, py, 15, c[drag.b.y * 256 + drag.b.x] ? '#ff7373' : '#bdfa81', true)
  }
  const x = pos.x * 3 + 1.5,
    y = pos.y * 3 + 1.5
  function dot(x, y, r, color, fill = false) {
    ctx.beginPath()
    ctx.arc(x, y, r, 0, Math.PI * 2)
    ctx.lineWidth = 2.5
    ctx.fillStyle = ctx.strokeStyle = color
    fill ? ctx.fill() : ctx.stroke()
  }
  dot(x, y, 24, '#fff9')
  dot(x, y, 15, '#0c1016', true)
  dot(x, y, 15, 'white')
  dot(x, y, 6, '#bdfa81', true)
  if (probe) {
    const x = probe.x * 3 + 1.5,
      y = probe.y * 3 + 1.5
    dot(x, y, 9, '#101720', true)
    dot(x, y, 9, 'white')
    dot(x, y, 3, 'white', true)
    if (gain) {
      const bx = Math.min(666, Math.max(4, x - 49)),
        by = y > 94 ? y - 55 : y + 18
      ctx.fillStyle = '#101720'
      ctx.fillRect(bx, by, 98, 35)
      ctx.fillStyle = '#fff'
      ctx.font = '21px monospace'
      ctx.fillText(gain[probe.y * 256 + probe.x].toFixed(4), bx + 10, by + 25)
    }
  }
  update()
}
const worker = new Worker('worker.js?v=5253ef6')
function dispatch() {
  if (busy || failed || !pending) return
  busy = true
  pending = false
  worker.postMessage({ id, cells: state.c, tx: state.tx, ty: state.ty })
}
function predict() {
  id++
  pending = true
  gain = null
  status = failed ? 'failed' : id === 1 ? 'start' : 'busy'
  $('speed').textContent = '— ms'
  repaint()
  dispatch()
}
function fail(e) {
  console.error(e)
  failed = true
  status = 'failed'
  $('retry').hidden = false
  update()
}
worker.onerror = fail
worker.onmessage = ({ data }) => {
  busy = false
  if (data.error) return fail(data.error)
  if (data.id === id) {
    gain = data.gain
    status = 'ready'
    $('speed').textContent = Math.round(data.ms) + ' ms'
    repaint()
  }
  dispatch()
}
function save() {
  history.push({ ...state, c: state.c.slice() })
  if (history.length > 35) history.shift()
}
function load(name) {
  if (state) save()
  state = scene(name)
  probe = null
  drag = null
  layer = true
  tool = 'move'
  predict()
}
function bounds(a, b) {
  if (Math.abs(a.x - b.x) < 3 && Math.abs(a.y - b.y) < 3)
    return [a.x - 5, a.y - 5, 11, 11]
  return [
    Math.min(a.x, b.x),
    Math.min(a.y, b.y),
    Math.abs(a.x - b.x) + 1,
    Math.abs(a.y - b.y) + 1,
  ]
}
function commit(a, b) {
  const { c, tx, ty } = state
  if (tool === 'sample') {
    probe = b
    repaint()
    return
  }
  const box = bounds(a, b),
    [x, y, w, h] = box
  if (
    (tool === 'move' && c[b.y * 256 + b.x]) ||
    (tool === 'draw' && tx >= x && tx < x + w && ty >= y && ty < y + h)
  ) {
    repaint()
    $('status').textContent = tr('blocked')
    return
  }
  save()
  if (tool === 'move') {
    state.tx = b.x
    state.ty = b.y
  } else rect(c, ...box, tool === 'draw' ? 1 : 0)
  predict()
}
function point(e) {
  const r = map.getBoundingClientRect()
  return {
    x: clamp(Math.floor((256 * (e.clientX - r.left)) / r.width)),
    y: clamp(Math.floor((256 * (e.clientY - r.top)) / r.height)),
  }
}
map.onpointerdown = (e) => {
  if (!e.isPrimary || e.button !== 0 || drag) return
  map.setPointerCapture(e.pointerId)
  drag = { a: point(e), b: point(e), id: e.pointerId }
  repaint()
}
map.onpointermove = (e) => {
  if (!drag || drag.id !== e.pointerId) return
  drag.b = point(e)
  if (tool === 'sample') probe = drag.b
  repaint()
}
map.onpointerup = (e) => {
  if (!drag || drag.id !== e.pointerId) return
  const a = drag.a
  drag = null
  commit(a, point(e))
}
map.onpointercancel = () => {
  drag = null
  repaint()
}
map.onkeydown = (e) => {
  const d = {
    ArrowUp: [0, -1],
    ArrowDown: [0, 1],
    ArrowRight: [1, 0],
    ArrowLeft: [-1, 0],
  }[e.key]
  if (!d || drag) return
  e.preventDefault()
  tool = 'move'
  const b = { x: clamp(state.tx + d[0]), y: clamp(state.ty + d[1]) }
  commit(b, b)
}
names.forEach((k) => {
  preview(k)
  $(k).onclick = () => load(k)
})
tools.forEach(
  (k) =>
    ($(k).onclick = () => {
      tool = k
      drag = null
      repaint()
    }),
)
$('undo').onclick = () => {
  if (history.length) {
    state = history.pop()
    drag = null
    predict()
  }
}
$('clear').onclick = () => load('blank')
$('reset').onclick = () => load(state.name)
$('layer').onclick = () => {
  layer = !layer
  repaint()
}
$('retry').onclick = () => location.reload()
$('download').onclick = () => {
  const a = document.createElement('a')
  a.href = map.toDataURL()
  a.download = 'RMDM-' + state.name + '.png'
  a.click()
}
function translate() {
  document.documentElement.lang = lang
  document
    .querySelectorAll('[data-t]')
    .forEach((el) => (el.textContent = tr(el.dataset.t)))
  $('language').textContent = lang === 'zh' ? 'EN' : '中文'
  map.setAttribute('aria-label', tr('title'))
  if (state) update()
}
$('language').onclick = () => {
  lang = lang === 'zh' ? 'en' : 'zh'
  localStorage.setItem('rmdm-lang', lang)
  translate()
}
translate()
load('city')
