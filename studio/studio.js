'use strict'
const $ = (id) => document.getElementById(id)
const icons = {
  privacy: 'M12 2L21 6V11Q21 18 12 22Q3 18 3 11V6ZM8 12L11 15L16 9',
  spark: 'M10 2Q10 11 2 12Q10 12 10 22Q11 12 19 12Q11 11 10 2ZM19 2V8M16 5H22',
  grid: 'M3 3H10V10H3ZM14 3H21V10H14ZM3 14H10V21H3ZM14 14H21V21H14Z',
  chip: 'M5 5H19V19H5ZM9 9H15V15H9ZM9 2V5M15 2V5M9 19V22M15 19V22M2 9H5M2 15H5M19 9H22M19 15H22',
  sun: 'M17 12A5 5 0 1 1 7 12A5 5 0 1 1 17 12M12 2V4M12 20V22M2 12H4M20 12H22M5 5L6 6M18 18L19 19M5 19L6 18M18 6L19 5',
  reset: 'M3 5V11H9M3 11A9 9 0 1 1 5 18',
  sliders: 'M3 7H7M11 7H21M3 17H13M17 17H21M7 5H11V9H7ZM13 15H17V19H13Z',
  swap: 'M3 8H21L16 3M21 16H3L8 21',
  panel: 'M3 4H21V20H3ZM9 4V20',
  heart: 'M12 21L3 12C-2 4 8 0 12 7C16 0 26 4 21 12Z',
  zoom: 'M3 9V3H9M15 3H21V9M3 15V21H9M15 21H21V15',
  save: 'M12 3V16M6 10L12 16L18 10M4 16V21H20V16',
}
for (const el of document.querySelectorAll('[data-icon]')) {
  el.insertAdjacentHTML(
    'afterbegin',
    '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="' +
      icons[el.dataset.icon] +
      '"/></svg>',
  )
}
for (let i = 0; i < 6; i++)
  $('iris').innerHTML +=
    '<path transform="rotate(' +
    i * 60 +
    ' 18 18)" d="M4 10Q10 0 23 2L16 12Z"/>'
const presets = {
  None: '',
  Photography: 'editorial photograph, 35mm film, natural light',
  Cinematic: 'cinematic still, atmospheric lighting, anamorphic lens',
  Anime: 'anime illustration, expressive linework, cel shading',
  'Digital art': 'digital painting, rich colors, intricate brushwork',
  'Product photography':
    'commercial product photograph, seamless backdrop, studio softbox',
}
let privateMode = localStorage.privacy !== 'off'
let ownRender = false
let config,
  items = [],
  current = null,
  example = 0,
  recent = false,
  starting = '',
  busy = false,
  timer,
  seen = '',
  draftSteps = 2,
  normalSteps = 30
const art = studies.map((_, i) => landscape(i))
const src = (item) => '/image/' + encodeURIComponent(item.name)
const fields = [
  'model',
  'width',
  'height',
  'steps',
  'cfg',
  'negative',
  'seed',
  'strength',
  'variations',
  'style',
  'quality',
  'lighting',
  'camera',
  'detail',
  'preset',
  'idea',
  'low',
]
function notify(message) {
  clearTimeout(timer)
  $('toast').textContent = message
  $('toast').hidden = false
  timer = setTimeout(() => ($('toast').hidden = true), 6000)
}
async function api(path, data) {
  const response = await fetch(
    '/' + path,
    data === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(data),
        },
  )
  const json = await response.json()
  if (!response.ok) throw Error(json.error)
  return json
}
window.onunhandledrejection = (e) => notify(e.reason.message)
function options(id, values) {
  $(id).replaceChildren(...values.map((v) => new Option(v, v)))
}
function settings() {
  const d = {}
  for (const key of fields) {
    const el = $(key)
    d[key] = el.type === 'checkbox' ? el.checked : el.value
  }
  return d
}
function data() {
  const d = settings()
  if (d.idea.trim() && presets[d.preset]) d.idea += ', ' + presets[d.preset]
  for (const key of [
    'width',
    'height',
    'steps',
    'cfg',
    'seed',
    'strength',
    'variations',
  ])
    d[key] = Number(d[key])
  if (!$('seed').value) d.seed = -1
  d.compare = $('compare').value
  if (d.model === 'SD-Turbo') d.width = d.height = 512
  return d
}
function restore(values) {
  for (const [key, v] of Object.entries(values)) {
    if (!fields.includes(key) || key === 'steps') continue
    const el = $(key)
    if (el.type === 'checkbox') el.checked = v
    else if (
      !el.options ||
      Array.from(el.options).some((o) => o.value === String(v))
    )
      el.value = v
  }
  if (values.steps || values.turbo_steps) {
    if ($('model').value === 'SD-Turbo')
      draftSteps = values.turbo_steps || values.steps
    else normalSteps = values.steps
  }
  refresh(true)
}
const bounds = ['Left', 'Top', 'Right', 'Bottom']
function refresh(reset = false) {
  const refine = $('mode').selectedIndex === 1
  const model = $('model')
  for (const o of model.options) o.disabled = refine && o.value === 'SD-Turbo'
  if (refine && model.value === 'SD-Turbo') model.value = config.models[0]
  const turbo = model.value === 'SD-Turbo'
  const steps = $('steps')
  if (reset || turbo !== (steps.max === '4')) {
    steps.min = turbo ? 1 : 20
    steps.max = turbo ? 4 : 100
    steps.value = turbo ? draftSteps : normalSteps
  }
  if (turbo) draftSteps = steps.value
  else normalSteps = steps.value
  for (const id of ['neg', 'standard', 'guidance', 'comparison'])
    $(id).hidden = turbo
  $('refine').hidden = !refine
  const compare = $('compare')
  for (const opt of compare.options) {
    opt.disabled =
      opt.value !== '' &&
      (turbo || opt.value === model.value || (refine && opt.value !== 'steps'))
    if (opt.selected && opt.disabled) compare.value = ''
  }
  $('variations').disabled = Boolean(compare.value)
  $('steps').disabled = compare.value === 'steps'
  $('portrait').hidden =
    refine ||
    model.value !== 'epiCRealism' ||
    (compare.value !== '' && compare.value !== 'steps')
  const d = data()
  for (const id of ['width', 'height', 'swap']) $(id).disabled = !!d.compare
  const gcd = (a, b) => (b ? gcd(b, a % b) : a)
  const g = gcd(d.width, d.height)
  $('ratio').textContent = d.compare
    ? '512 × 512 comparison'
    : d.width / g + ' : ' + d.height / g
  for (const input of document.querySelectorAll('[type=range]'))
    input.previousElementSibling.value = input.value
  $('crop').hidden = !starting
  $('crop').style.aspectRatio = d.compare ? '1' : d.width + '/' + d.height
  $('bounds').hidden = $('rectangle').hidden = !$('region').checked
  const [l, t, r, b] = bounds.map((id) => +$(id).value)
  $('rectangle').style.inset =
    t + '% ' + (100 - r) + '% ' + (100 - b) + '% ' + l + '%'
  const saved = settings()
  if (privateMode) {
    delete saved.idea
    delete saved.negative
  }
  localStorage.darkroom = JSON.stringify(saved)
}
function animate(el) {
  el.classList.remove('appear')
  void el.offsetWidth
  el.classList.add('appear')
}
function page(gallery) {
  $('workspace').hidden = gallery
  $('gallery').hidden = !gallery
  $('library').classList.toggle('selected', gallery)
  $('create').classList.toggle('selected', !gallery)
  animate($(gallery ? 'gallery' : 'workspace'))
  if (gallery) reload()
  else if (privateMode) {
    $('cards').replaceChildren()
    $('search').value = ''
  }
}
function thumb(item) {
  const img = new Image()
  img.className = 'pending'
  img.onload = () => img.classList.remove('pending')
  img.loading = 'lazy'
  img.alt = item.prompt || item.name
  img.src = src(item)
  return img
}
function strip() {
  if (privateMode) recent = false
  $('switchStrip').hidden = privateMode
  $('stripTitle').textContent = recent ? 'Recent images' : 'Inspiration'
  $('switchStrip').textContent = recent ? 'Inspiration' : 'Recent images'
  $('strip').replaceChildren()
  const list = recent ? items.slice(0, 6) : art
  if (!list.length)
    $('strip').textContent = 'Your saved images will appear here.'
  list.forEach((entry, i) => {
    const btn = document.createElement('button')
    btn.title = recent ? entry.prompt || entry.name : studies[i][0]
    btn.classList.toggle(
      'selected',
      recent ? entry.name === current?.name : !current && example === i,
    )
    btn.append(recent ? thumb(entry) : entry)
    btn.onclick = () => show(recent ? entry : null, i)
    $('strip').append(btn)
  })
}
function show(item, i = 0) {
  current = item
  example = i
  const demo = !item
  $('result').hidden = demo
  $('art').hidden = $('example').hidden = !demo
  for (const id of ['star', 'save', 'actions']) $(id).hidden = demo
  $('reuse').hidden = !demo && !item.settings
  $('reuse').lastChild.textContent = demo ? 'Use prompt' : 'Reuse settings'
  if (demo) {
    $('art').getContext('2d').drawImage(art[i], 0, 0)
    $('name').textContent = studies[i][0]
    $('meta').textContent = studies[i][1]
  } else {
    $('result').classList.add('pending')
    $('result').onload = () => $('result').classList.remove('pending')
    $('result').onerror = () =>
      notify('This image could not be opened. Refresh Gallery.')
    $('result').src = $('save').href = src(item)
    $('save').download = item.name
    $('star').classList.toggle('selected', item.favorite)
    $('name').textContent = item.prompt || item.name
    const s = item.settings
    $('meta').textContent = [
      item.model,
      item.size.join(' × '),
      s && (s.steps || s.turbo_steps) + ' steps',
      s && 'Seed ' + s.seed,
      item.seconds && Number(item.seconds).toFixed(1) + ' s',
      item.peak_allocated_gib &&
        Number(item.peak_allocated_gib).toFixed(2) + ' GiB peak',
    ]
      .filter(Boolean)
      .join(' · ')
    $('polish').hidden = !item.size.every((n) => [256, 384, 512].includes(n))
    $('polish').textContent =
      'Polish at ' + item.size.map((n) => n * 1.5).join(' × ')
  }
  $('meta').title = $('meta').textContent
  $('name').title = $('name').textContent
  animate($(demo ? 'art' : 'result'))
  strip()
}
function cards() {
  const q = $('search').value.trim().toLowerCase()
  const matches = items.filter(
    (it) =>
      (it.favorite || !$('favorites').classList.contains('selected')) &&
      [it.name, it.prompt, it.model, it.seed]
        .join(' ')
        .toLowerCase()
        .includes(q),
  )
  $('cards').replaceChildren()
  if (!matches.length)
    $('cards').textContent = items.length
      ? 'No matches. Try a different search or filter.'
      : 'No saved PNGs yet. Generate an image to start your gallery.'
  for (const item of matches) {
    const btn = document.createElement('button')
    btn.className = 'card'
    const label = document.createElement('span')
    const prefix = item.favorite ? '♥  ' : ''
    if (privateMode) {
      btn.classList.add('covered')
      label.textContent = prefix + new Date(item.date * 1000).toLocaleString()
      btn.append(label)
    } else {
      label.textContent = prefix + (item.prompt || item.name)
      btn.append(thumb(item), label)
    }
    btn.onclick = () => {
      recent = true
      page(false)
      show(item)
      focusCanvas()
    }
    $('cards').append(btn)
  }
}
async function reload() {
  items = await api('gallery')
  if (!$('gallery').hidden) cards()
  strip()
}
function focusCanvas() {
  $('stage').scrollIntoView({ block: 'nearest' })
}
function focusPrompt() {
  $('workspace').classList.remove('closed')
  $('idea').focus()
}
$('reuse').onclick = () => {
  if (current) {
    $('compare').value = ''
    $('mode').selectedIndex = current.mode === 'refine' ? 1 : 0
    $('region').checked = false
    $('face').value = ''
    restore({ ...current.settings, preset: 'None' })
    if (current.mode === 'refine' || current.face_guidance)
      notify(
        'Settings restored. Supply the original reference and region again to repeat this edit.',
      )
  } else {
    $('idea').value = studies[example][1]
    refresh()
  }
  focusPrompt()
}
function start(polish) {
  $('mode').selectedIndex = 1
  $('compare').value = ''
  $('source').value = ''
  starting = current.name
  $('original').src = src(current)
  $('region').checked = false
  if ($('model').value === 'SD-Turbo') $('model').value = 'DreamShaper 8'
  if (polish) {
    $('width').value = current.size[0] * 1.5
    $('height').value = current.size[1] * 1.5
    $('strength').value = 0.3
    $('low').checked = true
  }
  if (
    current.model &&
    config.models.includes(current.model) &&
    current.model !== 'SD-Turbo'
  )
    $('model').value = current.model
  if (current.prompt)
    restore({
      idea: current.prompt,
      preset: 'None',
      style: 'As written',
      quality: 'None',
      lighting: 'None',
      camera: 'None',
      detail: 'Normal',
    })
  refresh()
  focusPrompt()
  $('controls').scrollTop = 0
}
$('start').onclick = () => start(false)
$('polish').onclick = () => start(true)
$('star').onclick = async () => {
  const item = current
  const enabled = !item.favorite
  await api('favorite', { name: item.name, enabled })
  item.favorite = enabled
  if (current === item) $('star').classList.toggle('selected', enabled)
  await reload()
}
$('switchStrip').onclick = () => {
  recent = !recent
  strip()
}
$('zoom').onclick = () => {
  const img = new Image()
  img.src = current ? src(current) : $('art').toDataURL()
  $('large').replaceChildren(img)
  $('full').showModal()
}
$('favorites').onclick = () => {
  $('favorites').classList.toggle('selected')
  cards()
}
$('search').oninput = cards
$('library').onclick = () => page(true)
$('create').onclick = () => page(false)
$('collapse').onclick = () => $('workspace').classList.toggle('closed')
$('theme').onclick = () =>
  (localStorage.theme = document.documentElement.classList.toggle('light')
    ? 'light'
    : 'dark')
document.documentElement.classList.toggle(
  'light',
  localStorage.theme === 'light',
)
for (const btn of document.querySelectorAll('[data-close]'))
  btn.onclick = () => btn.closest('dialog').close()
$('swap').onclick = () => {
  const w = $('width').value
  $('width').value = $('height').value
  $('height').value = w
  refresh()
}
async function compose() {
  refresh()
  $('composed').textContent = $('idea').value.trim()
    ? await api('compose', data())
    : 'Type a prompt in the studio first.'
}
$('builder').onclick = () => {
  $('studio').showModal()
  compose()
}
$('choices').onchange = compose
$('controls').oninput = () => refresh()
function read(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result)
    reader.onerror = () => reject(reader.error)
    reader.readAsDataURL(file)
  })
}
$('source').onchange = async () => {
  const file = $('source').files[0]
  starting = file ? await read(file) : ''
  if (starting) $('original').src = starting
  refresh()
}
async function monitor() {
  const gpu = await api('gpu')
  const label =
    gpu.length === 4
      ? gpu[1] +
        '% GPU · ' +
        (gpu[2] / 1024).toFixed(1) +
        ' / ' +
        (gpu[3] / 1024).toFixed(1) +
        ' GiB'
      : 'GPU unavailable'
  $('gpu').lastChild.textContent = label
  $('stats').textContent =
    (gpu[0] || 'No NVIDIA telemetry. Check nvidia-smi.') +
    '\n' +
    label +
    '\nLoaded model: ' +
    (seen || 'None')
}
$('gpu').onclick = () => {
  $('monitor').showModal()
  monitor()
}
$('unload').onclick = async () => {
  $('monitor').close()
  await api('unload', {})
  seen = ''
  notify('Model cache cleared')
}
function running(active) {
  busy = active
  $('loading').hidden = !active
  $('generate').disabled = active
  $('cancel').disabled = false
  $('cancel').textContent = 'Cancel'
  $('unload').disabled = active
}
async function poll() {
  try {
    const s = await api('state')
    seen = s.loaded
    $('warning').textContent =
      privateMode && !ownRender ? '' : s.error || s.warning
    $('phase').textContent = s.message
    document.querySelector('progress').value = s.progress
    const elapsed =
      Math.floor(s.elapsed / 60) + ':' + String(s.elapsed % 60).padStart(2, '0')
    const stage =
      s.progress >= 1 ? 'Finishing' : Math.floor(100 * s.progress) + '%'
    $('timing').textContent = stage + ' · ' + elapsed + ' elapsed'
    if (s.busy) {
      if (!busy) running(true)
      setTimeout(poll, 550)
    } else if (busy) {
      running(false)
      const reveal = ownRender || !privateMode
      ownRender = false
      if (!reveal)
        return notify('Render ended. Check Gallery for saved images.')
      await reload()
      const last = items.find((i) => i.name === s.images.at(-1))
      if (last) {
        recent = true
        show(last)
      }
      notify(s.error || s.message)
    }
  } catch (error) {
    ownRender = false
    running(false)
    notify(error.message)
  }
}
$('cancel').onclick = async () => {
  $('cancel').disabled = true
  $('cancel').textContent = 'Stopping…'
  try {
    await api('cancel', {})
  } catch (error) {
    $('cancel').disabled = false
    $('cancel').textContent = 'Cancel'
    notify(error.message)
  }
}
$('controls').addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && event.ctrlKey && !event.isComposing) {
    event.preventDefault()
    if (!busy && !event.repeat) $('controls').requestSubmit($('generate'))
  }
})
$('controls').onsubmit = async (event) => {
  event.preventDefault()
  if (busy) return
  const d = data()
  if (!d.idea.trim()) {
    focusPrompt()
    return notify('Describe an image first.')
  }
  if (!$('refine').hidden) {
    if (!starting) return notify('Choose a starting image first.')
    d.source = starting
    if ($('region').checked) d.box = bounds.map((id) => +$(id).value)
  }
  if (!$('portrait').hidden && $('face').files.length)
    d.face = await read($('face').files[0])
  running(true)
  $('warning').textContent = ''
  document.querySelector('progress').value = 0
  $('phase').textContent = 'Preparing…'
  $('timing').textContent = '0% · 0:00 elapsed'
  $('cancel').disabled = true
  focusCanvas()
  try {
    ownRender = true
    await api('generate', d)
    $('cancel').disabled = false
    poll()
  } catch (error) {
    ownRender = false
    running(false)
    notify(error.message)
  }
}
function privacyControl() {
  const btn = $('privacy')
  btn.classList.toggle('selected', privateMode)
  btn.setAttribute('aria-pressed', String(privateMode))
  btn.title = privateMode
    ? 'Privacy on · Turn off to show history'
    : 'Privacy off · Hide history'
  btn.disabled = false
}
$('privacy').onclick = async () => {
  privateMode = !privateMode
  localStorage.privacy = privateMode ? 'on' : 'off'
  privacyControl()
  if (privateMode) {
    ownRender = false
    $('search').value = ''
    $('idea').value = ''
    $('negative').value = config.negative
    $('warning').textContent = ''
    $('face').value = $('source').value = ''
    starting = ''
    $('original').removeAttribute('src')
    $('mode').selectedIndex = 0
    $('cards').replaceChildren()
    show(null)
    page(false)
    refresh()
    notify('Privacy on · History hidden and prompt fields cleared')
  } else {
    refresh()
    await reload()
    notify('Privacy off · Gallery previews and Recent images enabled')
  }
}

async function init() {
  config = await api('config')
  options('model', config.models)
  options('preset', Object.keys(presets))
  options('compare', ['', 'steps', ...config.models])
  $('compare').options[0].text = 'Off'
  $('compare').options[1].text = '20, 30 and 50 steps'
  for (const id of ['width', 'height']) options(id, config.dimensions)
  for (const [key, values] of Object.entries(config.choices)) {
    const label = document.createElement('label')
    label.textContent = key[0].toUpperCase() + key.slice(1)
    const el = document.createElement('select')
    el.id = key
    label.append(el)
    $('choices').append(label)
    options(key, values)
  }
  bounds.forEach((key, i) => {
    const label = document.createElement('label')
    label.innerHTML =
      key +
      ' (%) <output></output><input id="' +
      key +
      '" type="range" min="0" max="100" value="' +
      (i < 2 ? 25 : 75) +
      '">'
    $('bounds').append(label)
  })
  $('reset').onclick = () => {
    HTMLFormElement.prototype.reset.call($('controls'))
    $('choices')
      .querySelectorAll('select')
      .forEach((el) => (el.selectedIndex = 0))
    starting = ''
    draftSteps = 2
    restore({ negative: config.negative, width: 512, height: 512, steps: 30 })
  }
  restore({
    negative: config.negative,
    width: 512,
    height: 512,
    ...JSON.parse(localStorage.darkroom || '{}'),
    ...(privateMode ? { idea: '', negative: config.negative } : {}),
  })
  if (!privateMode) await reload()
  recent = !privateMode && items.length > 0
  show(recent ? items[0] : null)
  privacyControl()
  await poll()
  monitor()
  setInterval(() => {
    if (!document.hidden) monitor().catch(() => {})
  }, 5000)
}
init()
