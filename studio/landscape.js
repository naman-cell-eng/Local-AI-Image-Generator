// Original procedural studies for the empty canvas. Draw once, never during inference.
const studies = [
  [
    'Ember Valley',
    'A glowing apricot sun over misty pine ridges, a still alpine lake, layered silhouettes, cinematic film grain',
    '#42334f',
    '#ff9261',
    '#ffcf94',
    '#cc6354',
    '#15182a',
  ],
  [
    'Blue hour',
    'A silver moon above an alpine fjord, luminous cobalt mist and deep blue fir trees',
    '#121838',
    '#5179bd',
    '#b4dee8',
    '#496c99',
    '#080e24',
  ],
  [
    'Jade coast',
    'Misty evergreen islands at sunrise, pale jade water, soft atmospheric light',
    '#306671',
    '#a3c9b9',
    '#ffe5b1',
    '#669d91',
    '#0a2730',
  ],
  [
    'Rose quartz',
    'Lavender peaks and a pink sky at twilight, reflected light, dreamy landscape',
    '#382b62',
    '#d17fad',
    '#ffc4ac',
    '#ac638a',
    '#211939',
  ],
  [
    'Solstice',
    'Golden sunlight in a desert canyon, terracotta cliffs, drifting dust, warm ochre haze',
    '#b45838',
    '#ffc461',
    '#fff0ac',
    '#d38747',
    '#3e1c24',
  ],
]
function landscape(index) {
  const canvas = document.createElement('canvas')
  canvas.width = 1200
  canvas.height = 816
  const c = canvas.getContext('2d')
  const [, , sky, horizon, light, far, near] = studies[index]
  let seed = 8723 + index * 98
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647
  function gradient(y, end, ...colors) {
    const g = c.createLinearGradient(0, y, 0, end)
    colors.forEach((color, i) => g.addColorStop(i / (colors.length - 1), color))
    return g
  }
  c.fillStyle = gradient(0, 480, sky, horizon, light)
  c.fillRect(0, 0, 1200, 816)
  for (let i = 0; i < 280; i++) {
    c.fillStyle = '#fff9'
    c.fillRect(rand() * 1200, rand() * 260, rand() * 2, 1.5)
  }
  const x = [720, 410, 630, 855, 510][index]
  c.shadowColor = light
  c.shadowBlur = 70
  c.fillStyle = '#fff1c8'
  c.beginPath()
  c.arc(x, 310, index === 1 ? 48 : 92, 0, Math.PI * 2)
  c.fill()
  c.shadowBlur = 0
  for (let i = 0; i < 100; i++) {
    c.fillStyle = light + '20'
    c.beginPath()
    c.ellipse(
      rand() * 1200,
      220 + rand() * 180,
      rand() * 150,
      rand() * 3,
      0,
      0,
      7,
    )
    c.fill()
  }
  for (let layer = 0; layer < 7; layer++) {
    const ridge = []
    let noise = 0
    const phase = rand() * 6
    for (let i = 0; i <= 1200; i++) {
      noise = noise * 0.965 + rand() * 5 - 2.5
      const edge = Math.abs(i - 620) / 620
      ridge.push(
        401 +
          layer * 42 +
          (layer > 4 ? 130 : 0) +
          noise +
          Math.sin(i / 100 + phase) * 29 +
          Math.sin(i / 35 + phase) * 6 -
          edge *
            (110 + layer * 18) *
            (0.6 + 0.5 * Math.cos(layer * 3 + i / 400)),
      )
    }
    c.fillStyle = layer === 0 ? far : near
    c.globalAlpha = 0.47 + layer * 0.085
    c.beginPath()
    ridge.forEach((y, i) => c.lineTo(i, y))
    c.lineTo(1200, 816)
    c.lineTo(0, 816)
    c.fill()
    c.globalAlpha = 1
    if (layer < 6) {
      c.fillStyle = gradient(
        300 + layer * 44,
        565 + layer * 30,
        horizon + '00',
        horizon + 'a0',
      )
      c.fillRect(0, 0, 1200, 816)
    }
    if (layer === 4) {
      c.fillStyle = gradient(580, 815, horizon, sky)
      c.fillRect(0, 580, 1200, 236)
      for (let i = 0; i < 2500; i++) {
        const px = rand() * 1200
        c.fillStyle =
          Math.abs(px - x) < rand() * 110 ? light + 'bb' : near + '34'
        c.fillRect(px, 580 + rand() * 236, rand() * 50, 1.4)
      }
    }
    if (layer >= 5 && index !== 4) {
      c.fillStyle = near
      for (let i = 0; i < 1200; i += 3) {
        let h =
          (rand() ** 4 * (layer === 6 ? 155 : 42) * Math.abs(i - 620)) / 620
        if (ridge[i] > 595 && i > 300 && i < 940) continue
        for (let j = 1; j < 14; j++) {
          let y = ridge[i] - h + (j * h) / 12
          let w = ((j * h) / 100) * (0.5 + rand() * 0.6)
          c.beginPath()
          c.moveTo(i, y - h * 0.22)
          c.lineTo(i - w, y)
          c.lineTo(i + w, y)
          c.fill()
        }
      }
    }
  }
  const pixels = c.getImageData(0, 0, 1200, 816)
  for (let i = 0; i < pixels.data.length; i += 4) {
    const grain = rand() * 16 - 8
    for (let k = 0; k < 3; k++) pixels.data[i + k] += grain
  }
  c.putImageData(pixels, 0, 0)
  return canvas
}
