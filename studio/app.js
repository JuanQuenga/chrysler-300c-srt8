import { selectCoat, coefficients, coatHeader, renderCoat } from './coats.js'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { HDRLoader } from 'three/examples/jsm/loaders/HDRLoader.js'

const $ = (sel) => document.querySelector(sel)
const all = (sel) => Array.from(document.querySelectorAll(sel))
const stage = $('#scene')
const rad = Math.PI / 180
const v3 = (...v) => new THREE.Vector3(...v)
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches
const nextPaint = () =>
  new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)))
const mod = (x, n) => ((x % n) + n) % n
const paints = [
  // Label, UI sample, base color, metalness, base roughness.
  ['Inferno Red Crystal Pearl', '#b1102b', '#af0621', 0.396, 0.232],
  ['Deep Water Blue Pearl', '#125989', '#074789', 0.47, 0.249],
  ['Bright Silver Metallic', '#c4c5c7', '#a9abad', 0.62, 0.26],
  ['Brilliant Black Crystal Pearl', '#1d1e24', '#14151a', 0.29, 0.26],
]
const views = [
  // Name, azimuth and elevation. Detail cameras also specify target and framing.
  ['Front ¾', -49, 9.5],
  ['Driver side', 0, 3],
  ['Rear ¾', 46, 12],
  ['Rear', 90, 4],
  ['Passenger side', 180, 3],
  ['Front', 270, 3],
  ['Overhead', -15, 66],
  ['Shoulder line', 24, 5, [0.26, 0.831, 0.887], 2.87, 1.42],
  ['Grille', -86, 8.2, [-2.38, 0.602, 0.015], 2.23, 1.21],
  ['Headlight', -53, 14.5, [-2.265, 0.725, 0.708], 0.89, 0.5],
  ['Tail lamp', 61, 12, [2.262, 0.919, 0.755], 0.785, 0.57],
  ['Front wheel', -14, 6.5, [-1.635, 0.414, 0.851], 1.39, 0.949],
]
const progress = (text, k) => {
  $('#loadText').textContent = text
  $('#bar').style.width = k + '%'
}
function decode(id) {
  const node = $('#file-' + id),
    b64 = node.textContent.trim()
  const data =
    typeof Uint8Array.fromBase64 === 'function'
      ? Uint8Array.fromBase64(b64)
      : (() => {
          const out = new Uint8Array((b64.length / 4) * 3)
          let n = 0
          for (let i = 0; i < b64.length; i += 524288) {
            const str = atob(b64.slice(i, i + 524288))
            for (let j = 0; j < str.length; j++) out[n++] = str.charCodeAt(j)
          }
          return out.subarray(0, n)
        })()
  node.remove()
  return data
}
async function unpack(id) {
  const source = new Blob([decode(id)]).stream()
  const unzip = new DecompressionStream('gzip')
  return new Response(source.pipeThrough(unzip)).arrayBuffer()
}
let renderer, scene, camera, orbit, model, pmrem, ground
let chosen = 0,
  spinning = false,
  idle = true,
  tween = null,
  queued = false,
  animating = false,
  last = 0
let viewIndex = 0,
  atView = true,
  anchor = null,
  envName = 'loft',
  envToken = 0
const grid = []
const finiteRig = { value: 1 }
// Bring studio reflections to the distance of a real light tent. A translated
// panel samples a different part of a nearby strip light. Daylight stays distant.
const envChunk = THREE.ShaderChunk.envmap_physical_pars_fragment.replace(
  'reflectVec = transformDirectionByInverseViewMatrix( reflectVec, viewMatrix );',
  `reflectVec = transformDirectionByInverseViewMatrix( reflectVec, viewMatrix );
 vec3 place = cameraPosition - transpose(mat3(viewMatrix)) * vViewPosition;
 vec3 offset = (place - vec3(0.0,0.85,0.0)) * closeness;
 float projection = dot(offset,reflectVec);
 float intercept = sqrt(max(0.00001, projection*projection+1.0-dot(offset,offset)))-projection;
 reflectVec = normalize(offset+reflectVec*intercept);`,
)
function addLighting(m, code) {
  const inCabin = [
    'leather',
    'headliner',
    'seam',
    'seat',
    'piping',
    'dash',
    'accent',
    'belt',
    'felt',
    'darkwalnut',
    'dial',
    'paper',
    'screen',
  ].includes(code)
  const foot = [
    'tire',
    'tread',
    'tireletter',
    'flutes',
    'black',
    'liner',
    'brake',
    'caliper',
    'iron',
    'steel',
    'aluminized',
  ].includes(code)
  let tail = ''
  if (inCabin) tail += 'outgoingLight *= 0.21;'
  if (foot)
    tail += `float h= (cameraPosition-transpose(mat3(viewMatrix))*vViewPosition).y;
 outgoingLight *= mix(0.16,1.,smoothstep(.007,.20,h));`
  if (code === 'red') {
    tail += renderCoat
  }
  if (code === 'glass' || code === 'rglass' || code === 'sun')
    tail += 'outgoingLight *= vec3(.593,.738,.841);'
  m.customProgramCacheKey = () => tail
  m.onBeforeCompile = (shader) => {
    shader.uniforms.closeness = finiteRig
    if (code === 'red') {
      Object.assign(shader.uniforms, coefficients)
      shader.fragmentShader = coatHeader + shader.fragmentShader
    }
    shader.fragmentShader =
      'uniform float closeness;\n' +
      shader.fragmentShader
        .replace('#include <envmap_physical_pars_fragment>', envChunk)
        .replace('#include <opaque_fragment>', tail + '\n#include <opaque_fragment>')
  }
}
const finishes = new Map(),
  envs = new Map()
function updatePaint(n) {
  chosen = n
  selectCoat(n)
  const [name, chip, c, metal, rough] = paints[n]
  const body = new THREE.Color(c)
  for (const [name, scale] of [
    ['red', 1],
    ['return', 0.449],
    ['shade', 0.183],
  ]) {
    for (const mat of finishes.get(name) || []) {
      mat.color.copy(body).multiplyScalar(scale)
      mat.metalness = metal
      mat.roughness = scale === 1 ? 0.514 : rough + 0.112 * (1 - scale)
    }
  }
  all('.color').forEach((b, i) => b.setAttribute('aria-pressed', i === n))
  $('#colorName').textContent = name
  refresh()
}
function prepareModel() {
  model.position.x = -2.49936
  scene.add(model)
  const films = []
  model.traverse((o) => {
    if (!o.isMesh) return
    const m = o.material
    const code = m.userData.finish
    if (!finishes.has(code)) finishes.set(code, new Set())
    if (!finishes.get(code).has(m)) addLighting(m, code)
    finishes.get(code).add(m)
    const pos = o.geometry.attributes.position
    for (let i = 0; i < pos.count; i += Math.max(2, Math.ceil(pos.count / 100))) {
      grid.push(v3(pos.getX(i) - 2.49936, pos.getY(i), pos.getZ(i)))
    }
    if (m.transparent) {
      m.depthWrite = false
      m.forceSinglePass = true
    }
    if (code === 'film' || code === 'tailRed') {
      films.push(o)
      m.color.setHex(0x3a0304)
      m.metalness = 0.01
      m.opacity = 0.25
      m.clearcoat = 1
      o.renderOrder = 6
    }
    if (code === 'lens' || code === 'headLens' || code === 'tailColorless') {
      m.clearcoat = 1
      m.opacity = 0.166
      m.metalness = 0.064
      o.renderOrder = 5
    }
    if (code === 'hid' || code === 'xenon' || code === 'shutter' || code === 'bulbGlass') {
      o.renderOrder = 1
    }
    if (code === 'glass' || code === 'rglass' || code === 'sun') {
      m.side = THREE.DoubleSide
      m.forceSinglePass = true
      m.color.setHex(0x13242e)
      m.metalness = 0.05
      m.roughness = 0.073
      m.clearcoat = 0.94
      m.clearcoatRoughness = 0.055
      m.opacity = code === 'glass' ? 0.502 : code === 'sun' ? 0.813 : 0.596
      o.renderOrder = 2
    }
    if (code === 'alloy') {
      m.metalness = 0.891
      m.roughness = 0.187
    }
  })
  // A thin dyed layer attenuates the retroreflectors under the red outer cover.
  for (const f of films) {
    const mask = new THREE.Mesh(
      f.geometry,
      new THREE.MeshBasicMaterial({
        color: 0xff161e,
        toneMapped: false,
        transparent: true,
        depthWrite: false,
        premultipliedAlpha: true,
        blending: THREE.MultiplyBlending,
      }),
    )
    mask.renderOrder = 4
    f.add(mask)
  }
  model.updateMatrixWorld()
}
async function floor() {
  const img = await createImageBitmap(new Blob([decode('floor')], { type: 'image/png' }), {
    imageOrientation: 'flipY',
  })
  const texture = new THREE.Texture(img)
  texture.colorSpace = THREE.SRGBColorSpace
  texture.needsUpdate = true
  ground = new THREE.Mesh(
    new THREE.PlaneGeometry(11.6, 8.7),
    new THREE.MeshBasicMaterial({
      map: texture,
      color: 0xffffff,
      toneMapped: false,
      depthWrite: false,
    }),
  )
  ground.position.y = -0.0013
  ground.rotation.x = -Math.PI * 0.5
  ground.renderOrder = -2
  scene.add(ground)
}
async function loadRig(name) {
  const hdr = new HDRLoader().parse(await unpack(name))
  const texture = new THREE.DataTexture(hdr.data, hdr.width, hdr.height, THREE.RGBAFormat, hdr.type)
  texture.colorSpace = THREE.LinearSRGBColorSpace
  texture.flipY = true
  texture.mapping = THREE.EquirectangularReflectionMapping
  texture.minFilter = texture.magFilter = THREE.LinearFilter
  texture.needsUpdate = true
  const rig = pmrem.fromEquirectangular(texture)
  texture.dispose()
  return rig
}
async function light(name) {
  const token = ++envToken
  if (!envs.has(name)) envs.set(name, loadRig(name))
  const result = await envs.get(name)
  if (token !== envToken) return
  scene.environment = result.texture
  envName = name
  const [power, exp, delta] = {
    loft: [0.542, 0.978, -29],
    inspection: [0.311, 0.957, 0],
    yard: [0.824, 1.02, -57],
  }[name]
  finiteRig.value = name === 'loft' ? 0.11764 : 0
  scene.environmentIntensity = power
  renderer.toneMappingExposure = exp
  all('[data-lamp]').forEach((el) => el.setAttribute('aria-pressed', el.dataset.lamp === name))
  scene.environmentRotation.y = (delta + Number($('#yaw').value)) * rad
  refresh()
}
function aim(w, h, preset) {
  const [label, angle, elev, destination, dw, dh] = preset
  const az = angle * rad,
    el = elev * rad
  const forward = v3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el))
  const hor = v3(Math.cos(az), 0, -Math.sin(az))
  const ver = v3().crossVectors(forward, hor)
  const nearPortrait = w < h && w < 760
  const height = h - (nearPortrait ? 241 : h < 541 ? 114 : 194)
  const useH = Math.min(nearPortrait ? 0.625 : 0.662, Math.max(height / h, 0.46))
  const useW = w < 720 ? 0.932 : 0.85
  const aspect = w / h
  const fov = destination ? 27 : angle === 0 || angle === 180 ? 15 : 23.5
  const t = Math.tan((rad * fov) / 2)
  const tX = t * aspect * useW
  const tY = t * useH
  const target = destination ? v3(...destination) : v3(0, 0.75, 0)
  let distance
  if (destination) {
    distance = Math.max((dw * 0.5) / tX, (dh * 0.5) / tY)
  } else {
    const a = v3()
    // Keep this camera centered on the true perspective envelope.
    for (let k = 0; k < 5; k++) {
      let r = -Infinity,
        l = -Infinity,
        b = -Infinity,
        u = -Infinity
      for (const point of grid) {
        a.subVectors(point, target)
        const x = a.dot(hor) / tX,
          y = a.dot(ver) / tY,
          z = a.dot(forward)
        l = Math.max(l, z - x)
        r = Math.max(r, z + x)
        b = Math.max(b, z - y)
        u = Math.max(u, z + y)
      }
      target.addScaledVector(hor, (r - l) * 0.5 * tX)
      target.addScaledVector(ver, (u - b) * 0.5 * tY)
      distance = Math.max((l + r) * 0.5, (u + b) * 0.5)
    }
  }
  return { target, distance, az, el, fov }
}
function state() {
  const p = v3().subVectors(camera.position, orbit.target)
  return {
    target: orbit.target.clone(),
    distance: p.length(),
    az: Math.atan2(p.x, p.z),
    el: Math.asin(p.y / p.length()),
    fov: camera.fov,
  }
}
function frame(data) {
  const { target, distance, az, el, fov } = data
  camera.position.setFromSphericalCoords(distance, Math.PI * 0.5 - el, az).add(target)
  orbit.target.copy(target)
  if (Math.abs(fov - camera.fov) > 0.0001) {
    camera.fov = fov
    camera.updateProjectionMatrix()
  }
  orbit.update()
}
function go(data, instant = false) {
  if (!renderer) return
  if (instant || reduced) {
    tween = null
    frame(data)
    refresh()
  } else {
    const a = state()
    data.az = a.az + mod(data.az - a.az + Math.PI, Math.PI * 2) - Math.PI
    tween = { a, b: data, start: performance.now(), time: 630 }
    refresh()
  }
}
function choose(n, instant = false) {
  setSpin(false)
  viewIndex = mod(n, views.length)
  atView = true
  $('#angle span').textContent = views[viewIndex][0]
  all('#menu button').forEach((b, i) => b.setAttribute('aria-pressed', i === viewIndex))
  menu(false)
  go(aim(stage.clientWidth, stage.clientHeight, views[viewIndex]), instant)
}
function customView() {
  atView = false
  $('#angle span').textContent = 'Free view'
  all('#menu button').forEach((b) => b.setAttribute('aria-pressed', false))
}
function setSpin(v) {
  spinning = v
  if (v) {
    tween = null
    customView()
  }
  $('#spin').setAttribute('aria-pressed', v)
  if (spinning) refresh()
}
function refresh() {
  if (queued || animating || !scene || !model) return
  queued = true
  requestAnimationFrame(render)
}
function render(at) {
  animating = true
  queued = false
  const dt = Math.min(0.1, (at - last) / 1000)
  last = at
  if (tween) {
    const { a, b, time, start } = tween
    const k = Math.max(0, Math.min(1, (at - start) / time))
    const t = k * k * (3 - 2 * k)
    const tmp = { target: a.target.clone().lerp(b.target, t) }
    for (const attr of ['distance', 'az', 'el', 'fov'])
      tmp[attr] = THREE.MathUtils.lerp(a[attr], b[attr], t)
    frame(tmp)
    if (k === 1) tween = null
  }
  if (spinning) {
    orbit.autoRotate = true
    orbit.update(dt)
    orbit.autoRotate = false
  }
  ground.visible = camera.position.y > 0
  renderer.render(scene, camera)
  animating = false
  if (spinning || tween) refresh()
}
function resize() {
  if (!renderer) return
  const w = stage.clientWidth,
    h = stage.clientHeight
  if (!w || !h) return
  camera.aspect = w / h
  camera.updateProjectionMatrix()
  renderer.setPixelRatio(Math.min(2.35, devicePixelRatio, Math.sqrt(7400000 / (w * h))))
  renderer.setSize(w, h, false)
  if (atView && grid.length) choose(viewIndex, true)
  refresh()
}
function focus(ev) {
  if (!model) return
  const r = stage.getBoundingClientRect()
  const v = new THREE.Vector2(
    ((ev.clientX - r.x) / r.width) * 2 - 1,
    1 - ((ev.clientY - r.y) / r.height) * 2,
  )
  const ray = new THREE.Raycaster()
  ray.setFromCamera(v, camera)
  const hit = ray.intersectObject(model, true)[0]
  if (!hit) return
  const now = state()
  now.target = hit.point
  now.distance = THREE.MathUtils.clamp(now.distance * 0.42, 0.34, 2.2)
  setSpin(false)
  customView()
  go(now)
}
function menu(v) {
  $('#menu').hidden = !v
  $('#angle').setAttribute('aria-expanded', v)
}
function clean(toggle = true) {
  if (toggle) $('main').classList.toggle('clean')
  else $('main').classList.remove('clean')
  menu(false)
}
async function fullscreen() {
  if (document.fullscreenElement) await document.exitFullscreen()
  else if (document.fullscreenEnabled) await document.documentElement.requestFullscreen().catch(() => {})
}
function bind() {
  paints.forEach(([name, chip], i) => {
    const el = document.createElement('button')
    el.className = 'color'
    el.title = name
    el.setAttribute('aria-label', name)
    el.style.setProperty('--chip', chip)
    el.onclick = () => updatePaint(i)
    $('#palette').appendChild(el)
  })
  views.forEach(([name], i) => {
    const el = document.createElement('button')
    el.innerHTML = '<span>' + String(i + 1).padStart(2, '0') + '</span><span>' + name + '</span>'
    el.onclick = () => choose(i)
    $('#menu').appendChild(el)
  })
  $('#prev').onclick = () => choose(viewIndex - 1)
  $('#next').onclick = () => choose(viewIndex + 1)
  $('#angle').onclick = () => menu($('#menu').hidden)
  $('#spin').onclick = () => setSpin(!spinning)
  $('#reset').onclick = () => choose(0)
  $('#full').onclick = fullscreen
  if (!document.fullscreenEnabled) $('#full').hidden = true
  $('#hide').onclick = $('#restore').onclick = () => clean()
  $('#info').onclick = () => {
    $('#book').showModal()
    setSpin(false)
  }
  $('#close').onclick = () => $('#book').close()
  $('#book').onclick = (e) => {
    if (e.target === $('#book') && e.clientX < $('#book').getBoundingClientRect().left) $('#book').close()
  }
  $('#yaw').oninput = () => {
    $('#lreset').textContent = $('#yaw').value + '°'
    light(envName)
  }
  $('#lreset').onclick = () => {
    $('#yaw').value = 0
    $('#yaw').oninput()
  }
  all('[data-lamp]').forEach((b) => (b.onclick = () => light(b.dataset.lamp)))
  if (matchMedia('(pointer:coarse)').matches) $('#help').textContent = 'Drag to orbit · Pinch to zoom'
  const dismiss = () => $('#help').setAttribute('data-hide', '')
  setTimeout(dismiss, 10200)
  document.addEventListener(
    'pointerdown',
    (e) => {
      if (!e.target.closest('#menu,#angle')) menu(false)
      dismiss()
    },
    { capture: true },
  )
  stage.addEventListener('dblclick', focus)
  stage.addEventListener('wheel', dismiss, { passive: true })
  document.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || $('#book').open || e.target instanceof HTMLInputElement)
      return
    const key = e.key.toLowerCase()
    if (key === 'escape') {
      clean(false)
      return
    }
    if (key === ' ' && e.target instanceof HTMLButtonElement) return
    const action = {
      arrowright: () => choose(viewIndex + 1),
      arrowleft: () => choose(viewIndex - 1),
      r: () => choose(0),
      f: fullscreen,
      h: () => clean(),
      ' ': () => setSpin(!spinning),
    }[key]
    if (action) {
      e.preventDefault()
      action()
      dismiss()
    }
  })
  orbit.addEventListener('start', () => {
    tween = null
    setSpin(false)
    anchor = state()
    idle = false
  })
  orbit.addEventListener('end', () => {
    idle = true
  })
  orbit.addEventListener('change', () => {
    if (!idle && anchor) customView()
    refresh()
  })
  new ResizeObserver(resize).observe(stage)
}
async function start() {
  progress('Loading studio', 11)
  await nextPaint()
  renderer = new THREE.WebGLRenderer({
    antialias: true,
    alpha: false,
    powerPreference: 'high-performance',
  })
  renderer.setClearColor(0x000000, 1)
  renderer.outputColorSpace = THREE.SRGBColorSpace
  THREE.ShaderChunk.tonemapping_pars_fragment = THREE.ShaderChunk.tonemapping_pars_fragment.replace(
    'vec3 CustomToneMapping( vec3 color ) { return color; }',
    `vec3 CustomToneMapping( vec3 color ) {
     color *= toneMappingExposure;
     float minimum = min(color.r,min(color.g,color.b));
     float offset = minimum < 0.034 ? minimum * (.70 - 9.0 * minimum) : 0.0134;
     color = max(color - vec3(offset),vec3(0.));
     float peak = max(color.r,max(color.g,color.b));
     if(peak<.70)return color;
     float shoulder = 1.0 - .09 / (peak-.4);
     float white = 1.0 - 1.0/(1.0+.20*(peak-shoulder));
     return mix(color*(shoulder/peak),vec3(shoulder),white);
   }`,
  )
  renderer.toneMapping = THREE.CustomToneMapping
  renderer.domElement.setAttribute('aria-label', 'Orbiting view of a 2010 Chrysler 300C SRT8')
  renderer.domElement.tabIndex = 0
  stage.appendChild(renderer.domElement)
  scene = new THREE.Scene()
  camera = new THREE.PerspectiveCamera(23.5, 1, 0.018, 140)
  camera.position.set(-6, 1.6, 6)
  pmrem = new THREE.PMREMGenerator(renderer)
  pmrem.compileEquirectangularShader()
  const lights = Promise.all([floor(), light('loft')])
  orbit = new OrbitControls(camera, renderer.domElement)
  orbit.enableDamping = false
  orbit.zoomToCursor = true
  orbit.zoomSpeed = 1.17
  orbit.rotateSpeed = 0.82
  orbit.autoRotateSpeed = 1.75
  orbit.minDistance = 0.13
  orbit.maxDistance = 66
  orbit.minPolarAngle = 0.001
  orbit.maxPolarAngle = Math.PI - 0.001
  orbit.maxTargetRadius = 3.6
  orbit.cursor.set(0, 0.71, 0)
  resize()
  progress('Opening 300C SRT8', 27)
  const bytes = await unpack('model')
  progress('Assembling panels', 55)
  const asset = await new GLTFLoader().parseAsync(bytes, '')
  await lights
  model = asset.scene
  prepareModel()
  bind()
  updatePaint(0)
  choose(0, true)
  progress('Finishing reflections', 84)
  if (renderer.extensions.has('KHR_parallel_shader_compile')) await renderer.compileAsync(scene, camera)
  else renderer.compile(scene, camera)
  renderer.render(scene, camera)
  progress('Ready', 100)
  await nextPaint()
  $('#status').classList.add('done')
  window.ready = true
}
start().catch((err) => {
  console.error(err)
  $('#status').classList.add('failed')
  $('#loadText').textContent =
    'The model could not open. Use a current browser with WebGL 2 and hardware acceleration. ' +
    err.message
})
