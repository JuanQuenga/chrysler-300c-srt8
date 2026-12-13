import { build } from 'esbuild'
import { readFile, writeFile, stat, mkdir } from 'node:fs/promises'
import { gzipSync } from 'node:zlib'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
const base = dirname(fileURLToPath(import.meta.url))
const source = process.argv[2] || 'SRT8.glb'
const target = process.argv[3] || 'Chrysler-300C.html'
const part = (src) => readFile(join(base, src), 'utf8')
await mkdir(join(base, 'cache'), { recursive: true })
async function payload(label, file, zip = true) {
  let bytes
  if (zip) {
    const path = join(base, 'cache', label + '.gz')
    const tag = resolve(file) + '|' + (await stat(file)).mtimeMs
    if (tag === (await readFile(path + '.source', 'utf8').catch(() => ''))) {
      bytes = await readFile(path)
    } else {
      bytes = gzipSync(await readFile(file), { level: 6 })
      await writeFile(path, bytes)
      await writeFile(path + '.source', tag)
    }
  } else bytes = await readFile(file)
  return (
    '<script type="application/octet-stream" id="file-' +
    label +
    '">' +
    bytes.toString('base64') +
    '</script>'
  )
}
const data = await Promise.all([
  payload('model', source),
  payload('floor', join(base, 'shadow.png'), false),
  ...['loft', 'inspection', 'yard'].map((x) => payload(x, join(base, x + '.hdr'))),
])
const app = await build({
  entryPoints: [join(base, 'app.js')],
  platform: 'browser',
  target: 'es2022',
  bundle: true,
  format: 'iife',
  minify: true,
  legalComments: 'inline',
  write: false,
})
const mark = await part('mark.svg')
const html = (await part('template.html'))
  .replaceAll('{{mark}}', () => mark)
  .replace('{{data}}', () => data.join('\n'))
  .replace('{{app}}', () => app.outputFiles[0].text.replace(/<\/script/gi, '<\\/script'))
const license = [
  await part('../LICENSE'),
  '3D model © 2026 Juan Quenga. CC BY 4.0. https://creativecommons.org/licenses/by/4.0/',
  'https://github.com/JuanQuenga/chrysler-300c-srt8',
  await part('../node_modules/three/LICENSE'),
].join('\n')
await writeFile(
  target,
  html.replace(
    '<head>',
    () =>
      '<head>\n<!--\n' +
      license +
      '\nDaylight reflections from Mall Parking Lot by Poly Haven, CC0.\nhttps://polyhaven.com/a/mall_parking_lot\n-->',
  ),
)
console.log('Wrote', target, ((await stat(target)).size / 1048576).toFixed(2), 'MiB')
