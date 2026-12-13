import { chromium } from 'playwright-core'
import { pathToFileURL } from 'node:url'
import { strict as assert } from 'node:assert'
import { mkdir } from 'node:fs/promises'
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH || '/usr/bin/chromium',
})
try {
  const page = await browser.newPage({ offline: true, viewport: { width: 1440, height: 900 } })
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  page.on('request', (e) => {
    if (/^https?:/.test(e.url())) errors.push('external request')
  })
  await mkdir('studio/tests', { recursive: true })
  await page.goto(pathToFileURL(process.argv[2] || 'Comparisons.html').href)
  const count = await page.locator('#camera option').count()
  assert.equal(count, Number(process.argv[3] || 5))
  for (let i = 0; i < count; i++) {
    await page.selectOption('#camera', String(i))
    const size = await page.evaluate(async () => {
      const imgs = [...document.querySelectorAll('figure img')]
      await Promise.all(imgs.map((i) => i.decode()))
      return imgs.map((i) => [i.naturalWidth, i.naturalHeight])
    })
    assert.deepEqual(size[0], size[1])
    assert.equal(size[0][0], 1440)
  }
  await page.selectOption('#camera', '1')
  await page.screenshot({ path: 'studio/tests/pairs.png', fullPage: true })
  await page.click('[data-layout=mix]')
  assert.equal(await page.locator('.render').evaluate((e) => getComputedStyle(e).opacity), '0.5')
  await page.locator('#slider').fill('68')
  assert.equal(await page.locator('.render').evaluate((e) => getComputedStyle(e).opacity), '0.68')
  await page.click('[data-layout=wipe]')
  const box = await page.locator('#stage').boundingBox()
  await page.mouse.click(box.x + 0.28 * box.width, box.y + 10)
  assert.equal(await page.locator('#slider').inputValue(), '28')
  await page.setViewportSize({ width: 390, height: 844 })
  for (const k of ['wipe', 'pair', 'mix']) {
    await page.click('[data-layout=' + k + ']')
    assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth))
  }
  await page.click('#prev')
  assert.equal(await page.locator('#camera').inputValue(), '0')
  await page.screenshot({ path: 'studio/tests/pairs-mobile.png', fullPage: true })
  assert.deepEqual(errors, [])
  console.log(
    count,
    'pairs passed offline, both image sizes match, overlay and wipe work, no mobile overflow',
  )
} finally {
  await browser.close()
}
