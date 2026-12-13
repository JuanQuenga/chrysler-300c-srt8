import { chromium } from 'playwright-core'
import { pathToFileURL } from 'node:url'
import { mkdir } from 'node:fs/promises'
import { strict as assert } from 'node:assert'
const target = process.argv[2] || 'Chrysler-300C.html'
const out = process.argv[3] || 'studio/tests'
const tests = process.argv.slice(4)
await mkdir(out, { recursive: true })
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH || '/usr/bin/chromium',
  args: [
    '--enable-unsafe-swiftshader',
    '--use-angle=swiftshader',
    '--disable-background-timer-throttling',
  ],
})
try {
  const p = await browser.newPage({
    viewport: { width: 1500, height: 886 },
    offline: true,
    reducedMotion: 'reduce',
  })
  const errs = [],
    requests = []
  p.on('pageerror', (e) => {
    console.warn(e)
    errs.push(e)
  })
  p.on('console', (m) => {
    if (['warning', 'error'].includes(m.type())) console.log(m.text().slice(0, 1000))
    if (m.type() === 'error') errs.push(m.text())
  })
  p.on('request', (req) => {
    if (/^https?:/.test(req.url())) requests.push(req.url())
  })
  const start = Date.now()
  await p.goto(pathToFileURL(target).href, { waitUntil: 'domcontentloaded' })
  await p.waitForFunction(() => window.ready || document.querySelector('#status.failed'), null, {
    timeout: 80000,
  })
  assert(await p.evaluate(() => !!window.ready), await p.locator('#loadText').innerText())
  const tick = async (k = 3) =>
    p.evaluate(async (n) => {
      for (let i = 0; i < n; i++) await new Promise(requestAnimationFrame)
    }, k)
  const frame = async (name) => {
    await tick()
    await p.screenshot({ path: out + '/' + name + '.png', timeout: 90000 })
    console.log(
      name,
      Math.round((Date.now() - start) / 10) * 0.01,
      await p.locator('output').innerText(),
      await p.locator('#angle span').innerText(),
    )
  }
  await frame('main')
  const list = tests.length
    ? tests
    : [
        'v1',
        'v2',
        'v5',
        'v9',
        'v10',
        'v11',
        'c1',
        'c2',
        'v0',
        'c3',
        'yard',
        'c0',
        'inspection',
        'yaw90',
        'loft',
        'mobile',
        'tablet',
        'landscape',
      ]
  for (const action of list) {
    if (action.match(/^v\d+$/)) {
      await p.locator('#angle').click()
      await p.locator('#menu button').nth(+action.slice(1)).click()
    } else if (action.match(/^c\d$/)) {
      const b = p.locator('.color').nth(+action.slice(1))
      await b.click()
      assert((await b.getAttribute('aria-pressed')) === 'true')
    } else if (['loft', 'inspection', 'yard'].includes(action)) {
      await p.locator('[data-lamp=' + action + ']').click()
      await p.waitForSelector('[data-lamp=' + action + '][aria-pressed=true]')
    } else if (action.startsWith('yaw')) {
      await p.locator('#yaw').evaluate((el, n) => {
        el.value = n
        el.dispatchEvent(new Event('input'))
      }, +action.slice(3))
    } else if (action === 'mobile') await p.setViewportSize({ width: 390, height: 844 })
    else if (action === 'tablet') await p.setViewportSize({ width: 810, height: 1050 })
    else if (action === 'landscape') await p.setViewportSize({ width: 750, height: 394 })
    else if (action === 'wide') await p.setViewportSize({ width: 2560, height: 1440 })
    else if (action === 'orbit') {
      await p.mouse.move(552, 452)
      await p.mouse.down()
      await p.mouse.move(914, 496, { steps: 3 })
      await p.mouse.up()
      assert((await p.locator('#angle span').innerText()) === 'Free view')
    } else if (action === 'zoom') await p.mouse.wheel(0, -390)
    else if (action === 'focus') await p.mouse.dblclick(750, 442)
    else if (action === 'keyboard') await p.keyboard.press('ArrowRight')
    else await p.locator('#' + action).click()
    await frame(action)
  }
  console.log('External requests', requests.length, 'errors', errs.length)
  assert(!errs.length && !requests.length)
} finally {
  await browser.close()
}
