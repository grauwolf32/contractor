const assert = require('node:assert/strict');
const { createRequire } = require('node:module');
const { resolve } = require('node:path');
const { pathToFileURL } = require('node:url');
const { after, before, test } = require('node:test');

const uiRequire = createRequire(resolve(__dirname, '../../../ui/package.json'));
const { chromium } = uiRequire('@playwright/test');
const url = pathToFileURL(resolve(__dirname, 'index.html')).href;
let browser;

before(async () => { browser = await chromium.launch({ headless: true }); });
after(async () => { await browser?.close(); });

async function withPage(width, theme, check) {
  const page = await browser.newPage({ viewport: { width, height: 1000 } });
  const errors = [], remoteRequests = [];
  page.on('pageerror', error => errors.push(String(error)));
  page.on('request', request => {
    if (/^https?:/.test(request.url())) remoteRequests.push(request.url());
  });
  try {
    await page.goto(url);
    await page.locator('#theme').selectOption(theme);
    await check(page);
    assert.deepEqual(errors, [], 'no browser errors');
    assert.deepEqual(remoteRequests, [], 'the map remains offline');
  } finally {
    await page.close();
  }
}

async function layout(page, mode) {
  const ids = mode === 'overview' ? ['group-hyp', 'lh'] : ['h8', 'h9'];
  return Promise.all(ids.map(id => page.locator('#node-' + id).boundingBox()));
}

async function checkCards(page, mode) {
  const result = await page.evaluate(mode => ({
    overflow: document.documentElement.scrollWidth > innerWidth,
    clipped: [...document.querySelectorAll(
      mode === 'list' ? '#list-view .node' : '#world .node',
    )].filter(node => node.scrollHeight > node.clientHeight + 1
      || node.scrollWidth > node.clientWidth + 1).map(node => node.dataset.node),
  }), mode);
  assert.deepEqual(result, { overflow: false, clipped: [] });
}

for (const width of [390, 760, 1440]) {
  for (const theme of ['light', 'dark', 'black']) {
    for (const mode of ['overview', 'history']) {
      test(`${width}px ${theme}: list → ${mode} preserves layout`, async () => {
        await withPage(width, theme, async page => {
          await page.locator('#' + mode).click();
          const expected = await layout(page, mode);
          assert.ok(expected.every(Boolean), 'baseline nodes are present');
          await page.locator('#list').click();
          await checkCards(page, 'list');
          await page.locator('#' + mode).click();
          assert.deepEqual(await layout(page, mode), expected);
          await checkCards(page, mode);
        });
      });
    }
  }
}

for (const mode of ['overview', 'history', 'list']) {
  test(`${mode}: empty search is visible and clearing it restores nodes`, async () => {
    await withPage(1440, 'dark', async page => {
      await page.locator('#' + mode).click();
      await page.locator('[data-topic="hyp"]').click();
      await page.locator('#search').fill('zzzz-unmatched');
      const container = page.locator(mode === 'list' ? '#list-view' : '#world');
      assert.equal(await container.locator('.empty').isVisible(), true);
      assert.match(await container.locator('.empty').innerText(), /Совпадений нет/);
      await page.locator('#search').fill('');
      assert.ok(await container.locator('.node').count() > 0);
      assert.equal(await container.locator('.empty').count(), 0);
    });
  });
}
