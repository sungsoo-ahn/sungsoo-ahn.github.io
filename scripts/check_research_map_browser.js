/* Homepage checks against an existing preview; never starts or restarts it. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

const argument = (name, fallback) => {
  const i = process.argv.indexOf(name);
  return i < 0 ? fallback : process.argv[i + 1];
};
const url = argument("--url", "http://127.0.0.1:4000/"),
  screenshots = argument("--screenshots", null);

function inspect() {
  const box = (node) => node.getBoundingClientRect(),
    rows = [...document.querySelectorAll(".rm-row, .rm-year h3")],
    map = box(document.querySelector(".rm-map")),
    overlaps = [];
  for (let i = 0; i < rows.length; i++)
    for (let j = i + 1; j < rows.length; j++) {
      const a = box(rows[i]),
        b = box(rows[j]);
      if (a.left < b.right - 1 && b.left < a.right - 1 && a.top < b.bottom - 1 && b.top < a.bottom - 1)
        overlaps.push(`${rows[i].textContent.trim().slice(0, 24)} / ${rows[j].textContent.trim().slice(0, 24)}`);
    }
  return {
    papers: document.querySelectorAll(".rm-row").length,
    stations: document.querySelectorAll(".rm-station").length,
    bars: document.querySelectorAll(".rm-bar").length,
    multi: document.querySelectorAll(".rm-multi").length,
    overlaps,
    summaries: [...document.querySelectorAll(".rm-summary")].filter((node) => node.offsetHeight > 10).length,
    domains: [...document.querySelectorAll(".rm-domains")].filter((node) => node.offsetHeight > 10).length,
    outside: [...document.querySelectorAll(".rm-row")].filter((row) => box(row).left < map.left - 1 || box(row).right > map.right + 1).length,
    brokenImages: [...document.images].filter((image) => !image.complete || !image.naturalWidth).length,
    sidewaysScroll: document.documentElement.scrollWidth - innerWidth,
    membersFirst: box(document.getElementById("members")).top < box(document.getElementById("research-map")).top,
  };
}

async function check(browser, width) {
  const page = await browser.newPage({ viewport: { width, height: 900 } }),
    errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(url);
  await page.waitForSelector(".research-map[data-ready]");
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(200);
  if (screenshots) await page.screenshot({ path: path.join(screenshots, `home-${width}.png`), fullPage: true });
  const result = await page.evaluate(inspect);
  assert.equal(result.stations, result.papers);
  assert.equal(result.bars, result.multi);
  assert.equal(result.summaries, width > 640 ? result.papers : 0);
  assert.equal(result.domains, result.papers);
  assert.deepEqual(result.overlaps, []);
  assert.equal(result.outside, 0);
  assert.equal(result.brokenImages, 0);
  assert.ok(result.sidewaysScroll <= 0, `sideways scroll at ${width}px`);
  assert.ok(result.membersFirst);

  const key = page.locator(".rm-legend button").nth(2),
    dimmed = () => page.locator(".rm-row.rm-off").count();
  await key.click();
  assert.equal(await key.getAttribute("aria-pressed"), "true");
  assert.ok((await dimmed()) > 0);
  await page.evaluate(() => scrollTo(0, document.querySelector(".rm-map").getBoundingClientRect().top + scrollY + 700));
  assert.equal(await page.evaluate(() => Math.round(document.querySelector(".rm-legend").getBoundingClientRect().top)), 0);
  if (screenshots) await page.screenshot({ path: path.join(screenshots, `home-${width}-scrolled.png`) });
  await key.click();
  assert.equal(await dimmed(), 0);
  assert.deepEqual(errors, []);
  await page.close();
  return `${width}px: ${result.papers} papers, ${result.bars} bars`;
}

// The header must not move between pages, and the lists must fit.
async function checkOtherPages(browser, width) {
  const page = await browser.newPage({ viewport: { width, height: 900 } }),
    places = [];
  for (const [route, count] of [
    ["", 0],
    ["blog/", 1],
    ["publications/", 80],
  ]) {
    await page.goto(new URL(route, url).href);
    await page.evaluate(() => document.fonts.ready);
    if (screenshots && route) await page.screenshot({ path: path.join(screenshots, `${route.slice(0, -1)}-${width}.png`) });
    const result = await page.evaluate(() => ({
      place: JSON.stringify([...document.querySelectorAll(".site-header nav a")].map((node) => node.getBoundingClientRect())),
      titles: document.querySelectorAll("h1").length,
      entries: document.querySelectorAll(".site-list li").length,
      sidewaysScroll: document.documentElement.scrollWidth - innerWidth,
    }));
    places.push(result.place);
    assert.equal(result.titles, 1);
    assert.ok(result.entries >= count, `${route} lists ${result.entries} entries`);
    assert.ok(result.sidewaysScroll <= 0, `${route} scrolls sideways at ${width}px`);
  }
  assert.equal(new Set(places).size, 1, `the site links move between pages at ${width}px`);
  await page.close();
  return `${width}px: header and lists on Blog and Publications`;
}

async function checkWithoutScript(browser) {
  const context = await browser.newContext({ javaScriptEnabled: false }),
    page = await context.newPage();
  await page.goto(url);
  assert.ok(await page.locator(".rm-row a").first().isVisible());
  assert.ok(await page.locator(".rm-row .rm-domains").first().isVisible());
  assert.ok(await page.locator(".rm-row .rm-summary").first().isVisible());
  await context.close();
  return "without JavaScript: linked list";
}

(async () => {
  if (screenshots) fs.mkdirSync(screenshots, { recursive: true });
  const channel = process.env.PLAYWRIGHT_CHROMIUM_CHANNEL;
  const browser = await chromium.launch(channel ? { channel } : {});
  try {
    const widths = [1600, 1280, 1024, 728, 390, 340];
    console.log((await Promise.all([
          ...widths.map((width) => check(browser, width)),
          ...[1280, 390].map((width) => checkOtherPages(browser, width)),
          checkWithoutScript(browser),
        ])).join("\n"));
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
