import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import map from "../assets/js/research-map.js";

const overview = fs.readFileSync(new URL("../_includes/research_map_overview.liquid", import.meta.url), "utf8");
const items = [...overview.matchAll(/<li class="(rm-year|rm-row[^"]*)"(?:[^>]*data-lanes="([\d ]+)")?/g)].map(([, name, lanes]) =>
  name === "rm-year" ? { year: true } : { lanes: lanes.split(" ").map(Number), height: 61 }
);
// Entry heights as the browser might measure them: one to four lines under a name.
const uneven = items.map((item, i) => (item.year ? item : { ...item, height: 42 + 19 * ((i * 7) % 4) }));
const papers = (result) => result.positions.filter((position) => "y" in position);

test("the generated list supplies every paper and year heading", () => {
  assert.equal(items.filter((item) => item.year).length, 6);
  assert.equal(items.filter((item) => !item.year).length, 88);
});

test("every paper carries its one-sentence summary and domain names", () => {
  assert.equal([...overview.matchAll(/<p class="rm-summary">[^<]{40,}\.<\/p>/g)].length, 88);
  assert.equal([...overview.matchAll(/<div class="rm-domains"><b /g)].length, 88);
});

test("entries of the usual two lines keep an even rhythm and alternate sides", () => {
  const { positions } = map.layout(items, 1084);
  for (let i = 1; i < items.length; i++) {
    if (items[i].year) continue;
    if (items[i - 1].year) assert.equal(positions[i].side, 1, "each year starts on the right, clear of its heading");
    else {
      assert.ok(Math.abs(positions[i].y - positions[i - 1].y - map.STEP) <= 2);
      assert.notEqual(positions[i].side, positions[i - 1].side);
    }
  }
});

test("entries of any height stay clear of the next entry on their side", () => {
  for (const width of [860, 964, 1084]) {
    const { positions, height } = map.layout(uneven, width),
      ends = [-Infinity, -Infinity];
    uneven.forEach((item, i) => {
      if (item.year) {
        // Headings sit on the left, below the last entry there.
        assert.ok(positions[i].top >= ends[0]);
        return;
      }
      const { y, side } = positions[i];
      assert.ok(y - 11 >= ends[side] + map.CLEAR);
      ends[side] = y - 11 + item.height;
    });
    assert.ok(Math.max(...ends) <= height);
  }
});

test("papers stay in chronological order with room between stations", () => {
  for (const list of [items, uneven]) {
    const ys = papers(map.layout(list, 1084)).map(({ y }) => y);
    for (let i = 1; i < ys.length; i++) assert.ok(ys[i] - ys[i - 1] >= map.STEP);
  }
});

test("tracks stay inside the network and narrow screens use one column", () => {
  for (const width of [308, 358, 684, 859, 860, 1084]) {
    const m = map.layout(items, width);
    assert.equal(m.two, width >= map.TWO_SIDED);
    for (let lane = 0; lane < 8; lane++) assert.ok(m.x(lane) > m.left && m.x(lane) < m.left + m.network);
    assert.equal(m.positions === null, !m.two);
  }
});
