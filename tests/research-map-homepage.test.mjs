import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import map from "../assets/js/research-map.js";

const overview = fs.readFileSync(new URL("../_includes/research_map_overview.liquid", import.meta.url), "utf8");
const items = [...overview.matchAll(/<li class="(rm-year|rm-row[^"]*)"(?:[^>]*data-lanes="([\d ]+)")?/g)].map(([, name, lanes]) =>
  name === "rm-year" ? { year: true } : { lanes: lanes.split(" ").map(Number), multi: lanes.includes(" ") }
);
const papers = (result) => result.positions.filter((position) => "y" in position);

test("the generated list supplies every paper and year heading", () => {
  assert.equal(items.filter((item) => item.year).length, 6);
  assert.equal(items.filter((item) => !item.year).length, 81);
});

test("wide maps keep an even rhythm within each year and alternate sides", () => {
  const { positions, height } = map.layout(items, 1084);
  for (let i = 1; i < items.length; i++) {
    if (items[i].year) continue;
    if (items[i - 1].year) assert.equal(positions[i].side, 1, "each year starts on the right, clear of its heading");
    else {
      assert.equal(positions[i].y - positions[i - 1].y, map.STEP);
      assert.notEqual(positions[i].side, positions[i - 1].side);
    }
  }
  assert.ok(positions.at(-1).y < height);
});

test("two-line entries never touch the next entry on their side", () => {
  for (const width of [660, 684, 899, 964, 1059]) {
    const { positions, inline } = map.layout(items, width);
    assert.equal(inline, false);
    const previous = [null, null];
    items.forEach((item, i) => {
      if (item.year) return;
      const { y, side } = positions[i],
        before = previous[side];
      // A name needs 22px; a domain line under it needs another 16px plus clearance.
      if (before) assert.ok(y - before.y >= (before.multi ? 46 : 40));
      previous[side] = { y, multi: item.multi };
    });
  }
});

test("papers stay in chronological order with room between stations", () => {
  for (const width of [660, 964, 1084]) {
    const ys = papers(map.layout(items, width)).map(({ y }) => y);
    for (let i = 1; i < ys.length; i++) assert.ok(ys[i] - ys[i - 1] >= map.STEP);
  }
});

test("tracks stay inside the network and narrow screens use one column", () => {
  for (const width of [308, 358, 659, 660, 900, 1084]) {
    const m = map.layout(items, width);
    assert.equal(m.two, width >= map.TWO_SIDED);
    for (let lane = 0; lane < 8; lane++) assert.ok(m.x(lane) > m.left && m.x(lane) < m.left + m.network);
    assert.equal(m.positions === null, !m.two);
  }
});
