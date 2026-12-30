/* Homepage research map: places the linked paper list around one straight track per domain. */
(function () {
  "use strict";
  const STEP = 20; // vertical rhythm: one paper every 20px, alternating sides
  const TWO_SIDED = 660;

  /* Pure geometry for the two-sided map. Items are years ({ year: true }) or papers ({ lanes, multi }), newest first. */
  function layout(items, width) {
    const two = width >= TWO_SIDED,
      wide = width >= 900,
      inline = width >= 1060; // room for domain names beside the paper name
    const gap = wide ? 17 : two ? 15 : 11,
      pad = two ? 10 : 5,
      air = wide ? 22 : two ? 20 : 16,
      network = gap * 7 + pad * 2,
      left = two ? (width - network) / 2 : 0;
    const metrics = { two, wide, inline, network, air, left, x: (lane) => left + pad + lane * gap };
    if (!two) return { ...metrics, positions: null, height: null };
    const free = [0, 0]; // first row each side can use after a two-line entry
    let y = 16,
      side = 0,
      started = false;
    const positions = items.map((item) => {
      if (item.year) {
        if (started) y += 38;
        started = true;
        side = 0;
        return { top: y - (wide ? 17 : 24) };
      }
      side = 1 - side;
      y = Math.max(y, free[side]);
      free[side] = y + (item.multi && !inline ? 47 : 0);
      const position = { y, side };
      y += STEP;
      return position;
    });
    return { ...metrics, positions, height: y + 10 };
  }

  if (typeof module !== "undefined" && module.exports) module.exports = { layout, STEP, TWO_SIDED };
  const root = typeof document !== "undefined" && document.querySelector(".research-map");
  if (!root) return;

  const NS = "http://www.w3.org/2000/svg",
    YEAR = 31557600000;
  const vector = (tag, attributes = {}) => {
    const node = document.createElementNS(NS, tag);
    Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));
    return node;
  };
  const map = root.querySelector(".rm-map"),
    list = root.querySelector(".rm-rows"),
    legend = root.querySelector(".rm-legend"),
    keys = [...legend.querySelectorAll("button")],
    colors = keys.map((key) => key.dataset.color);
  const items = [...list.children].map((node) => {
    if (node.classList.contains("rm-year")) return { node, year: true };
    const lanes = node.dataset.lanes.split(" ").map(Number);
    return { node, lanes, multi: lanes.length > 1, led: node.classList.contains("rm-led"), date: Date.parse(node.dataset.date) };
  });
  const papers = items.filter((item) => !item.year);
  const network = vector("svg", { "aria-hidden": "true", class: "rm-network" });
  map.prepend(network);

  let focus = null;
  function paint(lanes = focus === null ? null : [focus]) {
    for (const mark of network.querySelectorAll("[data-lanes]"))
      mark.classList.toggle("rm-off", Boolean(lanes) && !mark.dataset.lanes.split(" ").some((lane) => lanes.includes(Number(lane))));
    for (const paper of papers) paper.node.classList.toggle("rm-off", focus !== null && !paper.lanes.includes(focus));
  }

  function draw() {
    const width = map.clientWidth,
      m = layout(items, width);
    map.classList.toggle("rm-two", m.two);
    map.classList.toggle("rm-inline", m.inline);
    map.style.setProperty("--rm-net", `${m.network + (m.two ? 0 : m.air)}px`);
    items.forEach((item, i) => {
      item.node.removeAttribute("style");
      item.node.classList.remove("rm-left");
      item.side = 1;
      if (!m.two) return;
      const { top, y, side } = m.positions[i];
      if (item.year) {
        item.node.style.top = `${top}px`;
        return;
      }
      Object.assign(item, { y, side });
      item.node.style.top = `${y - 11}px`;
      item.node.style[side ? "left" : "right"] = `${(width + m.network) / 2 + m.air}px`;
      item.node.classList.toggle("rm-left", !side);
    });
    list.style.height = m.two ? `${m.height}px` : "";
    if (!m.two) for (const paper of papers) paper.y = paper.node.offsetTop + 11;

    const height = list.offsetHeight;
    Object.entries({ width, height, viewBox: `0 0 ${width} ${height}` }).forEach(([name, value]) => network.setAttribute(name, value));
    const leaders = vector("g"),
      tracks = vector("g", { "stroke-linecap": "round", "stroke-width": m.wide ? 2.5 : 2.2 }),
      stations = vector("g");
    for (const { lanes, side, y, led } of papers) {
      const lane = side ? lanes[lanes.length - 1] : lanes[0],
        end = m.two ? (side ? m.left + m.network + m.air - 9 : m.left - m.air + 9) : m.network + m.air - 8;
      leaders.append(
        vector("line", { x1: m.x(lane), x2: end, y1: y, y2: y, stroke: colors[lane], "stroke-opacity": led ? 0.42 : 0.22, "data-lanes": lanes.join(" ") })
      );
    }
    colors.forEach((color, lane) => {
      const stops = papers.filter((paper) => paper.lanes.includes(lane)),
        track = vector("g", { "data-lanes": lane, stroke: color });
      stops.slice(1).forEach((stop, i) => {
        const quiet = stops[i].date - stop.date > 2 * YEAR; // a long pause in a domain
        track.append(
          vector("line", {
            x1: m.x(lane),
            x2: m.x(lane),
            y1: stops[i].y,
            y2: stop.y,
            ...(quiet ? { "stroke-width": 1, "stroke-opacity": 0.35 } : {}),
          })
        );
      });
      tracks.append(track);
    });
    for (const { lanes, y, multi, led } of papers) {
      const station = vector("g", { "data-lanes": lanes.join(" "), class: "rm-station" });
      if (multi) {
        const r = m.wide ? 7 : 6.4,
          first = m.x(lanes[0]),
          last = m.x(lanes[lanes.length - 1]);
        station.append(
          vector("rect", { class: led ? "rm-bar rm-bar-led" : "rm-bar", x: first - r, y: y - r, width: last - first + 2 * r, height: 2 * r, rx: r })
        );
        for (const lane of lanes) station.append(vector("circle", { cx: m.x(lane), cy: y, r: led ? 3.6 : 3, fill: colors[lane] }));
      } else station.append(vector("circle", { class: "rm-stop", cx: m.x(lanes[0]), cy: y, r: led ? 5.2 : 4, fill: colors[lanes[0]] }));
      stations.append(station);
    }
    network.replaceChildren(leaders, tracks, stations);
    paint();
    root.dataset.ready = "true";
  }

  keys.forEach((key, lane) =>
    key.addEventListener("click", () => {
      focus = focus === lane ? null : lane;
      keys.forEach((other, i) => other.setAttribute("aria-pressed", String(i === focus)));
      legend.classList.toggle("rm-filtering", focus !== null);
      paint();
    })
  );
  const highlight = (event) => {
    const row = event.target.closest(".rm-row");
    if (row && focus === null) paint(papers.find((paper) => paper.node === row).lanes);
  };
  const clear = () => paint();
  list.addEventListener("pointerover", highlight);
  list.addEventListener("pointerleave", clear);
  list.addEventListener("focusin", highlight);
  list.addEventListener("focusout", clear);

  let drawn = 0;
  const observer = new ResizeObserver(() => {
    if (map.clientWidth && map.clientWidth !== drawn) {
      drawn = map.clientWidth;
      draw();
    }
  });
  observer.observe(map);
  document.fonts?.ready.then(draw);
})();
