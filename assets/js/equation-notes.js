// Annotated display equations, in the style of the LaTeX package annotate-equations.
//
//   \note{purple}{f(x,t)\,dt}{drift}   shade a term and point a label at it
//   \noteup{purple}{a}{numerator}     the same, with the label above (for numerators)
//   \shade{teal}{g(x,t)\,dw}           shade a term without a label
//
// MathJax typesets the terms and the labels. This script then places the labels around
// the equation and draws the shading and the arrows. Colors are in _sass/_equations.scss.
window.EquationNotes = (() => {
  const SVG = "http://www.w3.org/2000/svg";
  const PAD = 4; // shading around a term
  const GAP = 14; // shortest arrow
  const ROW = 24; // height of one row of labels, unless a label is taller
  const INSET = 6; // from the arrow to the text of its label

  const macros = {
    note: ["{\\,\\class{eqn-note eqn-#1}{\\class{eqn-term}{#2}\\class{eqn-label}{\\textsf{#3}}}\\,}", 3],
    noteup: ["{\\,\\class{eqn-note eqn-#1 eqn-up}{\\class{eqn-term}{#2}\\class{eqn-label}{\\textsf{#3}}}\\,}", 3],
    shade: ["{\\,\\class{eqn-note eqn-#1}{#2}\\,}", 2],
  };

  // Choose a side (left or right of the arrow) and a row for every label, so that no label
  // covers another label or an arrow. Prefer labels that fit, then few rows, then the right.
  const arrange = (labels, min, max) => {
    const n = labels.length;
    let best = null;
    for (let mask = 0; mask < 1 << n; mask++) {
      const left = labels.map((_, k) => Boolean((mask >> k) & 1));
      const spans = labels.map((l, k) => (left[k] ? [l.x - l.width, l.x] : [l.x, l.x + l.width]));
      const row = Array(n).fill(0);
      let settled = false;
      for (let pass = 0; !settled && pass <= n * n; pass++) {
        settled = true;
        for (let a = 0; a < n; a++) {
          for (let b = 0; b < n; b++) {
            if (a === b) continue;
            const arrowCrosses = labels[a].x > spans[b][0] - 4 && labels[a].x < spans[b][1] + 4;
            const overlap = spans[a][0] < spans[b][1] + 8 && spans[b][0] < spans[a][1] + 8;
            if (arrowCrosses && row[a] >= row[b]) {
              row[b] = row[a] + 1;
              settled = false;
            } else if (a < b && overlap && row[a] === row[b]) {
              row[b]++;
              settled = false;
            }
          }
        }
      }
      if (!settled) continue;
      const outside = spans.reduce((sum, [a, b]) => sum + Math.max(0, min - a) + Math.max(0, b - max), 0);
      const cost = 100 * outside + 50 * Math.max(...row) + 10 * row.reduce((a, b) => a + b, 0) + left.filter(Boolean).length;
      if (!best || cost < best.cost) best = { cost, left, spans, row };
    }
    return best;
  };

  const draw = (container) => {
    // MathJax also keeps a hidden MathML copy for screen readers. Measure the visible one.
    const math = container.querySelector("mjx-math");
    const notes = math ? [...math.querySelectorAll(".eqn-note")] : [];
    if (!notes.length) return;
    container.classList.add("eqn-annotated");
    let svg = math.querySelector(":scope > .eqn-marks");
    if (!svg) {
      svg = document.createElementNS(SVG, "svg");
      svg.setAttribute("class", "eqn-marks");
      math.prepend(svg);
    }
    svg.replaceChildren();
    container.style.paddingLeft = "";
    container.style.paddingTop = "";
    container.style.paddingBottom = "";
    math.querySelectorAll(".eqn-label").forEach((label) => (label.style.transform = "none"));

    const origin = math.getBoundingClientRect();
    if (!origin.width) return; // inside a closed <details>; drawn when it opens
    const outer = container.getBoundingClientRect();
    const box = (element) => {
      const r = element.getBoundingClientRect();
      return { left: r.left - origin.left, right: r.right - origin.left, top: r.top - origin.top, bottom: r.bottom - origin.top };
    };
    const add = (tag, note, attributes) => {
      const mark = document.createElementNS(SVG, tag);
      mark.setAttribute(
        "class",
        `${[...note.classList].find((c) => /^eqn-(?!note|up)/.test(c))} eqn-${tag === "rect" ? "fill" : tag === "path" ? "line" : "tip"}`
      );
      Object.entries(attributes).forEach(([key, value]) => mark.setAttribute(key, value));
      svg.append(mark);
    };

    // Labels sit just above or below the line of the equation that holds their term.
    const lines = new Map();
    notes.forEach((note) => {
      const line = note.closest("mjx-mtr") || math;
      const label = note.querySelector(".eqn-label");
      const item = { note, label, ...box(note.querySelector(".eqn-term") || note) };
      item.x = (item.left + item.right) / 2;
      const size = label && label.getBoundingClientRect();
      item.width = size ? size.width + 2 * INSET : 0;
      item.height = size ? size.height : 0;
      lines.set(line, [...(lines.get(line) || []), item]);
      add("rect", note, {
        x: item.left - PAD,
        y: item.top - PAD,
        width: item.right - item.left + 2 * PAD,
        height: item.bottom - item.top + 2 * PAD,
        rx: 2,
      });
    });

    const min = Math.min(0, outer.left - origin.left + container.scrollLeft);
    const max = Math.max(origin.width, min + container.clientWidth);
    let highest = 0;
    let lowest = 0;
    let leftmost = 0;
    const place = (line, items, up) => {
      const labels = items.filter((item) => item.label && item.note.classList.contains("eqn-up") === up);
      const plan = labels.length && arrange(labels, min, max);
      if (!plan) return;
      // Stay clear of the shading and of any other symbol that the labels pass. MathJax builds tall
      // brackets and roots around an oversized hidden piece (mjx-ext), so measure the whole instead.
      const from = Math.min(...plan.spans.map(([start]) => start));
      const to = Math.max(...plan.spans.map(([, end]) => end));
      const passed = [...line.querySelectorAll("mjx-c, mjx-line, mjx-stretchy-v")]
        .filter((symbol) => !symbol.closest(".eqn-label, mjx-ext"))
        .map(box)
        .filter((symbol) => symbol.right > from && symbol.left < to);
      const height = Math.max(...labels.map((item) => item.height));
      const row = Math.max(ROW, height + 8);
      const edge = up
        ? Math.min(...items.map((item) => item.top - PAD), ...passed.map((symbol) => symbol.top))
        : Math.max(...items.map((item) => item.bottom + PAD), ...passed.map((symbol) => symbol.bottom));
      const first = up ? edge - GAP : edge + Math.max(GAP + 18, height + 10);
      labels.forEach((item, k) => {
        const y = first + (up ? -1 : 1) * plan.row[k] * row;
        const tip = up ? item.top - PAD - 1 : item.bottom + PAD + 1;
        const away = up ? -1 : 1; // from the term to its label
        const [start, end] = plan.spans[k];
        add("path", item.note, { d: `M${plan.left[k] ? start : end} ${y}H${item.x}V${tip + 3 * away}` });
        add("polygon", item.note, { points: `${item.x - 2.6},${tip + 5 * away} ${item.x},${tip} ${item.x + 2.6},${tip + 5 * away}` });
        const now = box(item.label);
        item.label.style.transform = `translate(${start + INSET - now.left}px, ${y - 3 - now.bottom}px)`;
        highest = Math.min(highest, y - 6 - item.height);
        lowest = Math.max(lowest, y + 3);
        leftmost = Math.min(leftmost, start);
      });
    };
    lines.forEach((items, line) => {
      place(line, items, true);
      place(line, items, false);
    });

    // Make room for the labels, because the container clips what sticks out.
    const above = outer.top - (origin.top + highest);
    const below = origin.top + lowest - outer.bottom;
    const left = outer.left - container.scrollLeft - (origin.left + leftmost);
    const padding = getComputedStyle(container);
    if (left > 0) container.style.paddingLeft = `${left}px`;
    if (above > 0) container.style.paddingTop = `${parseFloat(padding.paddingTop) + above}px`;
    if (below > 0) container.style.paddingBottom = `${parseFloat(padding.paddingBottom) + below}px`;
  };

  const start = () => {
    const width = new WeakMap();
    // Redraw when the column changes width or a closed section opens.
    const observer = new ResizeObserver((entries) =>
      entries.forEach(({ target }) => {
        if (width.get(target) === target.offsetWidth) return;
        width.set(target, target.offsetWidth);
        draw(target);
      })
    );
    document.querySelectorAll('mjx-container[display="true"]').forEach((container) => {
      if (!container.querySelector("mjx-math .eqn-note")) return;
      draw(container);
      observer.observe(container);
    });
  };

  return { macros, start };
})();
