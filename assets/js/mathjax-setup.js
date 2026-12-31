window.MathJax = {
  tex: {
    tags: "ams",
    inlineMath: [
      ["$", "$"],
      ["\\(", "\\)"],
    ],
    macros: {
      fwd: ["\\overset{\\scriptscriptstyle\\rightharpoonup}{#1}", 1],
      bwd: ["\\overset{\\scriptscriptstyle\\leftharpoondown}{#1}", 1],
      ...window.EquationNotes.macros,
    },
  },
  startup: {
    pageReady: () =>
      MathJax.startup
        .defaultPageReady()
        .then(() => document.fonts.ready)
        .then(window.EquationNotes.start),
  },
  options: {
    renderActions: {
      addCss: [
        200,
        function (doc) {
          const style = document.createElement("style");
          style.innerHTML = `
          .mjx-container {
            color: inherit;
          }
        `;
          document.head.appendChild(style);
        },
        "",
      ],
    },
  },
};
