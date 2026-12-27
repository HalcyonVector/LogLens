(() => {
  const root = document.documentElement;
  try {
    const t = localStorage.getItem("loglens-theme");
    if (t) root.dataset.theme = t;
  } catch {
    // storage can be blocked; the theme then follows the system
  }
  document.querySelector(".theme").addEventListener("click", () => {
    const dark = root.dataset.theme
      ? root.dataset.theme === "dark"
      : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try {
      localStorage.setItem("loglens-theme", root.dataset.theme);
    } catch {
      // storage can be blocked; the theme then follows the system
    }
  });

  // Tooltips: one element, filled with textContent only.
  const tt = document.querySelector(".tt");
  function show(el, x, y) {
    let d;
    try {
      d = JSON.parse(el.dataset.tip);
    } catch {
      return;
    }
    tt.replaceChildren();
    const t = document.createElement("div");
    t.className = "t";
    t.textContent = d.t;
    tt.append(t);
    for (const [k, v] of d.r) {
      const r = document.createElement("div");
      r.className = "r";
      const a = document.createElement("span");
      a.textContent = k;
      const b = document.createElement("b");
      b.textContent = v;
      r.append(a, b);
      tt.append(r);
    }
    tt.hidden = false;
    const w = tt.offsetWidth,
      h = tt.offsetHeight;
    let left = x + 14,
      top = y + 14;
    if (left + w > innerWidth - 8) left = x - w - 14;
    if (top + h > innerHeight - 8) top = y - h - 14;
    tt.style.left = Math.max(8, left) + "px";
    tt.style.top = Math.max(8, top) + "px";
  }
  const hide = () => {
    tt.hidden = true;
  };
  document.addEventListener("pointermove", (e) => {
    const el = e.target.closest("[data-tip]");
    if (el) show(el, e.clientX, e.clientY);
    else hide();
  });
  document.addEventListener("focusin", (e) => {
    const el = e.target.closest("[data-tip]");
    if (!el) return hide();
    const r = el.getBoundingClientRect();
    show(el, r.left + r.width / 2, r.bottom);
  });
  document.addEventListener("scroll", hide, { passive: true });

  // Metric toggle on the leaderboard.
  document.querySelectorAll(".toggle:not(.groups) button").forEach((btn) =>
    btn.addEventListener("click", () => {
      btn.parentElement
        .querySelectorAll("button")
        .forEach((b) => b.setAttribute("aria-selected", b === btn));
      document
        .querySelectorAll(".lb[data-metric]")
        .forEach((l) => (l.hidden = l.dataset.metric !== btn.dataset.show));
    }),
  );

  // Session drill-down.
  const data = JSON.parse(document.getElementById("drill-data").textContent);
  const list = document.querySelector(".drill-list");
  const view = document.querySelector(".drill-view");
  const MODEL = {
    pca: "PCA",
    lightgbm: "LightGBM",
    iforest: "Isolation Forest",
    deeplog_end_tuned_logprob: "LSTM",
  };
  const fmt = (s) =>
    s < 60 ? s + " s" : s < 3600 ? Math.round(s / 60) + " min" : (s / 3600).toFixed(1) + " h";

  function render(s) {
    view.replaceChildren();
    const meta = document.createElement("div");
    meta.className = "meta";
    const add = (label, value) => {
      const sp = document.createElement("span");
      sp.append(label + " ");
      const b = document.createElement("b");
      b.textContent = value;
      sp.append(b);
      meta.append(sp);
    };
    add("Block", s.block_id);
    add("Label", s.label ? "anomalous" : "normal");
    add("Events", String(s.n_events));
    add("Open for", fmt(s.duration_s));
    add("Sessions with this exact sequence", s.sessions_like_this.toLocaleString());
    const badges = document.createElement("div");
    badges.className = "badges";
    for (const [k, v] of Object.entries(MODEL)) {
      const b = document.createElement("span");
      const on = s.flagged_by.includes(k);
      b.className = "badge" + (on ? " on" : "");
      b.textContent = v + (on ? " flags it" : " passes it");
      badges.append(b);
    }
    const tape = document.createElement("div");
    tape.className = "tape";
    s.events.forEach((e, i) => {
      const c = document.createElement("span");
      c.className = "chip" + (i === s.trigger ? " trig" : "");
      c.style.setProperty("--s", Math.min(1, s.surprise[i] / 8).toFixed(3));
      c.textContent = e;
      c.tabIndex = 0;
      c.dataset.tip = JSON.stringify({
        t: e + (i === s.trigger ? "  (fires here)" : ""),
        r: [
          ["Template", data.templates[e] || e],
          ["Surprise (-log p)", s.surprise[i].toFixed(2)],
          ["Position", i + 1 + " of " + s.events.length],
        ],
      });
      tape.append(c);
    });
    const scale = document.createElement("div");
    scale.className = "scale";
    scale.append("Expected");
    scale.append(document.createElement("i"));
    scale.append("Surprising");
    view.append(meta, badges, tape, scale);
  }
  function group(g) {
    document
      .querySelectorAll(".toggle.groups button")
      .forEach((b) => b.setAttribute("aria-selected", b.dataset.group === g));
    list.replaceChildren();
    const items = data.sessions.filter((s) => s.group === g);
    items.forEach((s, i) => {
      const li = document.createElement("li");
      const b = document.createElement("button");
      b.type = "button";
      b.setAttribute("aria-pressed", i === 0);
      b.append(s.block_id.slice(0, 16) + "…");
      const n = document.createElement("span");
      n.textContent = s.n_events + " ev";
      b.append(n);
      b.addEventListener("click", () => {
        list.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
        render(s);
      });
      li.append(b);
      list.append(li);
    });
    if (items.length) render(items[0]);
    else view.textContent = "No sessions in this group.";
  }
  document
    .querySelectorAll(".toggle.groups button")
    .forEach((b) => b.addEventListener("click", () => group(b.dataset.group)));
  group("pca_missed_lstm_caught");
})();
