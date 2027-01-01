/* Spanloom | browser plate reader. All geometry is local and in source order. */
(() => {
  "use strict";
  const cat = window.SpanloomCatalog;
  if (!cat || !Array.isArray(cat.specimens)) return;
  const slate = new Map(cat.specimens.map((r) => [r.name, r]));
  const names = Array.from(slate.keys());
  const plates = (window.SpanloomPlates = Object.create(null));
  const pending = new Map();
  const linkRoot = "https://github.com/HyunsikParker/spanloom/releases/download/v1.0.0/";
  const $ = (id) => document.getElementById(id);
  const select = $("specimen");
  const page = document.querySelector(".viewer");
  const plot = $("profile");
  const probe = $("probe");
  const modeKeys = ["flat", "scan", "edge"];
  const fmt = (s, entries) => s.replace(/{([a-z_]+)}/g, (_, k) => entries[k]);
  const count = (n) => n.toLocaleString("en-US");
  const size = (bytes) =>
    bytes < 1000000 ? Math.ceil(bytes / 1000) + " kB" : (bytes / 1000000).toFixed(1) + " MB";
  const length = (n) => (n === 0 ? "0" : n < 0.001 ? "<0.001" : n.toFixed(3));
  const element = (tag, content, className) => {
    const o = document.createElement(tag);
    if (content !== undefined) o.textContent = content;
    if (className) o.className = className;
    return o;
  };
  const vector = (name, props, body) => {
    const o = document.createElementNS("http://www.w3.org/2000/svg", name);
    Object.entries(props).forEach(([k, v]) => o.setAttribute(k, v));
    if (body !== undefined) o.textContent = body;
    return o;
  };
  function parameters() {
    const u = new URL(location.href);
    const scroll = u.searchParams.get("scroll"),
      mode = u.searchParams.get("view");
    const choice = u.searchParams.get("step"),
      pos = u.searchParams.get("at");
    return {
      name: slate.has(scroll) ? scroll : "PHerc0332",
      mode: modeKeys.includes(mode) ? mode : "scan",
      rank: ["0", "1", "2"].includes(choice) ? Number(choice) : 1,
      pos: /^(?:[0-9]{1,2}|100)$/.test(pos) ? Number(pos) : 50,
    };
  }
  let state = parameters();
  let current = null,
    serial = 0,
    expanded = false;
  // Keep the plot responsive while a key is held or the slider is moving.
  let urlTimer = null;
  function queueState() {
    clearTimeout(urlTimer);
    urlTimer = setTimeout(() => remember(), 120);
  }
  function remember(push = false, anchor) {
    clearTimeout(urlTimer);
    urlTimer = null;
    const u = new URL(location.href);
    u.search = "";
    u.searchParams.set("scroll", state.name);
    if (state.mode !== "scan") u.searchParams.set("view", state.mode);
    if (state.rank !== 1) u.searchParams.set("step", state.rank);
    if (state.pos !== 50) u.searchParams.set("at", state.pos);
    if (anchor) u.hash = anchor;
    if (u.href === location.href) return;
    try {
      history[push ? "pushState" : "replaceState"](null, "", u);
    } catch {
      /* The page still works on file systems that reject history changes. */
    }
  }
  function loadPlate(name) {
    if (!slate.has(name)) return Promise.reject(new Error("Unknown specimen"));
    if (plates[name]) return Promise.resolve(plates[name]);
    if (pending.has(name)) return pending.get(name);
    const request = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      const fail = () => {
        script.remove();
        reject(new Error("Missing plate"));
      };
      script.onload = () => {
        const p = plates[name];
        if (
          p &&
          p.patch === slate.get(name).example.patch &&
          p.scroll === name &&
          p.examples.length === 3 &&
          p.lines.length
        ) {
          script.remove();
          resolve(p);
        } else {
          delete plates[name];
          fail();
        }
      };
      script.onerror = fail;
      script.src = "./plates/" + encodeURIComponent(name) + ".js";
      document.head.append(script);
    }).finally(() => pending.delete(name));
    pending.set(name, request);
    return request;
  }

  function project(p, mode) {
    // The first pair is flat UV. The other three numbers give an orthonormal
    // local coordinate frame in voxels. Use orthographic projection throughout.
    const yaw = mode === "edge" ? 0 : -0.28;
    const tilt = mode === "edge" ? Math.PI / 2 : 0.86;
    const ca = Math.cos(yaw),
      sa = Math.sin(yaw),
      ct = Math.cos(tilt),
      st = Math.sin(tilt);
    const xy = [];
    for (let i = 0; i < p.length; i += 5) {
      if (mode === "flat") xy.push([p[i] / 100, p[i + 1] / 100]);
      else
        xy.push([
          (p[i + 2] * ca - p[i + 3] * sa) / 100,
          ((p[i + 2] * sa + p[i + 3] * ca) * ct - p[i + 4] * st) / 100,
        ]);
    }
    return xy;
  }

  function drawSpatial() {
    if (!current) return;
    const svg = $("spatial"),
      outer = $("stage");
    const w = outer.clientWidth,
      h = outer.clientHeight;
    if (!w || !h) return;
    const unit = state.mode === "flat" ? 1 : current.pitch_um;
    const mesh = current.mesh.map((a) => project(a, state.mode));
    const lines = current.lines.map((a) => project(a.path, state.mode));
    const step = current.examples[state.rank],
      marker = project(step.mark, state.mode);
    let x0 = Infinity,
      x1 = -Infinity,
      y0 = Infinity,
      y1 = -Infinity;
    for (const item of [...mesh, ...lines])
      for (const [x, y] of item) {
        x0 = Math.min(x0, x);
        y0 = Math.min(y0, y);
        x1 = Math.max(x1, x);
        y1 = Math.max(y1, y);
      }
    const inset = w < 421 ? 18 : 28;
    const zoom = Math.min(
      (w - inset * 2) / Math.max(x1 - x0, 0.01),
      (h - 54) / Math.max(y1 - y0, 0.01),
    );
    const xy = ([x, y]) => [
      w / 2 + (x - (x0 + x1) / 2) * zoom,
      h / 2 - 6 + (y - (y0 + y1) / 2) * zoom,
    ];
    const path = (points) =>
      "M" +
      points
        .map((pair) =>
          xy(pair)
            .map((x) => x.toFixed(2))
            .join(","),
        )
        .join("L");
    const illustration = document.createDocumentFragment();
    const title = vector(
      "title",
      { id: "plate-title" },
      fmt("A patch of {name}", { name: current.scroll }),
    );
    const draw = (points, stroke, width, alpha = 1) =>
      vector("path", {
        d: path(points),
        fill: "none",
        stroke,
        "stroke-width": width,
        "stroke-linecap": "round",
        "stroke-linejoin": "round",
        "stroke-opacity": alpha,
        "vector-effect": "non-scaling-stroke",
      });
    illustration.append(title);
    const surface = vector("g", { "aria-hidden": "true" });
    mesh.forEach((points) =>
      surface.append(
        draw(
          points,
          "#93bfb4",
          state.mode === "edge" ? 0.66 : 0.8,
          state.mode === "edge" ? 0.45 : 0.68,
        ),
      ),
    );
    illustration.append(surface);
    const traces = vector("g", { "aria-hidden": "true" });
    const sw = w < 480 ? 2.05 : 2.7;
    lines.forEach((points) => traces.append(draw(points, "#0d302e", sw + 2.3, 0.9)));
    lines.forEach((points) => traces.append(draw(points, "#ffab67", sw)));
    illustration.append(traces);
    const a = xy(marker[0]),
      b = xy(marker[marker.length - 1]);
    const cx = 0.5 * (a[0] + b[0]),
      cy = 0.5 * (a[1] + b[1]);
    const radius = Math.max(10, Math.hypot(b[0] - a[0], b[1] - a[1]) * 0.5 + 6);
    illustration.append(
      draw(marker, "#ffffef", sw + 1),
      vector("circle", {
        cx,
        cy,
        r: radius,
        fill: "none",
        stroke: "#0d302e",
        "stroke-width": 4,
      }),
      vector("circle", {
        cx,
        cy,
        r: radius,
        fill: "none",
        stroke: "#fffbea",
        "stroke-width": 1.6,
      }),
    );
    // Only an in-plane projected scale bar. No inferred thickness or depth.
    const limit = (w * 0.2 * unit) / zoom;
    const power = 10 ** Math.floor(Math.log10(limit));
    const span = ([5, 2, 1].find((d) => d * power <= limit) || 1) * power;
    const px = (zoom * span) / unit;
    const label =
      state.mode === "flat" ? span + " px" : span >= 1000 ? span / 1000 + " mm" : span + " µm";
    const left = w < 421 ? 15 : 26,
      bas = h - 15;
    illustration.append(
      vector("path", {
        d:
          "M" +
          left +
          " " +
          bas +
          "h" +
          px +
          "M" +
          left +
          " " +
          (bas - 3) +
          "v6M" +
          (left + px) +
          " " +
          (bas - 3) +
          "v6",
        "stroke-width": 1.2,
        stroke: "#dcecdf",
        fill: "none",
      }),
      vector(
        "text",
        {
          x: left + px + 9,
          y: bas + 4,
          fill: "#e2eddf",
          "font-size": 11,
          "font-family": "monospace",
        },
        label,
      ),
    );
    svg.setAttribute("viewBox", "0 0 " + w + " " + h);
    svg.replaceChildren(illustration);
  }

  function profile() {
    if (!current) return;
    const snap = current.examples[state.rank],
      data = snap.profile;
    const w = plot.clientWidth,
      h = plot.clientHeight;
    if (!w || !h) return;
    const x0 = 56,
      x1 = w - 15,
      top = 19,
      base = h - 31;
    const maximum = Math.max(...data),
      factor = 10 ** Math.floor(Math.log10(Math.max(0.000001, maximum)));
    const bound = (Math.ceil((maximum / factor) * 2) * factor) / 2 || 0.01;
    const X = (i) => x0 + ((x1 - x0) * i) / 100;
    const Y = (d) => base - ((base - top) * d) / bound;
    const parts = document.createDocumentFragment();
    const label = (x, y, text, anchor = "middle", hue = "#415d55") =>
      vector(
        "text",
        {
          x,
          y,
          "text-anchor": anchor,
          fill: hue,
          "font-family": "monospace",
          "font-size": 11,
        },
        text,
      );
    const rule = (x, y, x2, y2, stroke = "#ced3c6", width = 1) =>
      vector("line", {
        x1: x,
        y1: y,
        x2,
        y2,
        stroke,
        "stroke-width": width,
        "shape-rendering": "crispEdges",
      });
    for (let i = 0; i <= 4; i++) {
      const v = (bound * i) / 4,
        y = Y(v);
      parts.append(rule(x0, y, x1, y, i === 0 ? "#51736e" : "#c8d1c7"));
      const value = i === 0 ? "0" : String(Number(v.toPrecision(3)));
      parts.append(label(x0 - 9, y + 4, value, "end"));
    }
    for (let i = 0; i <= 100; i += w < 440 ? 50 : 25) {
      parts.append(
        rule(X(i), base, X(i), base + 5, "#637b76"),
        label(X(i), base + 21, i + "%", i === 100 ? "end" : i === 0 ? "start" : "middle"),
      );
    }
    parts.append(label(9, 14, "µm", "start"));
    const path = "M" + data.map((d, i) => X(i).toFixed(2) + "," + Y(d).toFixed(2)).join("L");
    parts.append(
      vector("path", {
        d: path + "L" + x1 + "," + base + "H" + x0 + "Z",
        fill: "#d27549",
        "fill-opacity": 0.12,
      }),
      vector("path", {
        d: path,
        fill: "none",
        stroke: "#a43919",
        "stroke-width": 2.3,
        "stroke-linejoin": "round",
        "vector-effect": "non-scaling-stroke",
      }),
    );
    const q = state.pos,
      limit = X(q),
      level = Y(data[q]);
    const stem = rule(limit, top, limit, base, "#923919");
    stem.setAttribute("stroke-dasharray", "3 4");
    parts.append(
      stem,
      vector("circle", {
        cx: limit,
        cy: level,
        r: 5,
        fill: "#a43919",
        stroke: "#f8f6ee",
        "stroke-width": 2,
      }),
    );
    const text = fmt("At {p}%", { p: q }) + " · " + length(data[q]) + " µm";
    probe.value = q;
    probe.setAttribute("aria-valuetext", text);
    $("read-value").textContent = text;
    plot.setAttribute("viewBox", "0 0 " + w + " " + h);
    plot.setAttribute(
      "aria-label",
      fmt(
        "At the midpoint of this step, the straight line misses the surface position by {value} micrometers. The largest distance sampled on this step is {max} micrometers.",
        { value: length(snap.miss_um), max: length(maximum) },
      ),
    );
    plot.replaceChildren(parts);
  }

  function selectStep() {
    if (!current) return;
    const ex = current.examples[state.rank];
    const [, i, k] = ex.key.split("/");
    $("step-id").textContent = fmt("Fiber {id} · span {span} · step {step} (source indices)", {
      id: i,
      span: k,
      step: ex.edge,
    });
    $("explanation").textContent = fmt(
      "The two marked points sit {length} µm apart in the scan. The traced path crosses {faces} triangles between them.",
      { length: ex.line_um.toFixed(2), faces: ex.faces },
    );
    $("plate-desc").textContent = fmt(
      current.lines.length === 1
        ? "One continuous run from {patch}. The ring marks the step shown in the distance plot."
        : "{runs} continuous runs from {patch}. The ring marks the step shown in the distance plot.",
      { runs: current.lines.length, patch: current.patch },
    );
    document
      .querySelectorAll("[data-rank]")
      .forEach((button) =>
        button.setAttribute("aria-pressed", String(Number(button.dataset.rank) === state.rank)),
      );
    document
      .querySelectorAll("[data-mode]")
      .forEach((button) =>
        button.setAttribute("aria-pressed", String(button.dataset.mode === state.mode)),
      );
    drawSpatial();
    profile();
  }

  async function show() {
    const request = ++serial;
    const record = slate.get(state.name);
    select.value = record.name;
    page.setAttribute("aria-busy", "true");
    $("status").textContent = "Loading the selected patch…";
    $("status").hidden = false;
    $("retry").hidden = true;
    $("get-example").href = "./points/" + record.example.name;
    $("sample-size").textContent = fmt("{points} points · VC3D JSON · {size} ZIP", {
      points: record.example.points,
      size: size(record.example.bytes),
    });
    $("patch").textContent = record.example.patch;
    $("resolution").textContent = fmt("Level {level} · {pitch} µm per voxel", {
      level: record.level,
      pitch: record.voxel_um,
    });
    $("step").hidden = true;
    current = null;
    $("spatial").replaceChildren();
    try {
      const data = await loadPlate(record.name);
      if (serial !== request) return;
      current = data;
      $("status").hidden = true;
      $("step").hidden = false;
      selectStep();
      page.setAttribute("aria-busy", "false");
    } catch {
      if (serial !== request) return;
      current = null;
      page.setAttribute("aria-busy", "false");
      $("status").hidden = false;
      $("status").textContent =
        "The patch could not be loaded. Try another scroll or open the source repository.";
      $("retry").hidden = false;
      $("step").hidden = true;
    }
  }

  function choose(name, fromTable = false) {
    if (urlTimer !== null) remember();
    state.name = name;
    state.rank = 1;
    state.pos = 50;
    remember(true, fromTable ? "viewer" : undefined);
    show();
    if (fromTable) {
      select.focus({ preventScroll: true });
      $("viewer").scrollIntoView({ block: "start" });
    }
  }

  function downloads() {
    const filter = $("query").value.toLowerCase().trim();
    const matches = cat.specimens.filter((r) => r.name.toLowerCase().includes(filter));
    const frag = document.createDocumentFragment();
    const max = expanded ? matches.length : 8;
    for (const r of matches.slice(0, max)) {
      const tr = element("tr");
      const th = element("th");
      th.scope = "row";
      const button = element("button", r.name);
      button.type = "button";
      button.setAttribute("aria-label", fmt("View {name}", { name: r.name }));
      const icon = element("span", "↖");
      icon.setAttribute("aria-hidden", "true");
      button.append(icon);
      button.addEventListener("click", () => choose(r.name, true));
      th.append(button);
      tr.append(th);
      [r.surface_count, r.fibers, r.runs].forEach((field) =>
        tr.append(element("td", count(field), "wide")),
      );
      const zip = (entry, href, text, local) => {
        const td = element("td");
        const a = element("a", size(entry.bytes));
        a.href = href;
        if (local) a.download = entry.name;
        a.setAttribute("aria-label", fmt(text, { name: r.name }) + " · " + size(entry.bytes));
        const arrow = element("span", "↓");
        arrow.setAttribute("aria-hidden", "true");
        a.append(arrow);
        td.append(a);
        tr.append(td);
      };
      zip(r.zip, linkRoot + r.zip.name, "Full library for {name}", false);
      zip(r.example, "./points/" + r.example.name, "Sample points for {name}", true);
      frag.append(tr);
    }
    $("specimens").tBodies[0].replaceChildren(frag);
    $("not-found").hidden = matches.length !== 0;
    $("match").textContent = fmt("{n} of 36 scrolls", { n: matches.length });
    $("show-all").hidden = matches.length <= 8;
    $("show-all").setAttribute("aria-expanded", String(expanded));
    $("show-all").textContent = expanded
      ? "Show fewer"
      : fmt("Show all {n} scrolls", { n: matches.length });
  }

  names.forEach((name) => select.add(new Option(name, name)));
  select.addEventListener("change", (event) => choose(event.target.value));
  $("prev").addEventListener("click", () =>
    choose(names[(names.indexOf(state.name) + names.length - 1) % names.length]),
  );
  $("next").addEventListener("click", () =>
    choose(names[(names.indexOf(state.name) + 1) % names.length]),
  );
  $("retry").addEventListener("click", show);
  document.querySelectorAll("[data-mode]").forEach((button) =>
    button.addEventListener("click", () => {
      state.mode = button.dataset.mode;
      queueState();
      selectStep();
    }),
  );
  document.querySelectorAll("[data-rank]").forEach((button) =>
    button.addEventListener("click", () => {
      state.rank = Number(button.dataset.rank);
      state.pos = 50;
      queueState();
      selectStep();
    }),
  );
  probe.addEventListener("input", () => {
    state.pos = Number(probe.value);
    queueState();
    profile();
  });
  $("reset").addEventListener("click", () => {
    state.pos = 50;
    remember();
    profile();
    probe.focus();
  });
  $("query").addEventListener("input", () => {
    expanded = false;
    downloads();
  });
  $("show-all").addEventListener("click", () => {
    expanded = !expanded;
    downloads();
    if (!expanded) $("library").scrollIntoView({ block: "start" });
  });
  window.addEventListener("popstate", () => {
    clearTimeout(urlTimer);
    urlTimer = null;
    const next = parameters();
    const newPlate = next.name !== state.name;
    state = next;
    if (newPlate) show();
    else selectStep();
  });
  let frame;
  function resize() {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      drawSpatial();
      profile();
    });
  }
  if (window.ResizeObserver) {
    const listener = new ResizeObserver(resize);
    listener.observe($("stage"));
    listener.observe(plot);
  } else window.addEventListener("resize", resize);

  document.body.classList.remove("no-js");
  downloads();
  show();
})();
