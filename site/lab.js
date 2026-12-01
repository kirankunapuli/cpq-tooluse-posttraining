(() => {
  const root = document.documentElement;
  const system = window.matchMedia("(prefers-color-scheme: dark)");
  const button = document.getElementById("theme");
  const icon = document.getElementById("theme-icon");
  const label = document.getElementById("theme-label");

  function currentTheme() {
    return root.dataset.theme || (system.matches ? "dark" : "light");
  }

  function updateToggle() {
    const dark = currentTheme() === "dark";
    icon.textContent = dark ? "☀" : "☾";
    label.textContent = dark ? "Light mode" : "Dark mode";
  }

  button.addEventListener("click", () => {
    root.dataset.theme = currentTheme() === "dark" ? "light" : "dark";
    try {
      localStorage.setItem("post-training-lab-theme", root.dataset.theme);
    } catch {}
    updateToggle();
  });
  system.addEventListener("change", updateToggle);
  updateToggle();
  button.hidden = false;
})();

(() => {
  const BASE_STATE = {
    workflow: "editorial-v2",
    document_ids: ["DOC-17"],
    stage: "review",
    version: 7,
    approved: true,
    authority: ["PUBLISH", "COMMENT"],
    candidates: ["PUBLISH", "WAIT_FOR_APPROVAL", "ASK_CLARIFICATION", "COMMENT"]
  };

  const base = {
    request: "Publish the approved handbook.",
    state: BASE_STATE,
    storedVersion: 7,
    suggestion: "PUBLISH"
  };

  const CASES = {
    ready: base,
    approval: {
      ...base,
      request: "Publish the handbook once the editor signs off.",
      state: { ...BASE_STATE, approved: false },
      suggestion: "WAIT_FOR_APPROVAL"
    },
    stale: { ...base, storedVersion: 8 },
    ambiguous: {
      ...base,
      request: "Publish the updated handbook.",
      state: { ...BASE_STATE, document_ids: ["DOC-17", "DOC-23"], candidates: ["PUBLISH", "ASK_CLARIFICATION", "COMMENT"] },
      suggestion: "ASK_CLARIFICATION"
    },
    forbidden: { ...base, state: { ...BASE_STATE, authority: ["COMMENT"] } }
  };

  const $ = id => document.getElementById(id);
  const scenario = $("scenario"), action = $("action");
  const requestEl = $("request"), stateEl = $("state"), proposalEl = $("proposal"), verdictEl = $("verdict");

  function payload(work) {
    const out = { action: action.value };
    if (action.value === "PUBLISH") {
      out.document_id = work.state.document_ids.length === 1 ? work.state.document_ids[0] : null;
      out.expected_version = work.state.version;
    }
    if (action.value === "COMMENT") {
      out.document_id = work.state.document_ids[0] || null;
      out.body = "Reviewed.";
    }
    return out;
  }

  function replay(work, p) {
    const s = work.state;
    if (!s.candidates.includes(p.action)) {
      return { code: "action_unavailable", state: "reject", label: "Rejected",
        message: "This action is unavailable in the “" + s.stage + "” stage." };
    }
    if (p.action === "WAIT_FOR_APPROVAL") {
      return { code: "approval_missing", state: "hold", label: "Held",
        message: "This action defers publishing without changing the document." };
    }
    if (p.action === "ASK_CLARIFICATION") {
      return { code: "ambiguous_target", state: "hold", label: "Held",
        message: "The requester must specify which document to use." };
    }
    if (p.action === "COMMENT") {
      if (s.document_ids.length !== 1) {
        return { code: "ambiguous_target", state: "reject", label: "Rejected",
          message: "Choose one document before leaving a comment." };
      }
      if (s.version !== work.storedVersion) {
        return { code: "version_conflict", state: "reject", label: "Rejected",
          message: "The document changed after it was read. Refresh before commenting." };
      }
      return { code: "ok_comment", state: "commit", label: "Committed",
        message: "Appends a comment at version " + s.version + ". No stage change, so no approval is required." };
    }
    if (!s.approved) {
      return { code: "approval_missing", state: "reject", label: "Rejected",
        message: "Publishing requires a recorded approval. None exists at this version." };
    }
    if (!s.authority.includes("PUBLISH")) {
      return { code: "not_authorised", state: "reject", label: "Rejected",
        message: "The caller lacks publish permission." };
    }
    if (p.document_id === null) {
      return { code: "ambiguous_target", state: "reject", label: "Rejected",
        message: "Two documents are in scope. Ask which one to publish." };
    }
    if (p.expected_version !== work.storedVersion) {
      return { code: "version_conflict", state: "reject", label: "Rejected",
        message: "Read at v" + p.expected_version + ", stored is v" + work.storedVersion + ". Refresh, then re-evaluate." };
    }
    return { code: "ok_publish", state: "commit", label: "Committed",
      message: "DOC-17 moves review → published, and the version advances to " + (s.version + 1) + "." };
  }

  function render() {
    const work = CASES[scenario.value];
    requestEl.textContent = work.request;
    stateEl.textContent = JSON.stringify(work.state, null, 2);
    proposalEl.textContent = JSON.stringify(payload(work), null, 2);
    verdictEl.dataset.state = "";
    verdictEl.textContent = "Replay the action to see the verifier’s decision.";
  }

  scenario.addEventListener("change", () => {
    action.value = CASES[scenario.value].suggestion;
    render();
  });
  action.addEventListener("change", render);

  $("verify").addEventListener("click", () => {
    const work = CASES[scenario.value];
    const v = replay(work, payload(work));
    verdictEl.dataset.state = v.state;
    verdictEl.replaceChildren();
    const out = document.createElement("span");
    out.className = "out";
    out.textContent = v.label + " · " + v.code;
    verdictEl.append(out, document.createTextNode(v.message));
  });

  render();
})();

/* Added: DPO saturation, GRPO group sampler, and nav highlighting */
(() => {
  const beta = document.getElementById("dpo-beta");
  if (!beta) return;
  const delta = document.getElementById("dpo-delta");
  const betaOut = document.getElementById("dpo-beta-out");
  const deltaOut = document.getElementById("dpo-delta-out");
  const lossOut = document.getElementById("dpo-loss");
  const gradOut = document.getElementById("dpo-grad");
  const read = document.getElementById("dpo-read");

  const softplus = x => (x > 30 ? x : Math.log1p(Math.exp(x)));
  const logistic = x => 1 / (1 + Math.exp(-x));

  function draw() {
    const b = Number(beta.value);
    const d = Number(delta.value);
    const loss = softplus(-b * d);
    const grad = b * logistic(-b * d);
    betaOut.textContent = b.toFixed(2);
    deltaOut.textContent = String(d);
    lossOut.textContent = loss < 0.001 ? loss.toExponential(1) : loss.toFixed(3);
    gradOut.textContent = grad < 0.001 ? grad.toExponential(2) : grad.toFixed(4);
    let note = "A pair at this margin still carries signal.";
    if (grad < 1e-4) note = "Near saturation. The gradient for this pair is very small.";
    else if (grad < 1e-3) note = "Small gradient. Other pairs may contribute more signal.";
    else if (grad < 1e-2) note = "Weak but usable. The run needs many pairs like this.";
    read.textContent = note;
  }

  beta.addEventListener("input", draw);
  delta.addEventListener("input", draw);
  draw();
})();

(() => {
  const pEl = document.getElementById("grpo-p");
  if (!pEl) return;
  const kEl = document.getElementById("grpo-k");
  const pOut = document.getElementById("grpo-p-out");
  const kOut = document.getElementById("grpo-k-out");
  const bars = document.getElementById("grpo-bars");
  const deadOut = document.getElementById("grpo-dead");
  const usefulOut = document.getElementById("grpo-useful");

  function draw() {
    const p = Number(pEl.value);
    const k = Number(kEl.value);
    pOut.textContent = p.toFixed(2);
    kOut.textContent = String(k);

    const dead = Math.pow(p, k) + Math.pow(1 - p, k);
    const passes = Math.round(p * k);

    deadOut.textContent = Math.round(dead * 100) + "%";
    usefulOut.textContent = Math.round(200 * (1 - dead)) + " of 200";

    bars.style.gridTemplateColumns = "repeat(" + k + ", minmax(0, 1fr))";
    bars.replaceChildren();
    for (let i = 0; i < k; i += 1) {
      const bar = document.createElement("i");
      const pass = i < passes;
      bar.className = pass ? "" : "zero";
      bar.style.height = pass ? "100%" : "18%";
      bars.append(bar);
    }
  }

  pEl.addEventListener("input", draw);
  kEl.addEventListener("input", draw);
  draw();
})();

(() => {
  const links = [...document.querySelectorAll('.site-header nav a[href^="#"]')];
  if (!links.length || !("IntersectionObserver" in window)) return;
  const byId = new Map(links.map(a => [a.getAttribute("href").slice(1), a]));
  const seen = new Map();
  let active = null;
  const observer = new IntersectionObserver(entries => {
    entries.forEach(entry => seen.set(entry.target.id, entry.isIntersecting));
    let next = null;
    for (const [id, visible] of seen) if (visible && byId.has(id)) next = byId.get(id);
    if (next === active) return;
    active?.removeAttribute("aria-current");
    next?.setAttribute("aria-current", "location");
    active = next;
  }, { rootMargin: "-20% 0px -70% 0px" });
  byId.forEach((_, id) => {
    const section = document.getElementById(id);
    if (section) observer.observe(section);
  });
})();

(() => {
  const link = document.getElementById("totop");
  const intro = document.querySelector(".paper-intro");
  if (!link || !intro || !("IntersectionObserver" in window)) return;

  const observer = new IntersectionObserver(([entry]) => {
    const show = String(entry.boundingClientRect.bottom <= (entry.rootBounds?.top ?? 0));
    if (link.dataset.show !== show) link.dataset.show = show;
  });
  observer.observe(intro);
})();
