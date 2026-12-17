/* MyLLM dashboard - dependency-free single page app. */
"use strict";

const S = { token: null, timers: [], chat: { model: "", messages: [] } };
try { S.token = localStorage.getItem("myllm_token"); } catch (_) { /* storage unavailable */ }

// ------------------------------------------------------------------ helpers
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const view = () => $("#view");

function store(key, value) {
  try { value === null ? localStorage.removeItem(key) : localStorage.setItem(key, value); } catch (_) { /* ignore */ }
}

class ApiError extends Error {}

async function api(path, opts = {}) {
  const headers = { Authorization: `Bearer ${S.token}`, ...(opts.headers || {}) };
  let body = opts.body;
  if (body && !(body instanceof FormData) && typeof body !== "string") {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(body);
  }
  const res = await fetch(path, { method: opts.method || (body ? "POST" : "GET"), headers, body });
  if (res.status === 401) { logout(); throw new ApiError("Session expired - sign in again"); }
  if (opts.raw) {
    if (!res.ok) throw new ApiError(await errorText(res));
    return res;
  }
  if (res.status === 204) return null;
  const text = await res.text();
  let data = text;
  try { data = text ? JSON.parse(text) : null; } catch (_) { /* plain text */ }
  if (!res.ok) throw new ApiError(detailOf(data) || `HTTP ${res.status}`);
  return data;
}

function detailOf(data) {
  if (!data) return "";
  if (typeof data === "string") return data;
  if (data.error) return data.error.message || String(data.error);
  if (Array.isArray(data.detail)) return data.detail.map((d) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("\n");
  return data.detail || "";
}

async function errorText(res) {
  const text = await res.text();
  try { return detailOf(JSON.parse(text)) || `HTTP ${res.status}`; } catch (_) { return text || `HTTP ${res.status}`; }
}

let toastTimer;
function toast(message, bad = false) {
  const el = $("#toast");
  el.textContent = message;
  el.className = "toast" + (bad ? " bad" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), bad ? 7000 : 3500);
}

async function guard(fn, okMessage) {
  try {
    const result = await fn();
    if (okMessage) toast(okMessage);
    return result;
  } catch (err) {
    toast(err.message || String(err), true);
    return undefined;
  }
}

function every(ms, fn) { S.timers.push(setInterval(fn, ms)); }
function clearTimers() { S.timers.forEach(clearInterval); S.timers = []; }

// Every navigation bumps S.gen. A page that finishes loading after the user moved on must not draw over the new
// page, so each page takes a guard at its start and calls it after every await: it throws STALE once outdated.
const STALE = Symbol("stale-page");
S.gen = 0;
function pageGuard() {
  const gen = S.gen;
  return () => { if (gen !== S.gen) throw STALE; };
}
function poll(ms, render) {
  every(ms, async () => {
    try { if (!(await render())) clearTimers(); } catch (err) { if (err !== STALE) clearTimers(); }
  });
}

const fmt = {
  num: (n) => (n == null ? "–" : Number(n).toLocaleString()),
  pct: (n) => (n == null ? "–" : `${(n * 100).toFixed(1)}%`),
  dec: (n, d = 3) => (n == null ? "–" : Number(n).toFixed(d)),
  bytes: (b) => {
    if (!b && b !== 0) return "–";
    const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0;
    while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
    return `${b.toFixed(i ? 1 : 0)} ${u[i]}`;
  },
  ago: (iso) => {
    if (!iso) return "–";
    const s = (Date.now() - new Date(iso).getTime()) / 1000;
    if (s < 60) return "just now";
    if (s < 3600) return `${Math.floor(s / 60)}m ago`;
    if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
    return new Date(iso).toLocaleDateString();
  },
  dur: (sec) => {
    if (sec == null) return "–";
    sec = Math.round(sec);
    if (sec < 60) return `${sec}s`;
    if (sec < 3600) return `${Math.floor(sec / 60)}m ${sec % 60}s`;
    return `${Math.floor(sec / 3600)}h ${Math.floor((sec % 3600) / 60)}m`;
  },
};

const badge = (text, cls = "") => `<span class="badge ${esc(cls || text)}">${esc(text)}</span>`;
const progressBar = (p) => `<div class="progress"><div style="width:${Math.round((p || 0) * 100)}%"></div></div>`;
const empty = (text) => `<div class="empty">${text}</div>`;
const pageHead = (title, sub = "", actions = "") =>
  `<div class="page-head"><div><h1>${title}</h1>${sub ? `<p class="muted">${sub}</p>` : ""}</div><div class="row">${actions}</div></div>`;

function formData(form) {
  const out = {};
  for (const el of form.elements) {
    if (!el.name || el.disabled) continue;
    if (el.type === "checkbox") out[el.name] = el.checked;
    else if (el.type === "number") { if (el.value !== "") out[el.name] = Number(el.value); }
    else if (el.type === "file") continue;
    else if (el.multiple) out[el.name] = Array.from(el.selectedOptions).map((o) => o.value);
    else out[el.name] = el.value;
  }
  return out;
}

function parseJSONField(text, label) {
  if (!text || !text.trim()) return {};
  try { return JSON.parse(text); } catch (_) { throw new ApiError(`${label} must be valid JSON`); }
}

function download(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement("a"), { href: url, download: filename });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

function uploadWithProgress(url, form, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.setRequestHeader("Authorization", `Bearer ${S.token}`);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => {
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch (_) { data = xhr.responseText; }
      xhr.status < 300 ? resolve(data) : reject(new ApiError(detailOf(data) || `HTTP ${xhr.status}`));
    };
    xhr.onerror = () => reject(new ApiError("Upload failed"));
    xhr.send(form);
  });
}

async function modelCatalog() {
  const [models, ollama, services] = await Promise.all([
    api("/api/models?include_versions=true"),
    api("/api/backends/ollama/models").catch(() => []),
    api("/api/services").catch(() => []),
  ]);
  return { models, ollama, services };
}

// backends a version can use: the built-in ones, then each inference service (vLLM, SGLang, ...)
const BUILTIN_BACKENDS = [["ollama", "ollama"], ["hf", "hf (transformers)"], ["echo", "echo (test)"]];
function backendOptions(services, selected = "ollama") {
  const all = [...BUILTIN_BACKENDS, ...services.map((s) => [s.name, `${s.name} (${s.detected_kind || s.kind} service)`])];
  return all.map(([value, label]) => `<option value="${esc(value)}" ${value === selected ? "selected" : ""}>${esc(label)}</option>`).join("");
}
// model names to suggest for a backend: Ollama's installed models, or what a service serves
function refSuggestions(backend, ollama, services) {
  if (backend === "ollama") return ollama.map((o) => o.name);
  if (backend === "hf") return HF_SUGGESTIONS;
  return services.find((s) => s.name === backend)?.models || [];
}
// inference services that take a fine-tune as a LoRA adapter, loaded at runtime (vLLM, SGLang)
const loraTargets = (services) => services.filter((s) => s.supports_lora).map((s) =>
  `<option value="${esc(s.name)}">${esc(s.name)} (LoRA adapter on ${esc(s.detected_kind)})</option>`).join("");
function wireRefList(form, ollama, services) {
  const fill = () => {
    const list = form.querySelector("datalist");
    if (list) list.innerHTML = refSuggestions(form.backend.value, ollama, services).map((i) => `<option value="${esc(i)}">`).join("");
  };
  form.backend.addEventListener("change", fill);
  fill();
}

function specOptions({ models, ollama, services = [] }, { selected = "", includeRaw = true, versions = true } = {}) {
  let html = "";
  if (models.length) {
    html += `<optgroup label="Your models">`;
    for (const m of models) {
      if (!m.versions.length) continue;
      html += `<option value="${esc(m.name)}" ${selected === m.name ? "selected" : ""}>${esc(m.name)} (prod v${m.prod_number ?? "?"})</option>`;
      if (versions) {
        for (const v of m.versions) {
          const spec = `${m.name}@${v.number}`;
          html += `<option value="${esc(spec)}" ${selected === spec ? "selected" : ""}>&nbsp;&nbsp;${esc(spec)} · ${esc(v.backend)}</option>`;
        }
      }
    }
    html += `</optgroup>`;
  }
  if (includeRaw && ollama.length) {
    html += `<optgroup label="Ollama base models">`;
    for (const o of ollama) {
      const spec = `ollama:${o.name}`;
      html += `<option value="${esc(spec)}" ${selected === spec ? "selected" : ""}>${esc(spec)}</option>`;
    }
    html += `</optgroup>`;
  }
  for (const s of includeRaw ? services : []) {
    if (!s.models?.length) continue;
    html += `<optgroup label="${esc(s.name)} · ${esc(s.detected_kind || s.kind)} service">`;
    for (const id of s.models) {
      const spec = `${s.name}:${id}`;
      html += `<option value="${esc(spec)}" ${selected === spec ? "selected" : ""}>${esc(spec)}</option>`;
    }
    html += `</optgroup>`;
  }
  return html;
}

const HF_SUGGESTIONS = [
  "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct",
  "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B",
  "meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-3B-Instruct", "meta-llama/Llama-3.1-8B-Instruct",
  "google/gemma-2-2b-it", "google/gemma-3-1b-it", "mistralai/Mistral-7B-Instruct-v0.3",
  "microsoft/Phi-3.5-mini-instruct", "HuggingFaceTB/SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct",
];
const OLLAMA_SUGGESTIONS = ["qwen2.5:0.5b", "qwen2.5:3b", "qwen2.5:7b", "qwen3:1.7b", "qwen3:4b", "llama3.2:1b", "llama3.2:3b",
  "llama3.1:8b", "gemma3:1b", "gemma3:4b", "mistral:7b", "phi3.5", "nomic-embed-text"];
const datalist = (id, items) => `<datalist id="${id}">${items.map((i) => `<option value="${esc(i)}">`).join("")}</datalist>`;

// ------------------------------------------------------------------ auth + router
function logout() {
  S.token = null; store("myllm_token", null);
  $("#shell").classList.add("hidden"); $("#login").classList.remove("hidden");
}

async function login(token) {
  S.token = token;
  await api("/api/status");
  store("myllm_token", token);
  $("#login").classList.add("hidden"); $("#shell").classList.remove("hidden");
  route();
}

const routes = {};
function route() {
  clearTimers();
  S.gen += 1;
  const hash = location.hash.replace(/^#\/?/, "") || "overview";
  const [pathPart, query] = hash.split("?");
  const [name, param] = pathPart.split("/");
  const params = new URLSearchParams(query || "");
  $$("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.route === name ||
    (name === "jobs" && a.dataset.route === "training")));
  const handler = routes[name] || routes.overview;
  view().innerHTML = `<div class="muted">Loading…</div>`;
  Promise.resolve(handler(param, params)).catch((err) => {
    if (err === STALE) return;
    view().innerHTML = `<div class="card error">${esc(err.message || err)}</div>`;
  });
}

// ------------------------------------------------------------------ overview
routes.overview = async () => {
  const live = pageGuard();
  const [status, usage, ollama] = await Promise.all([
    api("/api/status"), api("/api/usage?days=14"), api("/api/backends/ollama/models").catch(() => []),
  ]);
  live();
  const c = status.counts;
  const t = status.training || {};
  const gpu = (t.gpus || []).map((g) => `${esc(g.name)} (${g.memory_gb} GB)`).join(", ");
  const steps = [
    [ollama.length > 0, `Download a base model in <a href="#/base-models">Base models</a> (e.g. <code>qwen2.5:3b</code>).`],
    [c.models > 0, `Create <a href="#/models">your own model</a>: pick a base, give it a name and a system prompt.`],
    [usage.totals.requests > 0, `Talk to it in the <a href="#/playground">Playground</a> and rate answers 👍 / 👎.`],
    [c.api_keys > 0, `Create an <a href="#/keys">API key</a> and call it from any OpenAI-compatible app.`],
    [c.datasets > 0, `Turn feedback or your own data into a <a href="#/datasets">dataset</a>.`],
    [c.versions > c.models, `<a href="#/training">Fine-tune</a> a new version, <a href="#/evals">evaluate</a> it and promote the winner.`],
  ];
  const maxDay = Math.max(1, ...usage.by_day.map((d) => d.requests));
  // after a restore / move: what MyLLM fixed by itself, and what it could not
  const m = status.maintenance || {}, rs = m.ollama_resync || {};
  const restored = [
    m.repaired_paths ? `${m.repaired_paths} stored path(s) moved to this data folder` : "",
    rs.running ? "checking Ollama for missing models…" : "",
    rs.reimported?.length ? `re-imported into Ollama: ${rs.reimported.map(esc).join(", ")}` : "",
    rs.pulled?.length ? `downloaded again: ${rs.pulled.map(esc).join(", ")}` : "",
    rs.skipped ? esc(rs.skipped) : "",
  ].filter(Boolean);
  const failedRestore = (rs.failed || []).map((f) => `${esc(f.ref)}: ${esc(f.error)}`);
  view().innerHTML = `
    ${pageHead("Overview", `MyLLM ${esc(status.version)} · data in <code>${esc(status.data_dir)}</code> · ${status.disk_free_gb} GB free`)}
    ${restored.length || failedRestore.length ? `<div class="card" style="margin-bottom:16px"><h2>Restore check</h2>
      ${restored.map((x) => `<div class="small">✅ ${x}</div>`).join("")}
      ${failedRestore.map((x) => `<div class="small error">⚠️ ${x}</div>`).join("")}
      ${failedRestore.length ? `<button class="btn small" id="resync" style="margin-top:8px">Try again</button>` : ""}</div>` : ""}
    <div class="grid cols-4">
      ${[["Models", c.models], ["Versions", c.versions], ["Requests (24h)", c.requests_24h], ["Active jobs", c.jobs_active]]
        .map(([l, v]) => `<div class="card stat"><div class="label">${l}</div><div class="value">${fmt.num(v)}</div></div>`).join("")}
    </div>
    <div class="grid cols-2" style="margin-top:16px">
      <div class="card">
        <h2>Backends</h2>
        <table>${Object.entries(status.backends).map(([name, b]) => `
          <tr><td><span class="dot ${b.ok ? "ok" : "bad"}"></span><b>${esc(name)}</b></td><td class="muted">${esc(b.detail)}</td></tr>`).join("")}
          <tr><td><span class="dot ${t.can_train ? "ok" : "bad"}"></span><b>training</b></td>
            <td class="muted">${t.can_train ? `ready · ${gpu || (t.mps ? "Apple GPU (MPS)" : "CPU only - tiny models only")}`
              : `not installed here - use a <a href="#/training">remote bundle</a> on a free/rented GPU`}</td></tr>
        </table>
      </div>
      <div class="card">
        <h2>Get started</h2>
        <ol class="steps">${steps.map(([done, text]) => `<li class="${done ? "done" : ""}">${text}</li>`).join("")}</ol>
      </div>
    </div>
    <div class="card" style="margin-top:16px">
      <div class="row"><h2>Requests, last 14 days</h2><span class="spacer"></span>
        <span class="muted small">${fmt.num(usage.totals.requests)} requests · ${fmt.num(usage.totals.prompt_tokens + usage.totals.completion_tokens)} tokens · ${fmt.num(Math.round(usage.totals.avg_latency_ms))} ms avg</span></div>
      ${usage.by_day.length ? `<div class="bars">${usage.by_day.map((d) =>
        `<div style="height:${(d.requests / maxDay) * 100}%" data-tip="${esc(d.day)}: ${d.requests}"></div>`).join("")}</div>`
        : empty("No traffic yet.")}
    </div>`;
  const resync = $("#resync");
  if (resync) resync.onclick = async () => {
    resync.disabled = true; resync.textContent = "Working…";
    await guard(() => api("/api/maintenance/resync-ollama", { method: "POST" }), "Done");
    route();
  };
};

// ------------------------------------------------------------------ playground
routes.playground = async (_param, params) => {
  const live = pageGuard();
  const catalog = await modelCatalog();
  live();
  const preset = params.get("model");
  if (preset) S.chat.model = preset;
  const options = specOptions(catalog, { selected: S.chat.model }) +
    `<optgroup label="Development"><option value="echo:test" ${S.chat.model === "echo:test" ? "selected" : ""}>echo:test (repeats you)</option></optgroup>`;
  view().innerHTML = `
    ${pageHead("Playground", "Chat with any model or version. Rate answers to build training data.")}
    <div class="chat-layout">
      <div class="card chat">
        <div class="messages" id="messages"></div>
        <div class="attachments" id="pg-attachments"></div>
        <form class="composer" id="composer">
          <label class="btn" title="Attach images (for vision models such as Gemma 4)">📎<input type="file" id="pg-image" accept="image/*" multiple hidden></label>
          <textarea id="prompt" placeholder="Message… (Enter to send, Shift+Enter for a new line)" rows="1"></textarea>
          <button class="btn primary" id="send">Send</button>
        </form>
      </div>
      <div class="card stack">
        <div><label>Model</label><select id="pg-model">${options}</select></div>
        <div><label>Extra system prompt <span class="hint">(added to the version's own)</span></label><textarea id="pg-system" rows="3"></textarea></div>
        <div class="grid cols-2">
          <div><label>Temperature</label><input id="pg-temp" type="number" step="0.1" min="0" max="2" placeholder="default"></div>
          <div><label>Max tokens</label><input id="pg-max" type="number" min="1" placeholder="default"></div>
        </div>
        <div><label>Reasoning <span class="hint">(Qwen3.x, Gemma 4…)</span></label><select id="pg-think">
          <option value="">model default</option><option value="on">on - think first, slower</option>
          <option value="off">off - answer directly</option></select></div>
        <label class="check"><input type="checkbox" id="pg-capture" checked> Save chats for feedback</label>
        <button class="btn" id="pg-clear" type="button">New chat</button>
        <p class="muted small">Address versions as <code>name@3</code>; plain <code>name</code> uses the production version.</p>
      </div>
    </div>`;
  if (!S.chat.model) S.chat.model = $("#pg-model").value;
  $("#pg-model").onchange = (e) => { S.chat.model = e.target.value; };
  $("#pg-clear").onclick = () => { S.chat.messages = []; renderChat(); };
  const promptEl = $("#prompt");
  promptEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#composer").requestSubmit(); }
  });
  $("#composer").onsubmit = (e) => { e.preventDefault(); sendChat(); };
  $("#pg-image").onchange = async (e) => {
    for (const file of e.target.files) {
      const url = await guard(() => imageDataUrl(file));
      if (url) S.chat.pending.push(url);
    }
    e.target.value = "";
    renderAttachments();
  };
  renderAttachments();
  renderChat();
};

S.chat.pending = [];  // images attached to the next message (data: URLs)

function renderAttachments() {
  const box = $("#pg-attachments");
  if (!box) return;
  box.innerHTML = S.chat.pending.map((u, i) =>
    `<div class="att"><img class="thumb" src="${esc(u)}" alt="attached image"><button type="button" data-unattach="${i}" title="Remove">×</button></div>`).join("");
  $$("[data-unattach]", box).forEach((b) => b.onclick = () => { S.chat.pending.splice(Number(b.dataset.unattach), 1); renderAttachments(); });
}

/** Read an image file as a data: URL; big photos are scaled down (vision models downscale them anyway). */
function imageDataUrl(file, maxSide = 1536) {
  return new Promise((resolve, reject) => {
    if (!file.type.startsWith("image/")) { reject(new ApiError(`${file.name} is not an image`)); return; }
    const reader = new FileReader();
    reader.onerror = () => reject(new ApiError(`Cannot read ${file.name}`));
    reader.onload = () => {
      const img = new Image();
      img.onerror = () => reject(new ApiError(`${file.name} is not a readable image`));
      img.onload = () => {
        const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
        if (scale === 1 && file.size < 2 * 1024 * 1024) { resolve(reader.result); return; }
        const canvas = Object.assign(document.createElement("canvas"),
          { width: Math.round(img.width * scale), height: Math.round(img.height * scale) });
        canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
        resolve(canvas.toDataURL("image/jpeg", 0.9));
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  });
}

/** A chat message as the API expects it: text plus image parts when there are images. */
function apiMessage(m) {
  if (!m.images?.length) return { role: m.role, content: m.content };
  return { role: m.role, content: [{ type: "text", text: m.content },
    ...m.images.map((url) => ({ type: "image_url", image_url: { url } }))] };
}

function renderChat() {
  const box = $("#messages");
  if (!box) return;
  if (!S.chat.messages.length) {
    box.innerHTML = empty("Say hi 👋");
    return;
  }
  box.innerHTML = S.chat.messages.map((m, i) => {
    if (m.role === "user") return `<div class="msg user">${(m.images || []).map((u) => `<img class="thumb" src="${esc(u)}" alt="image">`).join("")}
        ${m.content ? `<div class="bubble">${esc(m.content)}</div>` : ""}</div>`;
    const meta = m.interactionId ? `
        <button data-rate="1" data-i="${i}" class="${m.rating === 1 ? "on" : ""}" title="Good answer">👍</button>
        <button data-rate="-1" data-i="${i}" class="${m.rating === -1 ? "on" : ""}" title="Bad answer">👎</button>
        <button data-fix="${i}" title="Write the ideal answer">✎ correct</button>` : "";
    const editing = m.editing ? `
        <textarea data-correction="${i}" rows="4" style="margin-top:6px">${esc(m.correction || m.content)}</textarea>
        <div class="row" style="margin-top:6px"><button class="btn small primary" data-save="${i}">Save correction</button></div>` : "";
    const thinking = m.reasoning ? `<details class="thinking"${m.content ? "" : " open"}>
        <summary>Thinking${m.content ? "" : "…"}</summary><div>${esc(m.reasoning)}</div></details>` : "";
    return `<div class="msg assistant">${thinking}<div class="bubble">${esc(m.content) || '<span class="muted">…</span>'}</div>
        ${m.correction && !m.editing ? `<div class="small muted">Corrected: ${esc(m.correction)}</div>` : ""}
        <div class="meta">${esc(m.label || "")} ${meta}</div>${editing}</div>`;
  }).join("");
  box.scrollTop = box.scrollHeight;
  $$("[data-rate]", box).forEach((b) => b.onclick = async () => {
    const m = S.chat.messages[b.dataset.i];
    const rating = Number(b.dataset.rate) === m.rating ? null : Number(b.dataset.rate);
    await guard(() => api(`/api/interactions/${m.interactionId}`, { method: "PATCH", body: { rating } }));
    m.rating = rating; renderChat();
  });
  $$("[data-fix]", box).forEach((b) => b.onclick = () => { S.chat.messages[b.dataset.fix].editing = true; renderChat(); });
  $$("[data-save]", box).forEach((b) => b.onclick = async () => {
    const m = S.chat.messages[b.dataset.save];
    const correction = $(`[data-correction="${b.dataset.save}"]`, box).value;
    await guard(() => api(`/api/interactions/${m.interactionId}`, { method: "PATCH", body: { correction } }), "Correction saved");
    Object.assign(m, { correction, editing: false }); renderChat();
  });
}

async function sendChat() {
  const promptEl = $("#prompt");
  const text = promptEl.value.trim();
  if ((!text && !S.chat.pending.length) || S.chat.busy) return;
  promptEl.value = "";
  S.chat.messages.push({ role: "user", content: text, images: S.chat.pending.splice(0) });
  renderAttachments();
  const reply = { role: "assistant", content: "" };
  S.chat.messages.push(reply);
  renderChat();
  S.chat.busy = true; $("#send").disabled = true;
  const history = S.chat.messages.filter((m) => m !== reply).map(apiMessage);
  const system = $("#pg-system").value.trim();
  const body = { model: S.chat.model, messages: system ? [{ role: "system", content: system }, ...history] : history, stream: true };
  const temp = $("#pg-temp").value, max = $("#pg-max").value, think = $("#pg-think").value;
  if (temp !== "") body.temperature = Number(temp);
  if (max !== "") body.max_tokens = Number(max);
  if (think) body.think = think === "on";
  try {
    const res = await api("/v1/chat/completions", {
      body, raw: true,
      headers: { "X-MyLLM-Capture": $("#pg-capture").checked ? "1" : "0", "X-MyLLM-Source": "playground" },
    });
    reply.interactionId = res.headers.get("X-MyLLM-Interaction-Id");
    reply.label = res.headers.get("X-MyLLM-Model-Version");
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buffer.indexOf("\n\n")) >= 0) {
        const event = buffer.slice(0, idx); buffer = buffer.slice(idx + 2);
        const data = event.replace(/^data: ?/, "");
        if (data === "[DONE]") continue;
        const chunk = JSON.parse(data);
        if (chunk.error) throw new ApiError(chunk.error.message);
        const d = chunk.choices?.[0]?.delta || {};
        if (d.reasoning_content) {
          const first = !reply.reasoning;
          reply.reasoning = (reply.reasoning || "") + d.reasoning_content;
          if (first) renderChat();
          const blocks = $$(".msg.assistant .thinking div");
          if (blocks.length) blocks[blocks.length - 1].textContent = reply.reasoning;
        }
        if (d.content) {
          const first = !reply.content;
          reply.content += d.content;
          if (first && reply.reasoning) renderChat();  // collapse the thinking box once the answer starts
          const bubbles = $$(".msg.assistant .bubble");
          if (bubbles.length) bubbles[bubbles.length - 1].textContent = reply.content;
        }
      }
    }
  } catch (err) {
    reply.content = reply.content || `⚠️ ${err.message}`;
    toast(err.message, true);
  } finally {
    S.chat.busy = false;
    const send = $("#send"); if (send) send.disabled = false;
    renderChat();
  }
}

// ------------------------------------------------------------------ models
routes.models = async (param) => {
  if (param) return modelDetail(Number(param));
  const live = pageGuard();
  const [models, ollama, services] = await Promise.all([api("/api/models"), api("/api/backends/ollama/models").catch(() => []),
    api("/api/services").catch(() => [])]);
  live();
  view().innerHTML = `
    ${pageHead("Models", "Your models. Each has numbered versions; the <b>prod</b> version answers requests that use just the name.")}
    <div class="card">
      ${models.length ? `<div class="table-wrap"><table>
        <tr><th>Name</th><th>Production</th><th class="num">Versions</th><th>Description</th><th>Updated</th></tr>
        ${models.map((m) => `<tr>
          <td><a href="#/models/${m.id}"><b>${esc(m.name)}</b></a>${m.capture ? ` ${badge("capturing", "running")}` : ""}</td>
          <td>${m.prod_number ? badge(`v${m.prod_number}`, "prod") : '<span class="muted">–</span>'}</td>
          <td class="num">${m.version_count}</td><td class="muted">${esc(m.description)}</td><td class="muted">${fmt.ago(m.updated_at)}</td>
        </tr>`).join("")}</table></div>` : empty("No models yet - create your first one below.")}
    </div>
    <div class="card">
      <h2>Create a model</h2>
      <form id="new-model" class="form-grid">
        <div><label>Name <span class="hint">(used in API calls)</span></label><input name="name" placeholder="my-assistant" required pattern="[a-z0-9][a-z0-9._\\-]*"></div>
        <div><label>Backend</label><select name="backend">${backendOptions(services)}</select></div>
        <div><label>Base model</label><input name="ref" list="ref-list" placeholder="${esc(ollama[0]?.name || "qwen2.5:3b")}" required>
          ${datalist("ref-list", ollama.map((o) => o.name))}</div>
        <div><label>Temperature</label><input name="temperature" type="number" step="0.1" min="0" max="2" placeholder="0.7"></div>
        <div class="wide"><label>Description</label><input name="description" placeholder="What is this model for?"></div>
        <div class="wide"><label>System prompt <span class="hint">(personality, rules, knowledge)</span></label>
          <textarea name="system_prompt" rows="4" placeholder="You are a helpful assistant for …"></textarea></div>
        <label class="check wide"><input type="checkbox" name="capture"> Save every API conversation for review (feedback loop)</label>
        <div class="wide row"><button class="btn primary">Create model</button>
          ${ollama.length ? "" : `<span class="muted small">Tip: download a base model first in <a href="#/base-models">Base models</a>.</span>`}</div>
      </form>
    </div>`;
  wireRefList($("#new-model"), ollama, services);
  $("#new-model").onsubmit = async (e) => {
    e.preventDefault();
    const f = formData(e.target);
    const params = f.temperature !== undefined ? { temperature: f.temperature } : {};
    const model = await guard(() => api("/api/models", { body: {
      name: f.name, description: f.description, capture: f.capture,
      initial_version: { backend: f.backend, ref: f.ref, system_prompt: f.system_prompt, params, notes: "Initial version" },
    } }), "Model created");
    if (model) location.hash = `#/models/${model.id}`;
  };
};

async function modelDetail(id) {
  const live = pageGuard();
  const [model, jobs, services, ollama] = await Promise.all([api(`/api/models/${id}`), api(`/api/jobs?model_id=${id}&limit=20`),
    api("/api/services").catch(() => []), api("/api/backends/ollama/models").catch(() => [])]);
  live();
  const prod = model.versions.find((v) => v.id === model.prod_version_id) || model.versions[0];
  const origin = location.origin;
  const describeSource = (s) => {
    if (!s || !s.type) return "";
    if (s.type === "fine-tune") {
      const loss = s.metrics?.final_loss != null ? ` · loss ${fmt.dec(s.metrics.final_loss)}` : "";
      return `fine-tune of <code>${esc(s.base_model)}</code> on “${esc(s.dataset)}” (<a href="#/jobs/${s.job_id}">job ${s.job_id}</a>)${loss}`;
    }
    if (s.type === "import") return `imported from ${esc(s.file)}${s.base_model ? ` (base ${esc(s.base_model)})` : ""}`;
    return esc(s.type);
  };
  view().innerHTML = `
    ${pageHead(esc(model.name), esc(model.description) || "No description",
      `<a class="btn" href="#/playground?model=${encodeURIComponent(model.name)}">Chat</a>
       <a class="btn" href="#/training?model=${model.id}">Fine-tune</a>
       <button class="btn danger" id="del-model">Delete</button>`)}
    <div class="card">
      <h2>Versions</h2>
      ${model.versions.length ? `<div class="table-wrap"><table>
        <tr><th>Version</th><th>Serves from</th><th>Origin</th><th>System prompt</th><th>Created</th><th></th></tr>
        ${model.versions.map((v) => `<tr>
          <td><b>v${v.number}</b> ${v.id === model.prod_version_id ? badge("prod") : ""}</td>
          <td><code>${esc(v.backend)}:${esc(v.ref.length > 48 ? "…" + v.ref.slice(-46) : v.ref)}</code>
            ${Object.keys(v.params || {}).length ? `<div class="small muted">${esc(JSON.stringify(v.params))}</div>` : ""}</td>
          <td class="small">${describeSource(v.source)}${v.notes ? `<div class="muted">${esc(v.notes)}</div>` : ""}</td>
          <td class="small muted">${esc((v.system_prompt || "").slice(0, 90))}${(v.system_prompt || "").length > 90 ? "…" : ""}</td>
          <td class="muted small">${fmt.ago(v.created_at)}</td>
          <td><div class="row">
            ${v.id !== model.prod_version_id ? `<button class="btn small" data-promote="${v.id}">Promote</button>` : ""}
            <a class="btn small" href="#/playground?model=${encodeURIComponent(model.name + "@" + v.number)}">Chat</a>
            <button class="btn small" data-edit="${v.id}">Edit</button>
            <button class="btn small danger" data-delete="${v.id}">Delete</button></div></td>
        </tr>`).join("")}</table></div>` : empty("No versions yet.")}
      <div id="edit-slot"></div>
    </div>
    <div class="grid cols-2" style="margin-top:16px">
      <div class="card">
        <h2>New version</h2>
        <p class="muted small">Change the base model, system prompt or parameters. Promote it when it's better.</p>
        <form id="new-version" class="stack">
          <div class="grid cols-2">
            <div><label>Backend</label><select name="backend">${backendOptions(services, prod?.backend || "ollama")}</select></div>
            <div><label>Base / model ref</label><input name="ref" list="version-ref-list" value="${esc(prod?.ref || "")}" required>
              ${datalist("version-ref-list", [])}</div>
          </div>
          <div><label>System prompt</label><textarea name="system_prompt" rows="4">${esc(prod?.system_prompt || "")}</textarea></div>
          <div><label>Parameters <span class="hint">JSON: temperature, top_p, top_k, min_p, max_tokens, stop, seed, repeat_penalty, num_ctx, think, reasoning_effort, chat_template_kwargs</span></label>
            <input name="params" value="${esc(JSON.stringify(prod?.params || {}))}"></div>
          <div><label>Notes</label><input name="notes" placeholder="What changed?"></div>
          <label class="check"><input type="checkbox" name="promote"> Promote to production immediately</label>
          <button class="btn primary">Create version</button>
        </form>
      </div>
      <div class="stack">
        <div class="card">
          <h2>Import trained weights</h2>
          <p class="muted small">Upload <code>myllm-artifacts.tar.gz</code> from a remote training run, a <code>.gguf</code> file,
            or a zip/tar of a Hugging Face model folder.</p>
          <form id="import-form" class="stack">
            <input type="file" name="file" accept=".gguf,.zip,.tar,.gz,.tgz" required>
            <div class="grid cols-2">
              <div><label>Serve with</label><select name="target"><option value="ollama">ollama (recommended)</option><option value="hf">hf (transformers)</option>
                ${loraTargets(services)}</select></div>
              <div><label>Notes</label><input name="notes"></div>
            </div>
            <label class="check"><input type="checkbox" name="promote"> Promote to production</label>
            <div id="import-progress" class="hidden">${progressBar(0)}</div>
            <button class="btn">Upload & import</button>
          </form>
        </div>
        <div class="card">
          <h2>Settings</h2>
          <form id="model-settings" class="stack">
            <div><label>Description</label><input name="description" value="${esc(model.description)}"></div>
            <label class="check"><input type="checkbox" name="capture" ${model.capture ? "checked" : ""}> Save API conversations for review</label>
            <button class="btn">Save</button>
          </form>
        </div>
      </div>
    </div>
    <div class="card">
      <h2>Use it from code</h2>
      <pre>curl ${esc(origin)}/v1/chat/completions \\
  -H "Authorization: Bearer $MYLLM_API_KEY" -H "Content-Type: application/json" \\
  -d '{"model": "${esc(model.name)}", "messages": [{"role": "user", "content": "Hello!"}]}'</pre>
      <p class="muted small">Any OpenAI SDK works: <code>base_url="${esc(origin)}/v1"</code>, <code>model="${esc(model.name)}"</code>. Create keys in <a href="#/keys">API keys</a>.</p>
    </div>
    <div class="card">
      <h2>Jobs</h2>
      ${jobsTable(jobs)}
    </div>`;

  $("#del-model").onclick = async () => {
    if (!confirm(`Delete model "${model.name}" and all its versions?`)) return;
    if (await guard(() => api(`/api/models/${id}`, { method: "DELETE" }), "Model deleted") !== undefined) location.hash = "#/models";
  };
  $$("[data-promote]").forEach((b) => b.onclick = async () => {
    await guard(() => api(`/api/models/${id}/promote`, { body: { version_id: Number(b.dataset.promote) } }), "Promoted");
    route();
  });
  $$("[data-delete]").forEach((b) => b.onclick = async () => {
    if (!confirm("Delete this version (and its served weights, if MyLLM created them)?")) return;
    await guard(() => api(`/api/versions/${b.dataset.delete}`, { method: "DELETE" }), "Version deleted");
    route();
  });
  $$("[data-edit]").forEach((b) => b.onclick = () => {
    const v = model.versions.find((x) => x.id === Number(b.dataset.edit));
    $("#edit-slot").innerHTML = `<form id="edit-version" class="stack" style="margin-top:16px">
      <h3>Edit v${v.number}</h3>
      <div><label>System prompt</label><textarea name="system_prompt" rows="4">${esc(v.system_prompt)}</textarea></div>
      <div><label>Parameters (JSON)</label><input name="params" value="${esc(JSON.stringify(v.params || {}))}"></div>
      <div><label>Notes</label><input name="notes" value="${esc(v.notes)}"></div>
      <div class="row"><button class="btn primary">Save</button><button class="btn" type="button" id="cancel-edit">Cancel</button></div></form>`;
    $("#cancel-edit").onclick = () => { $("#edit-slot").innerHTML = ""; };
    $("#edit-version").onsubmit = async (e) => {
      e.preventDefault();
      const f = formData(e.target);
      const ok = await guard(async () => api(`/api/versions/${v.id}`, { method: "PATCH",
        body: { system_prompt: f.system_prompt, notes: f.notes, params: parseJSONField(f.params, "Parameters") } }), "Saved");
      if (ok) route();
    };
  });
  wireRefList($("#new-version"), ollama, services);
  $("#new-version").onsubmit = async (e) => {
    e.preventDefault();
    const f = formData(e.target);
    const ok = await guard(async () => api(`/api/models/${id}/versions`, { body: {
      backend: f.backend, ref: f.ref, system_prompt: f.system_prompt, notes: f.notes, promote: f.promote,
      params: parseJSONField(f.params, "Parameters") } }), "Version created");
    if (ok) route();
  };
  $("#model-settings").onsubmit = async (e) => {
    e.preventDefault();
    const f = formData(e.target);
    await guard(() => api(`/api/models/${id}`, { method: "PATCH", body: f }), "Saved");
  };
  $("#import-form").onsubmit = async (e) => {
    e.preventDefault();
    const form = new FormData(e.target);
    form.set("promote", e.target.promote.checked ? "true" : "false");
    const bar = $("#import-progress"); bar.classList.remove("hidden");
    const job = await guard(() => uploadWithProgress(`/api/models/${id}/import`, form,
      (p) => { bar.querySelector(".progress > div").style.width = `${Math.round(p * 100)}%`; }), "Upload done - importing");
    if (job) location.hash = `#/jobs/${job.id}`;
  };
}

function jobsTable(jobs) {
  if (!jobs.length) return empty("No jobs yet.");
  return `<div class="table-wrap"><table>
    <tr><th>Job</th><th>Type</th><th>Status</th><th>Progress</th><th>Detail</th><th>Created</th></tr>
    ${jobs.map((j) => {
      const r = j.result || {};
      let detail = "";
      if (j.type === "train") detail = j.metrics?.loss != null ? `loss ${fmt.dec(j.metrics.loss)}` : esc(j.config.base_model || "");
      if (j.type === "eval") detail = r.models ? Object.entries(r.models).map(([m, s]) => `${esc(m)}: ${fmt.pct(s.score)}`).join(" · ") : `${(j.config.models || []).length} model(s)`;
      if (j.type === "import") detail = esc(j.config.filename || "");
      if (r.version) detail += ` → v${r.version}`;
      if (j.error) detail = `<span class="error">${esc(j.error.slice(0, 140))}</span>`;
      const link = j.type === "eval" ? `#/evals/${j.id}` : `#/jobs/${j.id}`;
      return `<tr><td><a href="${link}">#${j.id}</a></td><td>${esc(j.type)}</td><td>${badge(j.status)}</td>
        <td>${j.status === "running" ? progressBar(j.progress) : ""}</td><td class="small">${detail}</td>
        <td class="muted small">${fmt.ago(j.created_at)}</td></tr>`;
    }).join("")}</table></div>`;
}

// ------------------------------------------------------------------ base models
routes["base-models"] = async () => {
  const live = pageGuard();
  const status = await api("/api/status");
  const ok = status.backends.ollama?.ok;
  const models = ok ? await api("/api/backends/ollama/models").catch(() => []) : [];
  live();
  view().innerHTML = `
    ${pageHead("Base models", "Open-weight models served by Ollama. Your models are built on top of these.")}
    ${ok ? "" : `<div class="card error">Ollama is not reachable: ${esc(status.backends.ollama?.detail)}.
       Start it (Docker Compose does this for you) or set <code>MYLLM_OLLAMA_URL</code>.</div>`}
    <div class="card">
      <h2>Download a model</h2>
      <form id="pull" class="row">
        <input name="name" list="pull-list" placeholder="e.g. qwen2.5:3b" style="max-width:320px" required>
        ${datalist("pull-list", OLLAMA_SUGGESTIONS)}
        <button class="btn primary" ${ok ? "" : "disabled"}>Download</button>
      </form>
      <div id="pull-status" class="hidden" style="margin-top:12px"><div class="small muted" id="pull-text"></div>${progressBar(0)}</div>
      <p class="muted small">Rule of thumb: ~1 GB of RAM/VRAM per billion parameters (4-bit). Browse more at ollama.com/library.
        Small &amp; CPU-friendly: <code>qwen2.5:0.5b</code>, <code>llama3.2:1b</code>, <code>gemma3:1b</code>.</p>
    </div>
    <div class="card">
      <h2>Installed</h2>
      ${models.length ? `<div class="table-wrap"><table>
        <tr><th>Name</th><th>Family</th><th>Parameters</th><th>Quantization</th><th class="num">Size</th><th></th></tr>
        ${models.map((m) => `<tr><td><b>${esc(m.name)}</b></td><td>${esc(m.details?.family || "")}</td>
          <td>${esc(m.details?.parameter_size || "")}</td><td>${esc(m.details?.quantization_level || "")}</td>
          <td class="num">${fmt.bytes(m.size)}</td>
          <td><div class="row end"><a class="btn small" href="#/playground?model=${encodeURIComponent("ollama:" + m.name)}">Chat</a>
          <button class="btn small danger" data-rm="${esc(m.name)}">Remove</button></div></td></tr>`).join("")}
      </table></div>` : empty("Nothing installed yet.")}
    </div>
    <div class="card">
      <h2>Base models for fine-tuning</h2>
      <p class="muted">Training uses Hugging Face checkpoints (e.g. <code>Qwen/Qwen2.5-1.5B-Instruct</code>); the trainer downloads them
        automatically. The fine-tuned result is imported back into Ollama as <code>myllm-&lt;model&gt;:vN</code>.</p>
    </div>`;
  $("#pull").onsubmit = async (e) => {
    e.preventDefault();
    const name = e.target.name.value.trim();
    const box = $("#pull-status"); box.classList.remove("hidden");
    const text = $("#pull-text"), bar = box.querySelector(".progress > div");
    try {
      const res = await api("/api/backends/ollama/pull", { body: { name }, raw: true });
      const reader = res.body.getReader(); const decoder = new TextDecoder(); let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n"); buffer = lines.pop();
        for (const line of lines) {
          if (!line.trim()) continue;
          const ev = JSON.parse(line);
          if (ev.error) throw new ApiError(ev.error);
          text.textContent = ev.status + (ev.total ? ` - ${fmt.bytes(ev.completed || 0)} / ${fmt.bytes(ev.total)}` : "");
          if (ev.total) bar.style.width = `${Math.round(((ev.completed || 0) / ev.total) * 100)}%`;
        }
      }
      toast(`${name} downloaded`);
      route();
    } catch (err) { toast(err.message, true); text.textContent = err.message; }
  };
  $$("[data-rm]").forEach((b) => b.onclick = async () => {
    if (!confirm(`Remove ${b.dataset.rm} from Ollama?`)) return;
    await guard(() => api(`/api/backends/ollama/models/${encodeURIComponent(b.dataset.rm)}`, { method: "DELETE" }), "Removed");
    route();
  });
};

// ------------------------------------------------------------------ inference services
const SERVICE_KINDS = [["auto", "recognise automatically"], ["vllm", "vLLM"], ["sglang", "SGLang"], ["llamacpp", "llama.cpp server"],
  ["lmstudio", "LM Studio"], ["tgi", "Hugging Face TGI"], ["openai", "OpenAI-compatible cloud API"], ["other", "other"]];
const SERVICE_HELP = `<details style="margin-top:12px"><summary>How to start a server for MyLLM</summary><pre># vLLM (Linux + NVIDIA/AMD GPU) - then URL http://&lt;host&gt;:8000/v1
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000 --enable-auto-tool-choice --tool-call-parser hermes
#   reasoning models: add --reasoning-parser &lt;family&gt; (e.g. qwen3) so the thinking comes back separately
#   Qwen 4: vLLM newer than 0.35 (nightly), --trust-remote-code --tool-call-parser qwen4 --reasoning-parser qwen4
#   vLLM compiles kernels when it starts: it needs gcc and Python's headers (apt install gcc python3-dev)
#   to deploy MyLLM fine-tunes as LoRA adapters: add --enable-lora --max-lora-rank 64
#   and set VLLM_ALLOW_RUNTIME_LORA_UPDATING=True in vLLM's environment

# SGLang - URL http://&lt;host&gt;:30000/v1
python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct --port 30000
#   LoRA adapters: add --enable-lora --max-lora-rank 64 --lora-target-modules all

# llama.cpp (any OS, GGUF files) - URL http://&lt;host&gt;:8080/v1
llama-server -m model.gguf --jinja --port 8080

# LM Studio: start its local server - URL http://localhost:1234/v1</pre>
<p class="muted small">A service on another machine must be reachable from MyLLM's server. Use an API key
(vLLM: <code>--api-key</code>) when it is on a network others can reach.</p></details>`;

routes.services = async () => {
  const live = pageGuard();
  const services = await api("/api/services");
  live();
  view().innerHTML = `
    ${pageHead("Inference services", `OpenAI-compatible servers whose models MyLLM serves next to Ollama's: vLLM, SGLang, llama.cpp server,
      LM Studio, TGI or a cloud API. Call their models as <code>&lt;service&gt;:&lt;model&gt;</code>, or make them versions of your models.`)}
    <div class="card">
      ${services.length ? `<div class="table-wrap"><table>
        <tr><th>Service</th><th>Server</th><th>Models</th><th class="num">Versions</th><th></th></tr>
        ${services.map((s) => `<tr>
          <td><span class="dot ${s.ok ? "ok" : "bad"}"></span><b>${esc(s.name)}</b> ${badge(s.detected_kind || s.kind, "")}
            ${s.origin === "env" ? badge("MYLLM_SERVICES", "") : ""}
            ${s.has_api_key ? `<div class="small muted">API key ${esc(s.api_key)}</div>` : ""}</td>
          <td class="small"><code>${esc(s.api_base || s.base_url)}</code>
            ${s.ok ? "" : `<div class="error small">${esc(s.detail || "")}</div>`}</td>
          <td class="small">${(s.models || []).map((m) =>
            `<div><a href="#/playground?model=${encodeURIComponent(s.name + ":" + m)}">${esc(m)}</a></div>`).join("") || '<span class="muted">–</span>'}</td>
          <td class="num">${s.versions}</td>
          <td><div class="row end">${s.origin === "env" ? "" :
            `<button class="btn small danger" data-rm="${s.id}" data-name="${esc(s.name)}" data-versions="${s.versions}">Remove</button>`}</div></td>
        </tr>`).join("")}</table></div>` : empty("No inference services yet - add one below.")}
    </div>
    <div class="card">
      <h2>Add a service</h2>
      <form id="new-service" class="form-grid">
        <div><label>Name <span class="hint">(prefix in API calls)</span></label><input name="name" placeholder="gpu" required pattern="[a-z][a-z0-9_\\-]*"></div>
        <div><label>Kind</label><select name="kind">${SERVICE_KINDS.map(([v, l]) => `<option value="${v}">${esc(l)}</option>`).join("")}</select></div>
        <div class="wide"><label>URL</label><input name="base_url" placeholder="http://gpu-box:8000/v1" required></div>
        <div><label>API key <span class="hint">(if the server needs one)</span></label><input name="api_key" type="password" autocomplete="off"></div>
        <div><label>Options <span class="hint">(JSON, optional)</span></label>
          <input name="options" placeholder='{"extra_body": {"chat_template_kwargs": {"reasoning_effort": "low"}}}'></div>
        <div class="wide row"><button class="btn primary">Add service</button></div>
      </form>
      ${SERVICE_HELP}
    </div>`;
  $("#new-service").onsubmit = async (e) => {
    e.preventDefault();
    const f = formData(e.target);
    const created = await guard(async () => api("/api/services", { body: {
      name: f.name, kind: f.kind, base_url: f.base_url, api_key: f.api_key || "",
      options: f.options ? parseJSONField(f.options, "Options") : {} } }), "Service added");
    if (created) {
      if (!created.ok) toast(`Added, but it does not answer yet: ${created.detail}`, true);
      route();
    }
  };
  $$("[data-rm]").forEach((b) => b.onclick = async () => {
    const n = Number(b.dataset.versions);
    if (!confirm(n ? `${n} version(s) are served by ${b.dataset.name}: they stop working. Remove the service anyway?`
      : `Remove the service ${b.dataset.name}?`)) return;
    await guard(() => api(`/api/services/${b.dataset.rm}?force=${n ? "true" : "false"}`, { method: "DELETE" }), "Removed");
    route();
  });
};

// ------------------------------------------------------------------ datasets
const FORMAT_HELP = `<details><summary>Accepted formats</summary><pre>{"messages": [{"role": "system", "content": "…"}, {"role": "user", "content": "…"}, {"role": "assistant", "content": "…"}]}
{"prompt": "…", "completion": "…"}                 (also response / output / answer)
{"instruction": "…", "input": "…", "output": "…"}  (Alpaca)
{"conversations": [{"from": "human", "value": "…"}, {"from": "gpt", "value": "…"}]}  (ShareGPT)
CSV with columns prompt,completion

Evaluation sets: same formats - the last answer is the reference - and optionally
{"prompt": "What is 2+2?", "checks": {"contains": ["4"], "not_contains": ["5"], "regex": "\\\\b4\\\\b", "max_chars": 200}}</pre></details>`;

routes.datasets = async (param) => {
  if (param) return datasetDetail(Number(param));
  const live = pageGuard();
  const [datasets, models] = await Promise.all([api("/api/datasets"), api("/api/models")]);
  live();
  view().innerHTML = `
    ${pageHead("Datasets", "Training data (conversations to learn from) and evaluation sets (questions with reference answers).")}
    <div class="card">
      ${datasets.length ? `<div class="table-wrap"><table>
        <tr><th>Name</th><th>Kind</th><th class="num">Rows</th><th class="num">≈ Tokens</th><th>Source</th><th>Created</th><th></th></tr>
        ${datasets.map((d) => `<tr><td><a href="#/datasets/${d.id}"><b>${esc(d.name)}</b></a></td>
          <td>${badge(d.kind, d.kind === "eval" ? "queued" : "running")}</td><td class="num">${fmt.num(d.num_rows)}</td>
          <td class="num">${fmt.num(d.stats?.approx_tokens)}</td><td class="muted small">${esc(d.source?.filename || d.source?.type || "")}</td>
          <td class="muted small">${fmt.ago(d.created_at)}</td>
          <td><div class="row end"><button class="btn small" data-dl="${d.id}" data-name="${esc(d.name)}">Download</button>
          <button class="btn small danger" data-del="${d.id}">Delete</button></div></td></tr>`).join("")}
      </table></div>` : empty("No datasets yet.")}
    </div>
    <div class="card">
      <div class="tabs"><button class="active" data-tab="upload">Upload file</button><button data-tab="paste">Paste</button><button data-tab="feedback">From feedback</button></div>
      <form id="ds-upload" data-pane="upload" class="stack">
        <div class="form-grid">
          <div><label>Name</label><input name="name" required placeholder="support-conversations"></div>
          <div><label>Kind</label><select name="kind"><option value="train">train</option><option value="eval">eval</option></select></div>
          <div class="wide"><label>File <span class="hint">.jsonl, .json or .csv</span></label><input type="file" name="file" accept=".jsonl,.json,.csv,.txt" required></div>
        </div>
        ${FORMAT_HELP}
        <button class="btn primary">Upload</button>
      </form>
      <form id="ds-paste" data-pane="paste" class="stack hidden">
        <div class="form-grid">
          <div><label>Name</label><input name="name" required></div>
          <div><label>Kind</label><select name="kind"><option value="train">train</option><option value="eval">eval</option></select></div>
        </div>
        <textarea name="text" rows="8" placeholder='{"prompt": "Who are you?", "completion": "I am MyLLM, your assistant."}' required></textarea>
        ${FORMAT_HELP}
        <button class="btn primary">Create dataset</button>
      </form>
      <form id="ds-feedback" data-pane="feedback" class="stack hidden">
        <p class="muted">Collects chats you rated 👍 (as they are) and answers you corrected (with your correction).</p>
        <div class="form-grid">
          <div><label>Name</label><input name="name" required value="feedback-${new Date().toISOString().slice(0, 10)}"></div>
          <div><label>Model</label><select name="model"><option value="">all models</option>${models.map((m) => `<option>${esc(m.name)}</option>`).join("")}</select></div>
          <div><label>Kind</label><select name="kind"><option value="train">train</option><option value="eval">eval</option></select></div>
        </div>
        <button class="btn primary">Build dataset</button>
      </form>
    </div>`;
  $$("[data-tab]").forEach((b) => b.onclick = () => {
    $$("[data-tab]").forEach((x) => x.classList.toggle("active", x === b));
    $$("[data-pane]").forEach((p) => p.classList.toggle("hidden", p.dataset.pane !== b.dataset.tab));
  });
  $("#ds-upload").onsubmit = async (e) => {
    e.preventDefault();
    const d = await guard(() => api("/api/datasets", { body: new FormData(e.target) }), "Dataset uploaded");
    if (d) location.hash = `#/datasets/${d.id}`;
  };
  $("#ds-paste").onsubmit = async (e) => {
    e.preventDefault();
    const d = await guard(() => api("/api/datasets/text", { body: formData(e.target) }), "Dataset created");
    if (d) location.hash = `#/datasets/${d.id}`;
  };
  $("#ds-feedback").onsubmit = async (e) => {
    e.preventDefault();
    const f = formData(e.target);
    const d = await guard(() => api("/api/datasets/from-interactions", { body: { ...f, model: f.model || null } }), "Dataset created");
    if (d) location.hash = `#/datasets/${d.id}`;
  };
  $$("[data-dl]").forEach((b) => b.onclick = async () => {
    const res = await guard(() => api(`/api/datasets/${b.dataset.dl}/download`, { raw: true }));
    if (res) download(await res.blob(), `${b.dataset.name}.jsonl`);
  });
  $$("[data-del]").forEach((b) => b.onclick = async () => {
    if (!confirm("Delete this dataset?")) return;
    await guard(() => api(`/api/datasets/${b.dataset.del}`, { method: "DELETE" }), "Deleted");
    route();
  });
};

function conversation(messages, expected) {
  return messages.map((m) => `<div class="small"><b>${esc(m.role)}:</b> ${esc(m.content)}</div>`).join("") +
    (expected != null ? `<div class="small"><b>expected:</b> ${esc(expected)}</div>` : "");
}

async function datasetDetail(id) {
  const live = pageGuard();
  const d = await api(`/api/datasets/${id}?limit=50`);
  live();
  const s = d.stats || {};
  view().innerHTML = `
    ${pageHead(esc(d.name), `${badge(d.kind)} · ${fmt.num(d.num_rows)} rows · created ${fmt.ago(d.created_at)}`,
      `<a class="btn" href="#/datasets">Back</a>${d.kind === "train" ? `<a class="btn primary" href="#/training?dataset=${d.id}">Train on it</a>`
        : `<a class="btn primary" href="#/evals?dataset=${d.id}">Evaluate with it</a>`}`)}
    <div class="grid cols-4">
      ${[["Rows", fmt.num(s.rows)], ["Skipped", fmt.num(s.skipped)], ["Avg turns", s.avg_turns], ["≈ Tokens", fmt.num(s.approx_tokens)]]
        .map(([l, v]) => `<div class="card stat"><div class="label">${l}</div><div class="value">${v ?? "–"}</div></div>`).join("")}
    </div>
    ${s.errors?.length ? `<div class="card"><h2>Skipped rows</h2><pre>${esc(s.errors.join("\n"))}</pre></div>` : ""}
    <div class="card"><h2>Preview (first ${d.preview.length})</h2>
      ${d.preview.map((r, i) => `<div style="padding:10px 0;border-bottom:1px solid var(--border)"><div class="muted small">#${i + 1}</div>
        ${conversation(r.messages, r.expected)}${r.checks ? `<div class="small muted">checks: ${esc(JSON.stringify(r.checks))}</div>` : ""}</div>`).join("")}
    </div>`;
}

// ------------------------------------------------------------------ training
routes.training = async (_param, params) => {
  const live = pageGuard();
  const [models, datasets, status, jobs, catalog] = await Promise.all([
    api("/api/models"), api("/api/datasets"), api("/api/status"), api("/api/jobs?limit=50"), modelCatalog(),
  ]);
  live();
  const train = datasets.filter((d) => d.kind === "train"), evalSets = datasets.filter((d) => d.kind === "eval");
  const env = status.training || {};
  const gpu = (env.gpus || []).map((g) => `${g.name} · ${g.memory_gb} GB`).join(", ");
  const selModel = params.get("model"), selDs = params.get("dataset");
  const trainingJobs = jobs.filter((j) => j.type !== "eval");
  view().innerHTML = `
    ${pageHead("Training", "Fine-tune an open model on your data (LoRA). The result becomes a new version of your model.")}
    <div class="card ${env.can_train ? "" : "error"}">
      ${env.can_train ? `<span class="dot ok"></span>This server can train · ${esc(gpu || (env.mps ? "Apple GPU (MPS)" : "CPU only - use tiny models (≤0.5B) or a remote GPU"))}`
        : `<b>This server can't train</b> (PyTorch/transformers/PEFT not installed${env.error ? `: ${esc(env.error.slice(0, 160))}` : ""}).
          Use <b>Download remote bundle</b> to train on a free Colab/Kaggle GPU or a rented one, then import the result.`}
    </div>
    <div class="card">
      <h2>New fine-tune</h2>
      ${!models.length || !train.length ? `<p class="error">You need ${!models.length ? `a <a href="#/models">model</a>` : ""}
        ${!models.length && !train.length ? " and " : ""}${!train.length ? `a <a href="#/datasets">training dataset</a>` : ""} first.</p>` : ""}
      <form id="train-form" class="stack">
        <div class="form-grid">
          <div><label>Model <span class="hint">(new version goes here)</span></label><select name="model_id" required>
            ${models.map((m) => `<option value="${m.id}" ${String(m.id) === selModel ? "selected" : ""}>${esc(m.name)}</option>`).join("")}</select></div>
          <div><label>Training dataset</label><select name="dataset_id" required>
            ${train.map((d) => `<option value="${d.id}" ${String(d.id) === selDs ? "selected" : ""}>${esc(d.name)} (${d.num_rows})</option>`).join("")}</select></div>
          <div class="wide"><label>Base model <span class="hint">Hugging Face id or local folder</span></label>
            <input name="base_model" list="hf-list" value="Qwen/Qwen2.5-0.5B-Instruct" required>${datalist("hf-list", HF_SUGGESTIONS)}</div>
          <div><label>Method</label><select name="method"><option value="lora">LoRA (recommended)</option><option value="qlora">QLoRA 4-bit (NVIDIA, low VRAM)</option><option value="full">Full fine-tune (lots of VRAM)</option></select></div>
          <div><label>Epochs</label><input name="epochs" type="number" step="0.5" min="0.5" value="3"></div>
          <div><label>Learning rate</label><input name="learning_rate" type="number" step="any" value="0.0002"></div>
          <div><label>Deploy to</label><select name="target"><option value="ollama">ollama</option><option value="hf">hf (transformers)</option>
            ${loraTargets(catalog.services)}</select></div>
        </div>
        <details><summary>Advanced</summary><div class="form-grid">
          <div><label>Batch size</label><input name="batch_size" type="number" min="1" value="4"></div>
          <div><label>Grad. accumulation</label><input name="grad_accum" type="number" min="1" value="4"></div>
          <div><label>Max sequence length</label><input name="max_seq_len" type="number" min="32" value="1024"></div>
          <div><label>LoRA rank (r)</label><input name="lora_r" type="number" min="1" value="16"></div>
          <div><label>LoRA alpha</label><input name="lora_alpha" type="number" min="1" value="32"></div>
          <div><label>LoRA dropout</label><input name="lora_dropout" type="number" step="0.01" value="0.05"></div>
          <div><label>Validation split</label><input name="val_split" type="number" step="0.01" min="0" max="0.5" value="0.05"></div>
          <div><label>Max steps <span class="hint">(overrides epochs)</span></label><input name="max_steps" type="number" min="1"></div>
          <div><label>Seed</label><input name="seed" type="number" value="42"></div>
          <div><label>Precision <span class="hint">(auto: bf16 on GPU; on CPU fp32, or bf16 when fp32 would not fit in RAM)</span></label>
            <select name="precision"><option value="auto">auto</option><option value="bf16">bf16</option><option value="fp16">fp16</option><option value="fp32">fp32</option></select></div>
          <div class="wide"><label>System prompt for the new version <span class="hint">(empty = keep the current one)</span></label><textarea name="system_prompt" rows="2"></textarea></div>
          <div class="wide"><label>Notes</label><input name="notes"></div>
          <div class="wide"><label>Test prompts <span class="hint">(one per line - answered by the new model right after training)</span></label>
            <textarea name="sample_prompts" rows="2" placeholder="What is your name?"></textarea></div>
        </div></details>
        <details ${evalSets.length ? "open" : ""}><summary>Evaluate &amp; promote automatically</summary><div class="form-grid">
          <div><label>Evaluation set</label><select name="eval_dataset_id"><option value="">none</option>
            ${evalSets.map((d) => `<option value="${d.id}">${esc(d.name)} (${d.num_rows})</option>`).join("")}</select></div>
          <div><label>Judge model <span class="hint">(optional LLM grader)</span></label><select name="judge_model"><option value="">none</option>${specOptions(catalog, { versions: false })}</select></div>
          <label class="check wide"><input type="checkbox" name="auto_promote"> Promote the new version if it scores at least as well as production</label>
        </div></details>
        <div class="row">
          <button class="btn primary" name="go" value="train" ${env.can_train ? "" : "disabled"}>Start training here</button>
          <button class="btn" name="go" value="bundle" type="submit">Download remote bundle</button>
          <span class="muted small">The bundle runs on any GPU box (Colab/Kaggle/RunPod…) and packs every result into one file to import back.</span>
        </div>
      </form>
    </div>
    <div class="card"><h2>Training &amp; import jobs</h2><div id="jobs-slot">${jobsTable(trainingJobs)}</div></div>`;

  $("#train-form").onsubmit = async (e) => {
    e.preventDefault();
    const action = e.submitter?.value || "train";
    const f = formData(e.target);
    const body = { ...f, model_id: Number(f.model_id), dataset_id: Number(f.dataset_id),
      eval_dataset_id: f.eval_dataset_id ? Number(f.eval_dataset_id) : null, judge_model: f.judge_model || null,
      system_prompt: f.system_prompt ? f.system_prompt : null,
      sample_prompts: (f.sample_prompts || "").split("\n").map((x) => x.trim()).filter(Boolean).slice(0, 8) };
    if (!body.sample_prompts.length) body.sample_prompts = null;
    delete body.go;
    if (action === "bundle") {
      const res = await guard(() => api("/api/jobs/train/bundle", { body, raw: true }));
      if (res) {
        const name = (res.headers.get("Content-Disposition") || "").match(/filename="(.+)"/)?.[1] || "myllm-train.zip";
        download(await res.blob(), name);
        toast("Bundle downloaded - see README.txt inside");
      }
      return;
    }
    const job = await guard(() => api("/api/jobs/train", { body }), "Training queued");
    if (job) location.hash = `#/jobs/${job.id}`;
  };
  if (trainingJobs.some((j) => ["queued", "running"].includes(j.status))) {
    every(4000, async () => {
      const fresh = await api("/api/jobs?limit=50").catch(() => null);
      live();
      if (fresh && $("#jobs-slot")) $("#jobs-slot").innerHTML = jobsTable(fresh.filter((j) => j.type !== "eval"));
    });
  }
};

function lineChart(series, { height = 180 } = {}) {
  const all = series.flatMap((s) => s.points);
  if (all.length < 2) return empty("Waiting for data…");
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)], [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  const W = 600, H = height, pad = 30;
  const sx = (x) => pad + ((x - x0) / (x1 - x0 || 1)) * (W - pad - 8);
  const sy = (y) => H - 18 - ((y - y0) / (y1 - y0 || 1)) * (H - 30);
  const paths = series.filter((s) => s.points.length).map((s) =>
    `<path class="line ${s.alt ? "alt" : ""}" d="${s.points.map((p, i) => `${i ? "L" : "M"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join("")}"/>`).join("");
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
    <line class="axis" x1="${pad}" y1="${H - 18}" x2="${W}" y2="${H - 18}"/>
    <text x="2" y="14">${y1.toFixed(3)}</text><text x="2" y="${H - 20}">${y0.toFixed(3)}</text>
    <text x="${pad}" y="${H - 4}">step ${x0}</text><text x="${W - 60}" y="${H - 4}">step ${x1}</text>${paths}</svg>
    <div class="row small muted">${series.map((s) => `<span>${s.alt ? "┄" : "—"} ${esc(s.label)}</span>`).join("")}</div>`;
}

routes.jobs = async (param) => {
  const id = Number(param);
  const live = pageGuard();
  const render = async () => {
    const job = await api(`/api/jobs/${id}`);
    live();
    if (job.type === "eval") { location.hash = `#/evals/${id}`; return null; }
    const logs = await api(`/api/jobs/${id}/logs?tail=400`).catch(() => "");
    live();
    const m = job.metrics || {}, r = job.result || {}, c = job.config || {};
    const active = ["queued", "running"].includes(job.status);
    const valPoints = (m.val || []).map((v, i) => [(m.history || []).length ? Math.round(((i + 1) / (m.val.length)) * (m.history.at(-1)?.step || 1)) : i, v.val_loss]);
    view().innerHTML = `
      ${pageHead(`Job #${job.id} · ${esc(job.type)}`, `${badge(job.status)} created ${fmt.ago(job.created_at)}${job.finished_at ? ` · finished ${fmt.ago(job.finished_at)}` : ""}`,
        `${active ? `<button class="btn danger" id="cancel">Cancel</button>` : `<button class="btn" id="retry">Retry</button><button class="btn danger" id="delete">Delete</button>`}
         ${job.model_id ? `<a class="btn" href="#/models/${job.model_id}">Model</a>` : ""}`)}
      ${job.error ? `<div class="card error"><b>Error:</b> ${esc(job.error)}</div>` : ""}
      ${r.warning ? `<div class="card" style="color:var(--warn);white-space:pre-line">${esc(r.warning)}</div>` : ""}
      ${r.version ? `<div class="card">✅ Created <a href="#/models/${job.model_id}"><b>version ${r.version}</b></a> served by <code>${esc(r.backend)}:${esc(r.ref)}</code>.
        ${r.eval_job_id ? ` Evaluation running: <a href="#/evals/${r.eval_job_id}">job #${r.eval_job_id}</a>.` : ""}</div>` : ""}
      <div class="grid cols-4">
        ${[["Progress", `${Math.round((job.progress || 0) * 100)}%`], ["Stage", esc(m.stage || job.status)],
           ["Loss", fmt.dec(m.loss)], ["Val loss", fmt.dec(m.val_loss)], ["ETA", active ? fmt.dur(m.eta_seconds) : "–"],
           ["Steps", m.total_steps ? `${m.history?.at(-1)?.step || 0} / ${m.total_steps}` : "–"],
           ["Examples", fmt.num(m.train_examples)],
           ["Device", esc(m.device || "–") + (r.metrics?.peak_gpu_memory_gb || m.gpu_memory_gb
             ? `<div class="small muted">peak ${r.metrics?.peak_gpu_memory_gb || m.gpu_memory_gb} GB GPU memory</div>` : "")]]
          .map(([l, v]) => `<div class="card stat"><div class="label">${l}</div><div class="value" style="font-size:18px">${v}</div></div>`).join("")}
      </div>
      ${job.type === "train" ? `<div class="card"><h2>Loss</h2>${lineChart([
        { label: "train loss", points: (m.history || []).map((h) => [h.step, h.loss]) },
        { label: "validation loss", alt: true, points: valPoints }])}</div>` : ""}
      ${(m.samples || []).length ? `<div class="card"><h2>Answers of the trained model</h2>${m.samples.map((x) =>
        `<div style="padding:6px 0"><div class="small"><b>Q:</b> ${esc(x.prompt)}</div><div class="compare"><div class="cell">${esc(x.answer)}</div></div></div>`).join("")}</div>` : ""}
      <div class="card"><h2>Configuration</h2><pre>${esc(JSON.stringify(c, null, 2))}</pre></div>
      ${job.type === "train" ? `<div class="card"><h2>Log</h2><pre id="log" style="max-height:420px">${esc(logs) || "…"}</pre></div>` : ""}`;
    const logEl = $("#log"); if (logEl) logEl.scrollTop = logEl.scrollHeight;
    $("#cancel") && ($("#cancel").onclick = async () => { await guard(() => api(`/api/jobs/${id}/cancel`, { method: "POST" }), "Cancelling…"); });
    $("#retry") && ($("#retry").onclick = async () => {
      const j = await guard(() => api(`/api/jobs/${id}/retry`, { method: "POST" }), "Re-queued");
      if (j) location.hash = `#/jobs/${j.id}`;
    });
    $("#delete") && ($("#delete").onclick = async () => {
      if (!confirm("Delete this job and its files?")) return;
      if (await guard(() => api(`/api/jobs/${id}`, { method: "DELETE" }), "Deleted") !== undefined) location.hash = "#/training";
    });
    return active;
  };
  if (await render()) poll(3000, render);
};

// ------------------------------------------------------------------ evaluations
routes.evals = async (param, params) => {
  if (param) return evalDetail(Number(param));
  const live = pageGuard();
  const [datasets, catalog, jobs] = await Promise.all([api("/api/datasets?kind=eval"), modelCatalog(), api("/api/jobs?type=eval&limit=50")]);
  live();
  const selDs = params.get("dataset");
  const specs = [];
  for (const m of catalog.models) for (const v of m.versions) specs.push(`${m.name}@${v.number}`);
  for (const o of catalog.ollama) specs.push(`ollama:${o.name}`);
  view().innerHTML = `
    ${pageHead("Evaluations", "Run the same questions through several models/versions and compare scores side by side.")}
    <div class="card">
      <h2>New evaluation</h2>
      ${datasets.length ? "" : `<p class="error">Create an evaluation dataset first (Datasets → kind “eval”).</p>`}
      <form id="eval-form" class="stack">
        <div class="form-grid">
          <div><label>Evaluation set</label><select name="dataset_id" required>${datasets.map((d) =>
            `<option value="${d.id}" ${String(d.id) === selDs ? "selected" : ""}>${esc(d.name)} (${d.num_rows})</option>`).join("")}</select></div>
          <div><label>Judge model <span class="hint">(optional)</span></label><select name="judge_model"><option value="">none - use reference/check scores</option>${specOptions(catalog, { versions: false })}</select></div>
          <div><label>Max items</label><input name="max_items" type="number" min="1" placeholder="all"></div>
        </div>
        <div><label>Models to compare</label><div class="row">${specs.length ? specs.map((s) =>
          `<label class="check"><input type="checkbox" name="spec" value="${esc(s)}"> ${esc(s)}</label>`).join("") : '<span class="muted">No models available.</span>'}</div></div>
        <button class="btn primary">Run evaluation</button>
      </form>
    </div>
    <div class="card"><h2>Past evaluations</h2><div id="eval-jobs">${jobsTable(jobs)}</div></div>`;
  $("#eval-form").onsubmit = async (e) => {
    e.preventDefault();
    const models = $$("input[name=spec]:checked").map((i) => i.value);
    const f = formData(e.target);
    const body = { dataset_id: Number(f.dataset_id), models, judge_model: f.judge_model || null, max_items: f.max_items || null };
    const job = await guard(() => api("/api/jobs/eval", { body }), "Evaluation queued");
    if (job) location.hash = `#/evals/${job.id}`;
  };
  if (jobs.some((j) => ["queued", "running"].includes(j.status))) {
    every(4000, async () => {
      const fresh = await api("/api/jobs?type=eval&limit=50").catch(() => null);
      live();
      if (fresh && $("#eval-jobs")) $("#eval-jobs").innerHTML = jobsTable(fresh);
    });
  }
};

async function evalDetail(id) {
  const live = pageGuard();
  const render = async () => {
    const job = await api(`/api/jobs/${id}`);
    live();
    const active = ["queued", "running"].includes(job.status);
    const r = job.result || {};
    const summaries = r.models || {};
    const names = Object.keys(summaries);
    const best = names.length ? Math.max(...names.map((n) => summaries[n].score ?? 0)) : null;
    const cols = [["score", "Score", fmt.pct], ["token_f1", "Token F1", fmt.pct], ["exact_match", "Exact", fmt.pct],
      ["contains", "Contains", fmt.pct], ["checks_passed", "Checks", fmt.pct], ["judge", "Judge", fmt.pct],
      ["latency_ms", "Latency", (v) => (v == null ? "–" : `${Math.round(v)} ms`)], ["errors", "Errors", fmt.num]]
      .filter(([k]) => names.some((n) => summaries[n][k] != null));
    let items = [];
    if (!active && job.status === "succeeded") items = await api(`/api/jobs/${id}/results?limit=600`);
    live();
    const byIndex = {};
    for (const it of items) (byIndex[it.index] ||= []).push(it);
    const promo = r.promotion;
    view().innerHTML = `
      ${pageHead(`Evaluation #${id}`, `${badge(job.status)} ${esc(r.dataset || "")} · ${r.items ?? "…"} items · created ${fmt.ago(job.created_at)}`,
        `${active ? `<button class="btn danger" id="cancel">Cancel</button>` : `<button class="btn" id="retry">Run again</button>`}<a class="btn" href="#/evals">Back</a>`)}
      ${active ? `<div class="card">${progressBar(job.progress)}<p class="muted small">Running… ${Math.round((job.progress || 0) * 100)}%</p></div>` : ""}
      ${job.error ? `<div class="card error">${esc(job.error)}</div>` : ""}
      ${promo ? `<div class="card">${promo.promoted ? "✅ Candidate promoted to production" : `⏸ Not promoted: ${esc(promo.reason || "")}`}
        (candidate ${fmt.pct(promo.candidate_score)}${promo.baseline_score != null ? ` vs production ${fmt.pct(promo.baseline_score)}` : ""})</div>` : ""}
      ${names.length ? `<div class="card"><h2>Scores</h2><div class="table-wrap"><table>
        <tr><th>Model</th>${cols.map(([, l]) => `<th class="num">${l}</th>`).join("")}</tr>
        ${names.map((n) => `<tr><td><b>${esc(n)}</b> ${summaries[n].score === best && names.length > 1 ? badge("best", "ok") : ""}</td>
          ${cols.map(([k, , f]) => `<td class="num">${f(summaries[n][k])}</td>`).join("")}</tr>`).join("")}
      </table></div><p class="muted small">Score = LLM judge when set, else token-F1 vs the reference, averaged with rule checks.</p></div>` : ""}
      ${items.length ? `<div class="card"><h2>Answers</h2>${Object.values(byIndex).map((group) => `
        <div style="padding:12px 0;border-bottom:1px solid var(--border)">
          ${conversation(group[0].prompt.slice(-2), group[0].expected)}
          <div class="compare" style="grid-template-columns:repeat(${Math.min(group.length, 3)},minmax(0,1fr));margin-top:8px">
          ${group.map((it) => `<div><div class="small muted">${esc(it.model)} · ${fmt.pct(it.score)}${it.check_failures?.length ? ` · ${esc(it.check_failures.join("; "))}` : ""}${it.judge_reply ? ` · judge: “${esc(it.judge_reply)}”` : ""}</div>
            <div class="cell">${it.error ? `<span class="error">${esc(it.error)}</span>` : esc(it.output)}</div></div>`).join("")}</div></div>`).join("")}</div>` : ""}`;
    $("#cancel") && ($("#cancel").onclick = () => guard(() => api(`/api/jobs/${id}/cancel`, { method: "POST" }), "Cancelling…"));
    $("#retry") && ($("#retry").onclick = async () => {
      const j = await guard(() => api(`/api/jobs/${id}/retry`, { method: "POST" }), "Re-queued");
      if (j) location.hash = `#/evals/${j.id}`;
    });
    return active;
  };
  if (await render()) poll(2500, render);  // the final render (job done) also draws the answers
}

// ------------------------------------------------------------------ feedback
routes.feedback = async (_param, params) => {
  const live = pageGuard();
  const models = await api("/api/models");
  const model = params.get("model") || "", rated = params.get("rated") || "no";
  const items = await api(`/api/interactions?limit=100&rated=${rated}${model ? `&model=${encodeURIComponent(model)}` : ""}`);
  live();
  const setQuery = (k, v) => { const p = new URLSearchParams(params); v ? p.set(k, v) : p.delete(k); location.hash = `#/feedback?${p}`; };
  view().innerHTML = `
    ${pageHead("Feedback", "Review saved conversations. 👍 good answers and corrections become training data.",
      `<button class="btn primary" id="build">Build dataset from feedback</button>`)}
    <div class="card row">
      <label style="margin:0">Model</label><select id="f-model" style="max-width:220px"><option value="">all</option>${models.map((m) =>
        `<option ${m.name === model ? "selected" : ""}>${esc(m.name)}</option>`).join("")}</select>
      <label style="margin:0">Show</label><select id="f-rated" style="max-width:200px">${[["no", "Not yet rated"], ["any", "All"], ["up", "👍 Good"], ["down", "👎 Bad"]]
        .map(([v, l]) => `<option value="${v}" ${v === rated ? "selected" : ""}>${l}</option>`).join("")}</select>
    </div>
    <div class="stack" style="margin-top:16px">${items.length ? items.map((it) => `
      <div class="card" data-id="${it.id}">
        <div class="row small muted"><b>${esc(it.model)}</b><span>${esc(it.source)}</span><span>${fmt.ago(it.created_at)}</span><span class="spacer"></span>
          <button class="btn small ${it.rating === 1 ? "primary" : ""}" data-r="1">👍</button>
          <button class="btn small ${it.rating === -1 ? "primary" : ""}" data-r="-1">👎</button>
          <button class="btn small danger" data-x>Delete</button></div>
        <div style="margin:8px 0">${conversation(it.messages.slice(-3))}</div>
        <div class="compare"><div class="cell">${esc(it.response)}</div></div>
        <details ${it.correction ? "open" : ""}><summary>Ideal answer (correction)</summary>
          <textarea rows="3" data-c>${esc(it.correction || "")}</textarea>
          <div class="row" style="margin-top:6px"><button class="btn small" data-save>Save correction</button></div></details>
      </div>`).join("") : `<div class="card">${empty("Nothing here. Chat in the Playground or enable capture on a model.")}</div>`}</div>`;
  $("#f-model").onchange = (e) => setQuery("model", e.target.value);
  $("#f-rated").onchange = (e) => setQuery("rated", e.target.value);
  $$("[data-id]").forEach((card) => {
    const id = card.dataset.id;
    $$("[data-r]", card).forEach((b) => b.onclick = async () => {
      await guard(() => api(`/api/interactions/${id}`, { method: "PATCH", body: { rating: Number(b.dataset.r) } }));
      $$("[data-r]", card).forEach((x) => x.classList.toggle("primary", x === b));
    });
    $("[data-save]", card).onclick = () => guard(() => api(`/api/interactions/${id}`, { method: "PATCH",
      body: { correction: $("[data-c]", card).value } }), "Correction saved");
    $("[data-x]", card).onclick = async () => {
      await guard(() => api(`/api/interactions/${id}`, { method: "DELETE" }));
      card.remove();
    };
  });
  $("#build").onclick = async () => {
    const name = prompt("Dataset name", `feedback-${model || "all"}-${new Date().toISOString().slice(0, 10)}`);
    if (!name) return;
    const d = await guard(() => api("/api/datasets/from-interactions", { body: { name, model: model || null } }), "Dataset created");
    if (d) location.hash = `#/datasets/${d.id}`;
  };
};

// ------------------------------------------------------------------ keys
routes.keys = async () => {
  const live = pageGuard();
  const keys = await api("/api/keys");
  live();
  const base = `${location.origin}/v1`;
  view().innerHTML = `
    ${pageHead("API keys", "Keys for apps and scripts. They can call the /v1 API only, not this dashboard.")}
    <div class="card">
      <form id="key-form" class="row"><input name="name" placeholder="Key name, e.g. laptop, website, n8n" style="max-width:320px" required>
        <button class="btn primary">Create key</button></form>
      <div id="new-key"></div>
    </div>
    <div class="card">${keys.length ? `<div class="table-wrap"><table>
      <tr><th>Name</th><th>Key</th><th>Created</th><th>Last used</th><th class="num">Requests</th><th></th></tr>
      ${keys.map((k) => `<tr><td><b>${esc(k.name)}</b></td><td><code>${esc(k.prefix)}…</code></td><td class="muted small">${fmt.ago(k.created_at)}</td>
        <td class="muted small">${fmt.ago(k.last_used_at)}</td><td class="num">${fmt.num(k.requests)}</td>
        <td>${k.revoked ? badge("revoked", "bad") : `<button class="btn small danger" data-revoke="${k.id}">Revoke</button>`}</td></tr>`).join("")}
    </table></div>` : empty("No keys yet.")}</div>
    <div class="card">
      <h2>Connect any OpenAI-compatible client</h2>
      <p class="muted">Base URL <code>${esc(base)}</code> · model = your model name (e.g. <code>my-assistant</code>, <code>my-assistant@2</code>) or <code>ollama:&lt;name&gt;</code>.</p>
      <h3>Python</h3><pre>from openai import OpenAI
client = OpenAI(base_url="${esc(base)}", api_key="sk-myllm-…")
reply = client.chat.completions.create(model="my-assistant", messages=[{"role": "user", "content": "Hi!"}])
print(reply.choices[0].message.content)</pre>
      <h3>JavaScript</h3><pre>import OpenAI from "openai";
const client = new OpenAI({ baseURL: "${esc(base)}", apiKey: "sk-myllm-…" });
const reply = await client.chat.completions.create({ model: "my-assistant", messages: [{ role: "user", content: "Hi!" }] });</pre>
      <h3>curl (streaming)</h3><pre>curl -N ${esc(base)}/chat/completions -H "Authorization: Bearer sk-myllm-…" \\
  -H "Content-Type: application/json" -d '{"model":"my-assistant","stream":true,"messages":[{"role":"user","content":"Hi!"}]}'</pre>
      <p class="muted small">Also works with Open WebUI, LibreChat, Continue, n8n, LangChain, LlamaIndex… anything that speaks the OpenAI API.</p>
    </div>`;
  $("#key-form").onsubmit = async (e) => {
    e.preventDefault();
    const k = await guard(() => api("/api/keys", { body: formData(e.target) }));
    if (!k) return;
    $("#new-key").innerHTML = `<div class="secret" style="margin-top:12px"><code id="secret">${esc(k.key)}</code>
      <button class="btn small" id="copy">Copy</button></div><p class="small muted">${esc(k.note)}</p>`;
    $("#copy").onclick = () => navigator.clipboard?.writeText(k.key).then(() => toast("Copied"));
    e.target.reset();
  };
  $$("[data-revoke]").forEach((b) => b.onclick = async () => {
    if (!confirm("Revoke this key? Apps using it will stop working.")) return;
    await guard(() => api(`/api/keys/${b.dataset.revoke}`, { method: "DELETE" }), "Revoked");
    route();
  });
};

// ------------------------------------------------------------------ usage
routes.usage = async (_param, params) => {
  const days = Number(params.get("days") || 7);
  const live = pageGuard();
  const u = await api(`/api/usage?days=${days}`);
  live();
  const maxDay = Math.max(1, ...u.by_day.map((d) => d.requests));
  view().innerHTML = `
    ${pageHead("Usage", "Every request through the API and the playground.",
      `<select id="days">${[1, 7, 30, 90, 365].map((d) => `<option value="${d}" ${d === days ? "selected" : ""}>Last ${d} day${d > 1 ? "s" : ""}</option>`).join("")}</select>`)}
    <div class="grid cols-4">
      ${[["Requests", fmt.num(u.totals.requests)], ["Prompt tokens", fmt.num(u.totals.prompt_tokens)],
         ["Completion tokens", fmt.num(u.totals.completion_tokens)], ["Errors", fmt.num(u.totals.errors)]]
        .map(([l, v]) => `<div class="card stat"><div class="label">${l}</div><div class="value">${v}</div></div>`).join("")}
    </div>
    <div class="card" style="margin-top:16px"><h2>Per day</h2>${u.by_day.length ? `<div class="bars">${u.by_day.map((d) =>
      `<div style="height:${(d.requests / maxDay) * 100}%" data-tip="${esc(d.day)}: ${d.requests} req, ${fmt.num(d.tokens)} tok"></div>`).join("")}</div>` : empty("No data.")}</div>
    <div class="card"><h2>Per model</h2>${u.by_model.length ? `<div class="table-wrap"><table>
      <tr><th>Model</th><th class="num">Requests</th><th class="num">Prompt tok.</th><th class="num">Completion tok.</th><th class="num">Avg latency</th></tr>
      ${u.by_model.map((m) => `<tr><td><b>${esc(m.model)}</b></td><td class="num">${fmt.num(m.requests)}</td><td class="num">${fmt.num(m.prompt_tokens)}</td>
        <td class="num">${fmt.num(m.completion_tokens)}</td><td class="num">${fmt.num(m.avg_latency_ms)} ms</td></tr>`).join("")}
    </table></div>` : empty("No data.")}</div>`;
  $("#days").onchange = (e) => { location.hash = `#/usage?days=${e.target.value}`; };
};

// ------------------------------------------------------------------ boot
function applyTheme(theme) {
  if (theme) document.documentElement.dataset.theme = theme; else delete document.documentElement.dataset.theme;
}
(() => {
  let theme = null;
  try { theme = localStorage.getItem("myllm_theme"); } catch (_) { /* ignore */ }
  applyTheme(theme);
  $("#theme-toggle").onclick = () => {
    const dark = document.documentElement.dataset.theme === "dark" ||
      (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
    const next = dark ? "light" : "dark";
    applyTheme(next); store("myllm_theme", next);
  };
  $("#logout").onclick = logout;
  $("#login-form").onsubmit = async (e) => {
    e.preventDefault();
    $("#login-error").textContent = "";
    try { await login($("#login-token").value.trim()); } catch (err) { $("#login-error").textContent = err.message; }
  };
  window.addEventListener("hashchange", route);
  if (S.token) login(S.token).catch(() => logout()); else logout();
})();
