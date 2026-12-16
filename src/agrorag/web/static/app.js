"use strict";
const $ = id => document.getElementById(id);
const form = $("query-form"), question = $("question"), submit = $("submit");
const entries = [];
let active = null, busy = false, timer = null, toastTimer = null, checking = false;
let sourcesOpen = false;
function showSources(open) {
  sourcesOpen = open;
  $("evidence-panel").hidden = !open;
  $("workspace").classList.toggle("sources-closed", !open);
  $("toggle-sources").setAttribute("aria-expanded", String(open));
  $("toggle-sources").textContent = open ? "Ocultar fontes" : "Fontes";
}
function filterSources(filter) {
  $("filter-cited").setAttribute("aria-pressed", String(filter === "cited"));
  $("filter-all").setAttribute("aria-pressed", String(filter === "all"));
  document.querySelectorAll(".source").forEach(node => {
    node.hidden = filter === "cited" && node.dataset.cited !== "true";
  });
}
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const dark = theme === "dark";
  $("toggle-theme").textContent = dark ? "Modo claro" : "Modo escuro";
  $("toggle-theme").setAttribute("aria-pressed", String(dark));
  try { localStorage.setItem("agrorag-theme", theme); } catch { /* theme still works */ }
}
function loadTheme() {
  let theme;
  try { theme = localStorage.getItem("agrorag-theme"); } catch { /* use system */ }
  setTheme(theme === "dark" || theme === "light" ? theme :
    matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
}
function exportAnswer(value) {
  const url = URL.createObjectURL(new Blob([value], {type:"text/markdown;charset=utf-8"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "agrorag-consulta.md";
  document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  notify("Resposta exportada.");
}
const text = (value) => typeof value === "string" ? value : "";
const arr = (value) => Array.isArray(value) ? value : [];
function el(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = String(value);
  if (className) node.className = className;
  return node;
}
function button(value, handler, className) {
  const node = el("button", value, className);
  node.type = "button";
  node.addEventListener("click", handler);
  return node;
}
function notify(message) {
  clearTimeout(toastTimer);
  $("toast").textContent = message;
  $("toast").hidden = false;
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, 3000);
}
async function copy(value) {
  try {
    await navigator.clipboard.writeText(value);
    notify("Copiado.");
  } catch {
    notify("Não foi possível copiar. Selecione o texto manualmente.");
  }
}
function count() {
  $("character-count").textContent = question.value.length + " / 4000";
  submit.disabled = busy || !question.value.trim();
}
function setBusy(value) {
  busy = value;
  question.disabled = busy;
  $("new-query").disabled = busy;
  $("clear-history").disabled = busy || !entries.length;
  document.querySelectorAll(".history-item, .suggestion-grid button").forEach(node => { node.disabled = busy; });
  $("loading").hidden = !value;
  submit.textContent = busy ? "Consultando…" : "Consultar ↗";
  count();
}
function setConnection(status, label) {
  $("connection").className = "connection " + status;
  $("connection-text").textContent = label;
}
function kv(container, label, value) {
  container.append(el("dt", label), el("dd", value));
}
async function checkConnection() {
  if (checking) return;
  checking = true;
  $("connection").disabled = true;
  setConnection("checking", "Verificando API");
  try {
    const [ready, config] = await Promise.all([
      fetch("/ready", {cache:"no-store"}), fetch("/v1/config", {cache:"no-store"})
    ]);
    const readiness = await ready.json();
    const isReady = ready.ok && readiness.status === "ready";
    setConnection(isReady ? "online" : "offline", isReady ? "API disponível" : "API não pronta");
    if (config.ok) {
      const cfg = await config.json(), list = $("config-list");
      list.replaceChildren();
      if (typeof readiness.points_verified_at_startup === "number") kv(list, "Chunks verificados", readiness.points_verified_at_startup);
      if (cfg.strategy) kv(list, "Chunking", cfg.strategy);
      if (typeof cfg.top_k === "number") kv(list, "Top-k", cfg.top_k);
      if (typeof cfg.dense_weight === "number" && typeof cfg.sparse_weight === "number") {
        kv(list, "RRF denso / lexical", Math.round(cfg.dense_weight*100)+" / "+Math.round(cfg.sparse_weight*100));
      }
    } else {
      $("config-list").replaceChildren();
      kv($("config-list"), "Configuração", "Indisponível");
    }
  } catch {
    setConnection("offline", "API indisponível");
    $("config-list").replaceChildren();
    kv($("config-list"), "Configuração", "Indisponível");
  } finally {
    checking = false;
    $("connection").disabled = false;
  }
}
function pages(value) {
  const numbers = arr(value).filter(p => typeof p === "number");
  return numbers.length ? (numbers.length === 1 ? "p. " : "pp. ") + numbers.join(", ") : "Página não informada";
}
function dataSources(result) {
  const map = new Map();
  for (const source of arr(result.sources)) {
    if (!source || !source.chunk_id || map.has(source.chunk_id)) continue;
    map.set(source.chunk_id, {...source, quotes:[], cited:false});
  }
  for (const claim of arr(result.claims)) {
    for (const cite of arr(claim.citations)) {
      if (!cite || !cite.chunk_id) continue;
      if (!map.has(cite.chunk_id)) map.set(cite.chunk_id, {...cite, quotes:[], cited:false});
      const source = map.get(cite.chunk_id);
      source.cited = true;
      const quote = text(cite.quote);
      if (quote && !source.quotes.includes(quote)) source.quotes.push(quote);
    }
  }
  return [...map.values()].map((source, i) => ({...source, number:i+1}));
}
function emptyEvidence(message) {
  const empty = el("div", undefined, "empty-evidence");
  empty.append(el("span", "▤", "book-mark"), el("strong", message),
    el("p", "As fontes recuperadas aparecem aqui com suas páginas e citações."));
  $("evidence-list").replaceChildren(empty);
  $("source-count").textContent = "0";
  $("cited-count").textContent = "0";
  $("source-filters").hidden = true;
  $("diagnostics").hidden = true;
}
function focusSource(number) {
  const target = $("evidence-source-" + number);
  if (!target) return;
  showSources(true);
  if (target.hidden) filterSources("all");
  document.querySelectorAll(".source.selected").forEach(node => node.classList.remove("selected"));
  target.open = true; target.classList.add("selected");
  target.scrollIntoView({block:"nearest", behavior:"auto"});
  target.querySelector("summary").focus({preventScroll:true});
}
function renderEvidence(result, sources) {
  if (!sources.length) emptyEvidence("Nenhuma fonte retornada");
  else {
    const list = $("evidence-list");
    list.replaceChildren();
    $("source-count").textContent = String(sources.length);
    const citedCount = sources.filter(source => source.cited).length;
    $("cited-count").textContent = String(citedCount);
    $("source-filters").hidden = false;
    for (const source of sources) {
      const detail = el("details", undefined, "source");
      detail.id = "evidence-source-" + source.number;
      detail.dataset.cited = String(source.cited);
      const summary = el("summary");
      const labels = el("span");
      labels.append(el("span", text(source.document_id) || "Documento", "source-label"),
        el("span", pages(source.pages) + " · " + (source.cited ? "Citado" : "Recuperado"), "source-meta"));
      summary.append(el("span", "["+source.number+"]", "source-number"), labels);
      const body = el("div", undefined, "source-body");
      if (source.quotes.length) source.quotes.forEach(quote => body.append(el("blockquote", quote)));
      else body.append(el("p", "Este trecho foi recuperado, mas não possui citação nesta resposta."));
      if (typeof source.rank === "number") body.append(el("p", "Posição na busca: " + source.rank));
      if (typeof source.rrf_score === "number") body.append(el("p", "Score RRF: " + source.rrf_score.toFixed(5)));
      const chunk = el("p", "Chunk: " + text(source.chunk_id));
      body.append(chunk);
      detail.append(summary, body);
      list.append(detail);
    }
    filterSources(citedCount ? "cited" : "all");
  }
  const diag = $("diagnostics-list");
  diag.replaceChildren();
  if (result.model) kv(diag, "Modelo", result.model);
  if (typeof result.latency_ms?.total === "number") kv(diag, "Tempo total", (result.latency_ms.total/1000).toFixed(2)+" s");
  if (typeof result.latency_ms?.retrieval === "number") kv(diag, "Retrieval", result.latency_ms.retrieval.toFixed(1)+" ms");
  if (typeof result.usage?.generation_input === "number") kv(diag,"Tokens de entrada",result.usage.generation_input);
  if (typeof result.usage?.generation_output === "number") kv(diag,"Tokens de saída",result.usage.generation_output);
  if (result.trace_id) kv(diag,"Trace ID",result.trace_id);
  $("diagnostics").hidden = !diag.children.length;
  $("copy-trace").hidden = !result.trace_id;
}
function history() {
  const list = $("history");
  list.replaceChildren();
  if (!entries.length) list.append(el("p", "Suas consultas aparecerão aqui.", "history-empty"));
  entries.forEach(entry => {
    const node = button(entry.question, () => {
      if (busy) return;
      question.value = entry.question; count(); render(entry);
    }, "history-item" + (active === entry ? " active" : ""));
    node.title = entry.question;
    if (active === entry) node.setAttribute("aria-current", "true");
    node.append(el("small", entry.time));
    node.disabled = busy;
    list.append(node);
  });
  $("clear-history").disabled = busy || !entries.length;
}
function resetView(focus = true) {
  if (busy) return;
  active = null; question.value = ""; count();
  $("intro").hidden = false; $("suggestions").hidden = false;
  $("result").hidden = true; $("result").replaceChildren();
  emptyEvidence("Nenhuma fonte recuperada");
  showSources(false);
  history();
  if (focus) question.focus();
}
function render(entry, focus = false) {
  active = entry;
  $("intro").hidden = true; $("suggestions").hidden = true;
  const result = $("result");
  result.replaceChildren(); result.hidden = false;
  const payload = entry.result;
  const validAnswer = payload?.status === "answered";
  const abstained = payload?.status === "insufficient_evidence";
  const invalid = payload?.status === "invalid_response";
  const status = validAnswer ? "Resposta fundamentada" : abstained ? "Evidência insuficiente" : "Consulta não concluída";
  const top = el("div", undefined, "result-top");
  top.append(el("span", status, "result-status" + (validAnswer ? "" : abstained ? " warning" : " error")));
  const sources = payload ? dataSources({...payload, claims:validAnswer ? payload.claims : []}) : [];
  const byChunk = new Map(sources.map(s => [s.chunk_id, s.number]));
  if (validAnswer) {
    const clipboard = [entry.question, "", ...arr(payload.claims).map(c => text(c.text) + " " + arr(c.citations).map(cite =>
      "[" + (byChunk.get(cite.chunk_id) || "?") + "]").join(" ")), "", "Fontes citadas:",
      ...sources.filter(s=>s.cited).map(s=>"["+s.number+"] "+text(s.document_id)+" — "+pages(s.pages)+" · chunk "+text(s.chunk_id)+"\n"+s.quotes.join("\n"))].join("\n");
    const actions = el("div", undefined, "result-actions");
    actions.append(button("Copiar", () => copy(clipboard), "text-button"),
      button("Exportar .md", () => exportAnswer(clipboard), "text-button"));
    if (sources.length) actions.append(button("Ver fontes", () => {
      showSources(true); $("evidence-panel").scrollIntoView({block:"nearest"});
    }, "text-button"));
    top.append(actions);
  }
  result.append(top, el("h2", entry.question, "result-title"));
  if (validAnswer) {
    for (const claim of arr(payload.claims)) {
      const body = el("p", text(claim.text) + " ", "claim");
      const unique = new Set(arr(claim.citations).map(cite => byChunk.get(cite.chunk_id)).filter(Boolean));
      for (const n of unique) {
        const cite = button("["+n+"]", () => focusSource(n), "citation-button");
        cite.setAttribute("aria-label", "Abrir fonte "+n);
        body.append(cite, document.createTextNode(" "));
      }
      result.append(body);
    }
  } else {
    const reason = abstained ? text(payload.reason) || "O acervo não contém evidência suficiente para responder."
      : invalid ? "A resposta foi bloqueada porque não passou pela validação estrutural."
      : entry.error || "Não foi possível concluir a consulta. Verifique a API e tente novamente.";
    result.append(el("p", reason, "result-message"));
  }
  if (payload) { renderEvidence(payload,sources); showSources(sources.length > 0 || Boolean(payload.trace_id)); }
  else { emptyEvidence("Nenhuma fonte retornada"); showSources(false); }
  history();
  if (focus) result.focus({preventScroll:true});
}
async function ask(event) {
  event.preventDefault();
  const prompt = question.value.trim();
  if (busy || !prompt) return;
  $("intro").hidden = true; $("suggestions").hidden = true; $("result").hidden = true;
  active = null; emptyEvidence("Aguardando a recuperação");
  showSources(false);
  setBusy(true);
  const start = Date.now();
  $("elapsed").textContent = "0 s";
  timer = setInterval(()=>{$("elapsed").textContent = Math.floor((Date.now()-start)/1000)+" s";},500);
  const entry = {question:prompt, time:new Date().toLocaleTimeString("pt-BR",{hour:"2-digit",minute:"2-digit"}), result:null, error:""};
  try {
    const response = await fetch("/v1/query", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({question:prompt}), cache:"no-store"});
    const payload = await response.json();
    if ((response.ok && ["answered","insufficient_evidence"].includes(payload.status)) ||
        (response.status===502 && payload.status==="invalid_response")) entry.result = payload;
    else {
      entry.error = ({
        422:"A pergunta não é válida. Confira o texto informado.",
        429:"Outra consulta está em execução. Aguarde e tente novamente.",
        502:"A consulta falhou no serviço de geração ou recuperação.",
        503:"O AgroRAG ainda não está pronto. Verifique os serviços."
      })[response.status] || "A API retornou uma resposta inesperada.";
    }
  } catch {
    entry.error = "Não foi possível obter uma resposta da API. Verifique a conexão e tente novamente manualmente.";
    checkConnection();
  } finally {
    clearInterval(timer);
    setBusy(false);
    entries.unshift(entry);
    if (entries.length > 20) entries.pop();
    render(entry, true);
  }
}
form.addEventListener("submit", ask);
question.addEventListener("input", count);
$("new-query").addEventListener("click", ()=>resetView());
$("clear-history").addEventListener("click", ()=>{
  if (busy) return;
  entries.length = 0; resetView();
});
$("connection").addEventListener("click", checkConnection);
$("copy-trace").addEventListener("click", ()=>{ if(active?.result?.trace_id) copy(active.result.trace_id); });
document.querySelectorAll(".suggestion-grid button").forEach(node=>node.addEventListener("click",()=>{
  if (busy) return;
  question.value = node.dataset.question; count(); question.focus();
}));
$("toggle-theme").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
$("toggle-sources").addEventListener("click", () => showSources(!sourcesOpen));
$("close-sources").addEventListener("click", () => { showSources(false); $("toggle-sources").focus(); });
$("filter-cited").addEventListener("click", () => filterSources("cited"));
$("filter-all").addEventListener("click", () => filterSources("all"));
question.addEventListener("keydown", event => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !busy && question.value.trim()) {
    event.preventDefault();
    form.requestSubmit();
  }
});
document.addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k" && !busy) {
    event.preventDefault(); question.focus();
  }
});
loadTheme(); showSources(false); count(); checkConnection();
