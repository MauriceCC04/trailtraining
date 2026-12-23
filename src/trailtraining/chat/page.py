"""The chat window. One self-contained page: no libraries, no outside requests.

The hosted app reuses PALETTE and DRAWING_JS, so both look and render answers the same.
"""

PALETTE = r""":root{color-scheme:light dark;
  --paper:#f4f7f5;--panel:#e6eeea;--line:#c9d6cf;--ink:#15251e;--muted:#52675d;
  --forest:#1e6b4b;--route:#a81f68;--raised:#ffffff;--warn:#fdf0d2;--warn-ink:#5a4208}
@media (prefers-color-scheme:dark){:root{
  --paper:#14261f;--panel:#1b3129;--line:#335247;--ink:#e6f0ea;--muted:#a3b9ae;
  --forest:#74cba1;--route:#f38cc0;--raised:#203a30;--warn:#4a3b16;--warn-ink:#f7e3b0}}
"""

DRAWING_JS = r"""function el(tag, cls, text){
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}
/* Answers are drawn with textContent only, so nothing in them can run as code. */
function inline(parent, text){
  const re = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*\s][^*]*\*)/g;
  let last = 0;
  for (const m of text.matchAll(re)){
    parent.append(text.slice(last, m.index));
    const t = m[0];
    if (t[0] === "`") parent.append(el("code", "", t.slice(1, -1)));
    else if (t.startsWith("**")) parent.append(el("strong", "", t.slice(2, -2)));
    else parent.append(el("em", "", t.slice(1, -1)));
    last = m.index + t.length;
  }
  parent.append(text.slice(last));
}
const cells = row => row.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
function markdown(target, source){
  target.replaceChildren();
  const lines = source.split("\n");
  let i = 0;
  while (i < lines.length){
    const line = lines[i];
    if (!line.trim()){ i++; continue; }
    if (line.startsWith("```")){
      const code = [];
      for (i++; i < lines.length && !lines[i].startsWith("```"); i++) code.push(lines[i]);
      i++;
      const pre = el("pre"); pre.append(el("code", "", code.join("\n"))); target.append(pre);
      continue;
    }
    const head = line.match(/^(#{1,6})\s+(.*)/);
    if (head){
      const h = el(head[1].length < 3 ? "h2" : "h3"); inline(h, head[2]); target.append(h); i++; continue;
    }
    if (line.includes("|") && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1] || "")){
      const wrap = el("div", "tablewrap"), table = el("table"), hr = el("tr");
      for (const c of cells(line)){ const th = el("th"); inline(th, c); hr.append(th); }
      table.append(hr);
      for (i += 2; i < lines.length && lines[i].includes("|"); i++){
        const tr = el("tr");
        for (const c of cells(lines[i])){ const td = el("td"); inline(td, c); tr.append(td); }
        table.append(tr);
      }
      wrap.append(table); target.append(wrap); continue;
    }
    const item = /^\s*([-*•]|\d+[.)])\s+(.*)/;
    if (item.test(line)){
      const list = el(/^\s*\d/.test(line) ? "ol" : "ul");
      while (i < lines.length && lines[i].trim()){
        const m = lines[i].match(item);
        if (m){ const li = el("li"); inline(li, m[2]); list.append(li); }
        else if (list.lastChild) { list.lastChild.append(" "); inline(list.lastChild, lines[i].trim()); }
        i++;
      }
      target.append(list); continue;
    }
    const para = [];
    while (i < lines.length && lines[i].trim() && !/^(#{1,6}\s|```)/.test(lines[i]) && !(para.length && item.test(lines[i]))
           && !(para.length && lines[i].includes("|") && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1] || ""))) para.push(lines[i++]);
    const p = el("p"); inline(p, para.join(" ")); target.append(p);
  }
}

function drawRidge(weeks){
  const svg = $("ridge");
  const show = weeks.length >= 4;
  svg.style.display = show ? "" : "none";
  $("ridgenote").hidden = !show;
  if (!show) return;
  const max = Math.max(...weeks.map(w => w.hours), 1), step = 1000 / (weeks.length - 1);
  const pts = weeks.map((w, i) => [i * step, 140 - 122 * w.hours / max]);
  const curve = (dy, squeeze) => {
    const q = pts.map(([x, y]) => [x, 146 - (146 - y) * squeeze + dy]);
    let d = "M" + q[0].join(",");
    for (let i = 1; i < q.length; i++){
      const mid = (q[i - 1][0] + q[i][0]) / 2;
      d += ` C${mid},${q[i - 1][1]} ${mid},${q[i][1]} ${q[i].join(",")}`;
    }
    return d;
  };
  const add = (cls, d) => {
    const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
    p.setAttribute("class", cls); p.setAttribute("d", d); svg.append(p);
  };
  svg.replaceChildren();
  add("fill", curve(0, 1) + " L1000,150 L0,150 Z");
  for (const s of [.75, .5, .25]) add("contour", curve(0, s));
  add("top", curve(0, 1));
  const best = weeks.reduce((a, b) => b.hours > a.hours ? b : a);
  const note = `Your last ${weeks.length} full weeks. The highest point is ${best.hours} hours, in the week of ${best.label}.`;
  $("ridgenote").textContent = note;
  svg.setAttribute("aria-label", note);
}

"""

PAGE = (
    r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TrailTraining chat</title>
<style nonce="__NONCE__">
"""
    + PALETTE
    + r"""*{box-sizing:border-box}
[hidden]{display:none!important}
html,body{height:100%;margin:0}
body{display:grid;grid-template-columns:260px minmax(0,1fr);background:var(--paper);color:var(--ink);
  font:16px/1.55 "Avenir Next",Avenir,"Segoe UI","Noto Sans",system-ui,sans-serif}
button,textarea{font:inherit;color:inherit}
button{cursor:pointer}
:focus-visible{outline:2px solid var(--route);outline-offset:2px}

.side{background:var(--panel);border-right:1px solid var(--line);display:flex;flex-direction:column;
  min-height:0;padding:20px 12px 16px}
.who{margin:0 8px 16px;font-size:19px;font-weight:600;line-height:1.25}
.who small{display:block;font-size:13px;font-weight:400;color:var(--muted);margin-top:2px}
.new{text-align:left;background:var(--forest);color:var(--paper);border:0;border-radius:6px;
  padding:9px 12px;font-weight:600;margin:0 0 14px}
.chats{list-style:none;margin:0;padding:0;overflow:auto;flex:1;min-height:0}
.chats li{display:flex;align-items:center;border-radius:6px}
.chats li.on{background:var(--paper)}
.chats .open{flex:1;min-width:0;background:none;border:0;text-align:left;padding:7px 8px;font-size:14px;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.chats .del{background:none;border:0;color:var(--muted);padding:6px 9px;opacity:0;font-size:13px}
.chats li:hover .del,.chats .del:focus-visible{opacity:1}
@media (hover:none){.chats .del{opacity:1}}
.fine{font-size:12.5px;line-height:1.45;color:var(--muted);margin:14px 8px 0;overflow-wrap:anywhere}

main{display:flex;flex-direction:column;min-width:0;height:100vh;height:100dvh}
.scroll{flex:1;overflow:auto;min-height:0}
.col{width:100%;max-width:760px;margin:0 auto;padding:0 24px}
.menu{display:none}

.ridge{display:block;width:100%;height:150px;margin-top:24px}
.ridge .fill{fill:var(--forest);opacity:.16}
.ridge .top{fill:none;stroke:var(--forest);stroke-width:2;vector-effect:non-scaling-stroke;stroke-linejoin:round}
.ridge .contour{fill:none;stroke:var(--forest);stroke-width:1;vector-effect:non-scaling-stroke;opacity:.35}
.ridgenote{font-size:13px;color:var(--muted);margin:8px 0 0}
h1{font-size:30px;line-height:1.2;font-weight:600;margin:34px 0 18px;letter-spacing:-.01em}
.asks{list-style:none;margin:0 0 32px;padding:0;border-top:1px solid var(--line)}
.asks button{width:100%;text-align:left;background:none;border:0;border-bottom:1px solid var(--line);
  padding:12px 4px}
.asks button:hover{color:var(--route)}
.notice{background:var(--warn);color:var(--warn-ink);border-radius:6px;padding:11px 14px;font-size:14.5px;margin:18px 0 0}

.log{padding-top:28px;padding-bottom:20px}
.q{margin:0 0 18px auto;width:fit-content;max-width:85%;background:var(--panel);border-radius:14px 14px 3px 14px;
  padding:10px 15px;white-space:pre-wrap;overflow-wrap:anywhere}
.a{margin:0 0 34px;overflow-wrap:anywhere}
.a>*:first-child{margin-top:0}
.a p,.a ul,.a ol{margin:0 0 12px}
.a ul,.a ol{padding-left:22px}
.a li{margin:3px 0}
.a h2,.a h3{font-size:17px;font-weight:600;margin:20px 0 6px}
.a code{font:14px ui-monospace,Menlo,Consolas,monospace;background:var(--panel);padding:1px 5px;border-radius:4px}
.a pre{background:var(--panel);padding:12px 14px;border-radius:6px;overflow:auto;margin:0 0 12px}
.a pre code{padding:0;background:none}
.tablewrap{overflow-x:auto;margin:0 0 14px}
.a table{border-collapse:collapse;font-size:15px;font-variant-numeric:tabular-nums}
.a th,.a td{text-align:left;padding:6px 18px 6px 0;border-bottom:1px solid var(--line);vertical-align:top}
.a th{font-weight:600}
.looked{font-size:13.5px;color:var(--muted);margin:0 0 10px;padding-left:12px;border-left:3px solid var(--route)}
.err{background:var(--warn);color:var(--warn-ink);border-radius:6px;padding:11px 14px;margin:0 0 24px}
.err p{margin:0}

form.col{padding-top:12px;padding-bottom:14px}
.box{display:flex;gap:10px;align-items:flex-end;background:var(--raised);border:1px solid var(--line);
  border-radius:12px;padding:8px 8px 8px 14px}
textarea::placeholder{color:var(--muted);opacity:1}
textarea:focus-visible{outline:0}
.box:has(textarea:focus-visible){border-color:var(--route)}
textarea{flex:1;resize:none;border:0;background:none;outline:0;padding:6px 0;max-height:200px;min-height:36px;line-height:24px}
.send{background:var(--route);color:var(--paper);border:0;border-radius:8px;padding:8px 16px;font-weight:600}
.send:disabled{background:var(--panel);color:var(--muted);cursor:default}
.hint{font-size:12.5px;color:var(--muted);margin:7px 2px 0;min-height:18px}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}

@media (max-width:760px){
  body{grid-template-columns:minmax(0,1fr)}
  .side{position:fixed;inset:0 20% 0 0;z-index:2;transform:translateX(-100%);visibility:hidden}
  .side.show{transform:none;visibility:visible;box-shadow:0 0 0 100vw rgb(0 0 0/.35)}
  .menu{display:block;align-self:flex-start;margin:10px 16px 0;background:none;border:1px solid var(--line);border-radius:6px;padding:6px 12px}
  .col{padding:0 16px}
  h1{font-size:25px;margin-top:24px}
  .ridge{height:110px}
}
</style>
</head>
<body>
<nav class="side" id="side" aria-label="Chats">
  <p class="who"><span id="who">TrailTraining</span><small id="through"></small></p>
  <button class="new" id="new" type="button">New chat</button>
  <ul class="chats" id="chats"></ul>
  <p class="fine" id="fine"></p>
</nav>
<main>
  <button class="menu" id="menu" type="button" aria-controls="side" aria-expanded="false">Chats</button>
  <div class="scroll" id="scroll">
    <section id="start" class="col" hidden>
      <svg class="ridge" id="ridge" viewBox="0 0 1000 150" preserveAspectRatio="none" role="img"></svg>
      <p class="ridgenote" id="ridgenote"></p>
      <p class="notice" id="notice" hidden></p>
      <h1>What do you want to know about your training?</h1>
      <ul class="asks" id="asks"></ul>
    </section>
    <section id="log" class="col log" hidden></section>
  </div>
  <form id="form" class="col">
    <div class="box">
      <label class="sr" for="text">Your question</label>
      <textarea id="text" rows="1" placeholder="Ask about a run, a block, your plan or your race" maxlength="8000"></textarea>
      <button class="send" id="send" type="submit" disabled>Ask</button>
    </div>
    <p class="hint" id="hint" role="status"></p>
  </form>
</main>
<script nonce="__NONCE__">
"use strict";
const $ = id => document.getElementById(id);
const key = location.hash.slice(1);
let state = null, chatId = null, stopper = null;

async function api(path, options = {}){
  const res = await fetch(path, {...options, headers: {"X-Key": key, "Content-Type": "application/json"}});
  if (!res.ok) throw new Error(res.status === 403
    ? "This window has expired. Run trailtraining chat again and use the new link."
    : "Something went wrong (" + res.status + ").");
  return res;
}

"""
    + DRAWING_JS
    + r"""function drawChats(){
  $("chats").replaceChildren(...state.chats.map(c => {
    const li = el("li", c.id === chatId ? "on" : "");
    const open = el("button", "open", c.title), del = el("button", "del", "Delete");
    open.type = del.type = "button";
    open.title = c.title;
    del.setAttribute("aria-label", "Delete chat: " + c.title);
    open.onclick = () => openChat(c.id);
    del.onclick = async () => {
      if (!confirm("Delete this chat?")) return;
      await api("/api/delete", {method: "POST", body: JSON.stringify({chat_id: c.id})});
      state.chats = state.chats.filter(x => x.id !== c.id);
      if (c.id === chatId) newChat(); else drawChats();
    };
    li.append(open, del);
    return li;
  }));
}
function closeMenu(){ $("side").classList.remove("show"); $("menu").setAttribute("aria-expanded", "false"); }
function newChat(){
  if (stopper) stopper.abort();
  chatId = null; $("log").replaceChildren(); $("log").hidden = true; $("start").hidden = false;
  drawChats(); closeMenu(); $("text").focus();
}
function looked(items){ return el("p", "looked", "Checked " + items.join("; ")); }
function addAnswer(text, lookups){
  const box = el("article");
  if (lookups && lookups.length) box.append(looked(lookups));
  const a = el("div", "a"); markdown(a, text); box.append(a);
  $("log").append(box);
}
async function openChat(id){
  if (stopper) stopper.abort();
  const chat = await (await api("/api/chat?id=" + encodeURIComponent(id))).json();
  chatId = id; $("start").hidden = true; $("log").hidden = false; $("log").replaceChildren();
  for (const m of chat.messages)
    if (m.role === "user") $("log").append(el("div", "q", m.content)); else addAnswer(m.content, m.lookups);
  drawChats(); closeMenu(); $("scroll").scrollTop = $("scroll").scrollHeight;
}

function busy(on){
  $("send").textContent = on ? "Stop" : "Ask";
  $("send").disabled = !on && !$("text").value.trim();
}
async function ask(question){
  $("start").hidden = true; $("log").hidden = false;
  $("log").append(el("div", "q", question));
  const box = el("article"), a = el("div", "a"), found = [];
  let note = null, text = "", finished = false;
  box.append(a); $("log").append(box);
  const scroller = $("scroll");
  scroller.scrollTop = scroller.scrollHeight;
  const follow = () => { if (scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 140) scroller.scrollTop = scroller.scrollHeight; };
  const mine = stopper = new AbortController();
  busy(true); $("hint").textContent = "Thinking";
  const fail = (msg, more) => {
    const e = el("div", "err"); e.setAttribute("role", "alert"); e.append(el("p", "", msg));
    if (more) e.append(el("p", "", more));
    box.append(e); $("text").value = $("text").value || question;
  };
  try {
    const res = await api("/api/ask", {method: "POST", signal: mine.signal, body: JSON.stringify({chat_id: chatId, question})});
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let rest = "";
    for (;;){
      const {value, done} = await reader.read();
      if (done) break;
      rest += value;
      const lines = rest.split("\n"); rest = lines.pop();
      for (const line of lines){
        if (!line) continue;
        const ev = JSON.parse(line);
        if (ev.type === "lookup"){
          if (!found.includes(ev.text)) found.push(ev.text);
          const next = looked(found);
          if (note) note.replaceWith(next); else box.prepend(next);
          note = next; $("hint").textContent = "Checking " + ev.text;
        } else if (ev.type === "delta"){
          text += ev.text; markdown(a, text); $("hint").textContent = "Writing";
        } else if (ev.type === "done"){
          finished = true; markdown(a, ev.text); chatId = ev.chat_id; state.chats = ev.chats; drawChats();
          $("hint").textContent = ev.cost_usd == null ? "" : "This answer cost $" + ev.cost_usd.toFixed(ev.cost_usd < .01 ? 4 : 2);
        } else if (ev.type === "error"){ finished = true; $("hint").textContent = ""; fail(ev.message, ev.hint); }
        follow();
      }
    }
    if (!finished) fail("The answer stopped early.", "Check that trailtraining chat is still running in your terminal.");
  } catch (err){
    $("hint").textContent = "";
    if (err.name === "AbortError") box.append(el("p", "looked", "Stopped. This answer wasn't saved."));
    else fail(err instanceof TypeError ? "The chat isn't running any more. Start it again with trailtraining chat." : err.message);
  } finally {
    if (stopper === mine) stopper = null;
    busy(!!stopper); follow();
  }
}

const box = $("text");
function grow(){ box.style.height = "auto"; box.style.height = box.scrollHeight + "px"; if (!stopper) busy(false); }
box.addEventListener("input", grow);
box.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing){ e.preventDefault(); if (!stopper) $("form").requestSubmit(); }
});
$("form").addEventListener("submit", e => {
  e.preventDefault();
  if (stopper){ stopper.abort(); return; }
  const q = box.value.trim();
  if (!q) return;
  box.value = ""; grow(); ask(q);
});
$("new").onclick = newChat;
$("menu").onclick = () => $("menu").setAttribute("aria-expanded", String($("side").classList.toggle("show")));
document.addEventListener("keydown", e => { if (e.key === "Escape") closeMenu(); });
document.addEventListener("click", e => { if (!$("side").contains(e.target) && e.target !== $("menu")) closeMenu(); });

(async () => {
  try {
    state = await (await api("/api/state")).json();
    $("who").textContent = state.who;
    $("through").textContent = state.through;
    $("fine").textContent = `Answers come from ${state.model}. Your questions, and the training data needed to answer them, are sent to it through OpenRouter.`;
    $("notice").textContent = state.notice; $("notice").hidden = !state.notice;
    $("asks").replaceChildren(...state.suggestions.map(q => {
      const li = el("li"), b = el("button", "", q); b.type = "button"; b.onclick = () => { if (!stopper) ask(q); };
      li.append(b); return li;
    }));
    drawRidge(state.weeks); newChat();
  } catch (err){
    $("start").hidden = false; $("ridge").style.display = "none"; $("asks").hidden = true;
    $("notice").textContent = err.message; $("notice").hidden = false; box.disabled = true;
  }
})();
</script>
</body>
</html>
"""
)
