"use strict";
const $ = id => document.getElementById(id);
const PAGES = ["plan", "chat", "settings"];
let state = null, chatId = null, reading = false, polling = 0, resetToken = "";

/* --- talking to the server --- */

class Refused extends Error {
  constructor(status, body){ super(body.error || "Something went wrong."); this.status = status; this.hint = body.hint || ""; }
}
async function api(method, path, body){
  let res;
  try {
    res = await fetch(path, {method, headers: body ? {"Content-Type": "application/json"} : {},
      body: body ? JSON.stringify(body) : undefined});
  } catch { throw new Refused(0, {error: "The app can't be reached.", hint: "Check your connection and try again."}); }
  if (res.ok) return res;
  const problem = new Refused(res.status, await res.json().catch(() => ({})));
  if (res.status === 401 && state){ state = null; resetView(); showDoor(); banner("You were signed out. Sign in again."); }
  throw problem;
}
const words = err => err instanceof Refused ? [err.message, err.hint].filter(Boolean).join(" ") : "Something went wrong.";
function banner(text){ $("banner").textContent = text; $("banner").hidden = !text; }

/* Run a form: button off while it works, problems shown inside it. */
function onSubmit(id, work){
  const form = $(id), err = form.querySelector(".err");
  form.addEventListener("submit", async e => {
    e.preventDefault();
    const button = form.querySelector("[type=submit]");
    button.disabled = true; err.hidden = true;
    try { await work(Object.fromEntries(new FormData(form)), form); }
    catch (problem){ err.textContent = words(problem); err.hidden = false; }
    finally { button.disabled = false; }
  });
}
function onClick(id, work){
  $(id).addEventListener("click", async () => {
    banner("");
    try { await work(); } catch (problem){ banner(words(problem)); }
  });
}
const zone = () => Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";

/* --- pages --- */

function show(id){
  for (const s of document.querySelectorAll("main > section")) s.hidden = s.id !== id;
  $("bar").hidden = !PAGES.includes(id);
  for (const a of document.querySelectorAll("[data-tab]"))
    if (a.dataset.tab === id) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
}
function showDoor(){ show("door"); }
function route(){
  if (!state) return;
  const page = location.hash.slice(1);
  show(PAGES.includes(page) ? page : "plan");
}
window.addEventListener("hashchange", () => { banner(""); route(); });

function resetView(){
  clearTimeout(polling); polling = 0; chatId = null;
  $("log").replaceChildren(); $("log").hidden = true; $("start").hidden = false; $("theplan").replaceChildren();
}

async function refresh(){
  state = await (await api("GET", "/api/me")).json();
  drawPlanPage(); drawChats(); drawSettings();
  if (state.job && state.job.status === "running") follow();
}

/* --- sign in --- */

function pick(signup){
  $("login").hidden = signup; $("signup").hidden = !signup;
  $("show-login").setAttribute("aria-pressed", String(!signup));
  $("show-signup").setAttribute("aria-pressed", String(signup));
}
$("show-login").onclick = () => pick(false);
$("show-signup").onclick = () => pick(true);

async function enter(){ banner(""); await refresh(); location.hash = "plan"; route(); }
onSubmit("login", async (data, form) => { await api("POST", "/api/login", data); form.reset(); await enter(); });
onSubmit("signup", async (data, form) => {
  await api("POST", "/api/signup", {...data, consent: data.consent === "on", timezone: zone()});
  form.reset(); await enter();
});
onSubmit("reset", async data => {
  await api("POST", "/api/reset", {token: resetToken, password: data.password});
  resetToken = ""; showDoor(); banner("Your password is changed. Sign in with the new one.");
});
onClick("logout", async () => { await api("POST", "/api/logout"); state = null; resetView(); showDoor(); });

/* --- plan --- */

const day = iso => new Date(iso.slice(0, 10) + "T12:00:00");
const nice = (iso, more = {}) => day(iso).toLocaleDateString("en-GB", {day: "numeric", month: "long", ...more});
function time(minutes){
  const h = Math.floor(minutes / 60), m = Math.round(minutes % 60);
  return h ? `${h} h${m ? " " + m : ""}` : `${m} min`;
}

function drawPlanPage(){
  const linked = !!state.connection;
  $("connect").hidden = linked;
  $("oauth").hidden = !state.can_use_oauth;
  $("keyform").hidden = !state.can_use_key;
  $("noway").hidden = state.can_use_oauth || state.can_use_key;
  drawRidge(state.weeks);
  const facts = [];
  if (state.activities){
    facts.push(`${state.activities} activities up to ${nice(state.last_activity)}, from ` +
      (state.sources.length ? state.sources.join(", ") + " through Intervals.icu." : "Intervals.icu."));
  } else if (linked && state.connection.last_synced_at) facts.push("Intervals.icu has no activities the app can use yet.");
  if (linked && state.connection.from_strava)
    facts.push(`Left out because they came through Strava: ${state.connection.from_strava}.`);
  $("sources").textContent = facts.join(" ");

  const form = $("planform");
  form.hidden = !linked;
  if (!form.contains(document.activeElement)){
    form.goal.value = state.goal; form.lifestyle_notes.value = state.lifestyle_notes;
    form.plan_days.value = String(state.plan_days);
  }
  $("planform-title").textContent = state.plan ? "Make a new plan" : "Make a plan";
  drawPlan();
  drawJob();
}

function drawPlan(){
  const box = $("theplan"), plan = state.plan;
  box.replaceChildren();
  if (!plan || !plan.days.length) return;
  const days = plan.days, first = days[0].date, last = days[days.length - 1].date;
  box.append(el("h1", "", `Your plan, ${nice(first)} to ${nice(last)}`));
  const t = plan.totals, sums = [];
  if (t.planned_moving_time_hours) sums.push(`${t.planned_moving_time_hours} hours`);
  if (t.planned_distance_km) sums.push(`${Math.round(t.planned_distance_km)} km`);
  if (t.planned_elevation_m) sums.push(`${Math.round(t.planned_elevation_m)} m of climbing`);
  const intro = [];
  if (plan.goal) intro.push(`For: ${plan.goal}.`.replace("..", "."));
  if (sums.length) intro.push(`${days.length > 7 ? "First week" : "This week"}: ${sums.join(", ")}.`);
  if (intro.length) box.append(el("p", "", intro.join(" ")));
  if (plan.readiness) box.append(el("p", "", plan.readiness));
  if (last < state.today) box.append(el("p", "notice", "This plan has ended. Make a new one below."));
  if (plan.broken_rules.length){
    const warn = el("div", "notice");
    warn.append(el("p", "", "This plan doesn't follow every training rule the app checks. Read these before you use it:"));
    const list = el("ul");
    for (const r of plan.broken_rules) list.append(el("li", "", r));
    warn.append(list); box.append(warn);
  }
  const list = el("ol", "days");
  for (const d of days){
    const li = el("li", [d.is_rest_day ? "rest" : "", d.date === state.today ? "today" : ""].join(" ").trim());
    li.append(el("span", "when", d.date === state.today ? "Today" : nice(d.date, {weekday: "short", month: "short"})));
    li.append(el("span", "name", d.title || (d.is_rest_day ? "Rest" : "Session")));
    li.append(el("span", "mins", d.duration_minutes ? time(d.duration_minutes) : ""));
    const more = el("div", "more");
    if (d.is_hard_day) more.append(el("p", "hard", "Hard session"));
    if (d.workout) more.append(el("p", "", d.workout));
    if (!d.is_rest_day){
      const how = [d.target_intensity, d.terrain].filter(Boolean).join(" · ");
      if (how) more.append(el("p", "fine", how));
    }
    if (d.purpose) more.append(el("p", "fine", d.purpose));
    li.append(more); list.append(li);
  }
  box.append(list);
  for (const [title, items] of [["Recovery", plan.recovery], ["Watch out for", plan.risks], ["About the data", plan.notes]]){
    if (!items.length) continue;
    box.append(el("h2", "", title));
    const ul = el("ul");
    for (const item of items) ul.append(el("li", "", item));
    box.append(ul);
  }
}

function drawJob(){
  const job = state.job, on = !!job && job.status === "running";
  $("progress").hidden = !on;
  $("step").textContent = on ? job.step || "Starting" : "";
  $("planform").querySelector("[type=submit]").disabled = on;
  $("sync").disabled = on || !state.connection;
  const failed = !!job && job.status === "failed";
  $("joberror").hidden = !failed;
  $("joberror").textContent = failed ? [job.error, job.hint].filter(Boolean).join(" ") : "";
}
function follow(){
  if (polling) return;
  const look = async () => {
    try {
      state.job = await (await api("GET", "/api/job")).json();
      drawJob();
      if (state.job && state.job.status === "running"){ polling = setTimeout(look, 2000); return; }
      polling = 0;
      await refresh();
    } catch (problem){
      if (!state) return;
      if (problem instanceof Refused && problem.status === 0) polling = setTimeout(look, 5000);
      else { polling = 0; banner(words(problem)); }
    }
  };
  polling = setTimeout(look, 500);
}
async function work(path){
  await api("POST", path);
  state.job = {status: "running", step: "Starting"}; drawJob(); follow();
}
onSubmit("planform", async data => {
  await api("PUT", "/api/profile", {...data, plan_days: Number(data.plan_days), timezone: zone()});
  await work("/api/plan");
  $("progress").scrollIntoView({block: "center"});
});
onClick("sync", async () => { await work("/api/sync"); location.hash = "plan"; });
onClick("stopjob", async () => { await api("POST", "/api/stop"); });

/* --- connecting --- */

onClick("oauth", async () => { location.assign((await (await api("POST", "/api/connect/oauth")).json()).url); });
onSubmit("keyform", async (data, form) => {
  await api("POST", "/api/connect/key", {api_key: data.api_key.trim()});
  form.reset(); await refresh(); await work("/api/sync");
});
onClick("disconnect", async () => {
  if (!confirm("Disconnect Intervals.icu? Data already in the app stays until you delete it.")) return;
  await api("POST", "/api/disconnect"); await refresh();
});

/* --- settings --- */

function drawSettings(){
  const c = state.connection;
  $("disconnect").disabled = !c; $("sync").disabled = !c || (state.job && state.job.status === "running");
  $("conn").textContent = !c ? "Not connected. You can connect on the Plan page."
    : `Connected${c.athlete_name ? " to " + c.athlete_name : ""}. ` + (c.last_synced_at
      ? "Last updated " + new Date(c.last_synced_at).toLocaleString("en-GB", {day: "numeric", month: "long", hour: "2-digit", minute: "2-digit"}) + "."
      : "Not updated yet.");
  $("meter").max = state.limit || 1; $("meter").value = Math.min(state.spent, state.limit);
  $("spent").textContent = `$${state.spent.toFixed(2)} of $${state.limit.toFixed(2)}. Plans and answers stop at the limit and start again on the 1st.`;
  $("meter").setAttribute("aria-label", "AI use this month");
  $("email").textContent = `Signed in as ${state.email}.`;
}
const DELETES = {
  data: ["Delete your training data?", "This removes your activities, sleep and heart-rate data, plans, chats, goal and the Intervals.icu connection. Your account stays.", "Delete my training data"],
  account: ["Delete your account?", "This removes your account and everything in it.", "Delete my account"],
};
let deleting = "";
for (const b of document.querySelectorAll("[data-delete]")) b.onclick = () => {
  deleting = b.dataset.delete;
  const [title, text, go] = DELETES[deleting];
  $("confirm-title").textContent = title; $("confirm-text").textContent = text; $("confirm-go").textContent = go;
  $("confirmform").reset(); $("confirmform").querySelector(".err").hidden = true; $("confirm").showModal();
};
$("confirm-no").onclick = () => $("confirm").close();
onSubmit("confirmform", async data => {
  await api("POST", "/api/delete-" + deleting, data);
  $("confirm").close(); resetView();
  if (deleting === "account"){ state = null; showDoor(); banner("Your account and data are deleted."); }
  else { await refresh(); location.hash = "plan"; banner("Your training data is deleted."); }
});

/* --- chat --- */

const text = $("text"), scroller = $("scroll");
const looked = items => el("p", "looked", "Checked " + items.join("; "));
function drawChats(){
  $("nodata").hidden = state.activities > 0;
  $("asks").replaceChildren(...state.suggestions.map(q => {
    const li = el("li"), b = el("button", "", q); b.type = "button"; b.onclick = () => { if (!reading) ask(q); };
    li.append(b); return li;
  }));
  $("chats").replaceChildren(...state.chats.map(c => {
    const li = el("li", c.id === chatId ? "on" : "");
    const open = el("button", "open", c.title), del = el("button", "del", "Delete");
    open.type = del.type = "button"; open.title = c.title;
    del.setAttribute("aria-label", "Delete chat: " + c.title);
    open.onclick = () => openChat(c.id).catch(p => banner(words(p)));
    del.onclick = async () => {
      if (!confirm("Delete this chat?")) return;
      try {
        await api("DELETE", "/api/chats/" + c.id);
        state.chats = state.chats.filter(x => x.id !== c.id);
        if (c.id === chatId) newChat(); else drawChats();
      } catch (problem){ banner(words(problem)); }
    };
    li.append(open, del); return li;
  }));
  if (!reading) $("hint").textContent = `Answers come from ${state.model} and can be wrong. This isn't medical advice.`;
}
function newChat(){
  if (reading) return;
  chatId = null; $("log").replaceChildren(); $("log").hidden = true; $("start").hidden = false; drawChats();
}
$("new").onclick = newChat;
async function openChat(id){
  if (reading) return;
  const {messages} = await (await api("GET", "/api/chats/" + id)).json();
  chatId = id; $("start").hidden = true; $("log").hidden = false; $("log").replaceChildren();
  for (const m of messages){
    if (m.role === "user"){ $("log").append(el("div", "q", m.content)); continue; }
    const box = el("article"), a = el("div", "a");
    if (m.lookups.length) box.append(looked(m.lookups));
    markdown(a, m.content); box.append(a); $("log").append(box);
  }
  if (matchMedia("(max-width:760px)").matches) $("earlier").open = false;
  drawChats(); scroller.scrollTop = scroller.scrollHeight;
}
function busy(){
  $("send").textContent = reading ? "Stop" : "Ask";
  $("send").disabled = !reading && !text.value.trim();
}
async function ask(question){
  reading = true; busy(); banner("");
  $("start").hidden = true; $("log").hidden = false;
  $("log").append(el("div", "q", question));
  const box = el("article"), a = el("div", "a"), found = [];
  let note = null, answer = "", ended = false;
  box.append(a); $("log").append(box); scroller.scrollTop = scroller.scrollHeight;
  $("hint").textContent = "Thinking";
  const near = () => { if (scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 140) scroller.scrollTop = scroller.scrollHeight; };
  const fail = message => {
    const e = el("div", "err"); e.setAttribute("role", "alert"); e.append(el("p", "", message));
    box.append(e); if (!text.value) text.value = question;
  };
  try {
    const res = await api("POST", "/api/ask", {question, chat_id: chatId});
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
        } else if (ev.type === "delta"){ answer += ev.text; markdown(a, answer); $("hint").textContent = "Writing"; }
        else if (ev.type === "done"){ ended = true; markdown(a, ev.text); chatId = ev.chat_id; }
        else if (ev.type === "stopped"){ ended = true; box.append(el("p", "looked", "Stopped. This answer wasn't saved.")); }
        else if (ev.type === "error"){ ended = true; fail([ev.message, ev.hint].filter(Boolean).join(" ")); }
        near();
      }
    }
    if (!ended) fail("The connection was lost. If the answer was finished, it's under Earlier chats.");
  } catch (problem){
    if (state) fail(problem instanceof Refused ? words(problem) : "The connection was lost. If the answer was finished, it's under Earlier chats.");
  } finally {
    reading = false; busy(); near();
    if (state) await refresh().catch(() => {});
  }
}
function grow(){ text.style.height = "auto"; text.style.height = text.scrollHeight + "px"; busy(); }
text.addEventListener("input", grow);
text.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing){ e.preventDefault(); if (!reading) $("ask").requestSubmit(); }
});
$("ask").addEventListener("submit", e => {
  e.preventDefault();
  if (reading){ $("hint").textContent = "Stopping"; api("POST", "/api/stop?chat=true").catch(p => banner(words(p))); return; }
  const q = text.value.trim();
  if (!q) return;
  text.value = ""; grow(); ask(q);
});

/* --- start --- */

(async () => {
  if (matchMedia("(min-width:761px)").matches) $("earlier").open = true;
  const mark = location.hash.slice(1);
  if (mark.startsWith("reset=")){
    resetToken = mark.slice(6); history.replaceState(null, "", "/"); show("newpass"); return;
  }
  try { await refresh(); }
  catch (problem){
    showDoor();
    if (!(problem instanceof Refused && problem.status === 401)) banner(words(problem));
    return;
  }
  route();
  const results = {
    "connect-failed": "Connecting to Intervals.icu didn't work. Try again.",
    "connect-refused": "Intervals.icu wasn't connected, because access wasn't approved.",
  };
  if (results[mark]) banner(results[mark]);
  if (mark === "connected"){
    history.replaceState(null, "", "/#plan");
    if (!state.connection.last_synced_at) await work("/api/sync").catch(p => banner(words(p)));
  }
})();
