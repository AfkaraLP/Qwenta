const $ = (s) => document.querySelector(s),
  land = $("#land");
let seed = 422,
  rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
for (let i = 0; i < 145; i++) {
  const star = document.createElement("i");
  star.textContent = i % 12 ? "•" : "✦";
  star.style.cssText =
    "left:" +
    rand() * 99 +
    "%;top:" +
    rand() * 95 +
    "%;font-size:" +
    (rand() * 15 + 4) +
    "px;animation-delay:-" +
    rand() * 10 +
    "s;opacity:" +
    (rand() * 0.65 + 0.12);
  land.append(star);
}
let forest = "";
for (let row = 0; row < 3; row++) {
  for (let i = 0; i < 50; i++) {
    const x = i * 33 + rand() * 22,
      y = 370 + row * 90 + Math.sin(x * 0.006) * 42,
      h = 100 + rand() * 240;
    forest +=
      '<g transform="translate(' +
      x +
      " " +
      y +
      ") scale(" +
      h / 200 +
      ')" fill="' +
      ["#27645b", "#15483f", "#0a332f"][row] +
      '">';
    for (let n = 0; n < 4; n++) {
      const w = 30 + n * 15,
        t = -200 + n * 42;
      forest +=
        '<path d="M0 ' +
        t +
        "l" +
        w +
        " 82q-" +
        w +
        " 11 -" +
        2 * w +
        ' 0Z"/><path fill="#d8eee4" d="M0 ' +
        t +
        "l" +
        w * 0.55 +
        " 46q-" +
        w * 0.6 +
        " 12 -" +
        w * 1.1 +
        ' 0Z"/>';
    }
    forest += "</g>";
  }
}
land.insertAdjacentHTML(
  "beforeend",
  '<svg viewBox="0 0 1600 580">' +
    forest +
    '<path fill="#c1dfd5" d="M0 495Q300 458 660 570T1600 494V580H0Z"/><path fill="#f3f5e6" d="M0 555Q300 495 640 580Q1150 588 1600 525V580H0Z"/></svg>',
);
let phase = "Connecting…",
  mode = "santa",
  historyByMode = { santa: [], vanilla: [] },
  controller,
  ready = false;
const input = $("#input"),
  form = $("form"),
  scrollBox = $(".scroll"),
  log = $("#log");
const label = () => (mode === "santa" ? "Santa Qwen" : "Vanilla Qwen");
const icon = () => (mode === "santa" ? "santa.svg" : "qwen.svg");
function bottom() {
  scrollBox.scrollTop = scrollBox.scrollHeight;
}
function add(t, user) {
  $("#welcome").hidden = true;
  const el = document.createElement("article");
  if (user) el.className = "user";
  else {
    const img = new Image();
    img.src = icon();
    img.alt = label();
    el.append(img);
  }
  const d = document.createElement("div");
  d.textContent = t;
  el.append(d);
  log.append(el);
  bottom();
  return d;
}
function render() {
  const santa = mode === "santa";
  $("#santa").setAttribute("aria-pressed", santa);
  $("#vanilla").setAttribute("aria-pressed", !santa);
  $("#face").src = icon();
  $("#title").textContent = label();
  $("#subtitle").textContent = santa
    ? "What’s on your wish list?"
    : "How can I help today?";
  input.placeholder = "Message " + label() + "…";
  log.replaceChildren();
  $("#welcome").hidden = false;
  historyByMode[mode].forEach((t, i) => add(t, i % 2 === 0));
  statusLine();
}
function statusLine() {
  $("#state").textContent = controller
    ? "Generating…"
    : ready
      ? mode === "santa"
        ? "●  Santa steering on"
        : "○  Steering off"
      : phase;
  $("#send").disabled = !ready && !controller;
  $("#send").title = controller ? "Stop" : "Send message";
  $("#send").setAttribute("aria-label", $("#send").title);
  $("#send svg path").setAttribute(
    "d",
    controller ? "M6 6h12v12H6Z" : "M12 20V4m-7 7 7-7 7 7",
  );
  for (const el of document.querySelectorAll("nav button,#starters button"))
    el.disabled = !!controller;
}
async function check() {
  try {
    const r = await fetch("/health", { cache: "no-store" });
    const state = await r.json();
    ready = state.ready;
    phase = state.phase || "Loading Qwen…";
  } catch {
    ready = false;
    phase = "Reconnecting…";
  }
  statusLine();
  setTimeout(check, ready ? 45000 : 7000);
}
for (const m of Object.keys(historyByMode))
  $("#" + m).onclick = () => {
    mode = m;
    render();
  };
$("#clear").onclick = () => {
  historyByMode[mode] = [];
  render();
  input.focus();
};
$("#info").onclick = () => $("dialog").showModal();
$("#close").onclick = () => $("dialog").close();
$("#recipe").textContent =
  "At decoder layer 15 (zero-based), add 2.5 × the learned activation difference to the final 16 prompt positions. Generation continues without further intervention.";
for (const btn of document.querySelectorAll("#starters button"))
  btn.onclick = () => {
    input.value = btn.textContent;
    if (ready) form.requestSubmit();
    else input.focus();
  };
input.oninput = () => {
  input.style.height = "auto";
  input.style.height = input.scrollHeight + "px";
};
input.onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!controller) form.requestSubmit();
  }
};
$("#send").onclick = (e) => {
  if (controller) {
    e.preventDefault();
    controller.abort();
  }
};
form.onsubmit = async (e) => {
  e.preventDefault();
  let q = input.value.trim();
  if (!q || controller || !ready) return;
  const h = historyByMode[mode];
  controller = new AbortController();
  statusLine();
  add(q, true);
  input.value = "";
  input.oninput();
  const box = add("Thinking…", false);
  let answer = "";
  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: chatBody(h, q, mode),
      signal: controller.signal,
    });
    if (!res.ok) throw Error((await res.json()).error);
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      for (const line of lines) if (line) answer += JSON.parse(line);
      if (answer) {
        box.textContent = answer;
        bottom();
      }
    }
    if (!answer) throw Error("No reply. Please retry.");
  } catch (err) {
    box.textContent =
      answer ||
      (err.name === "AbortError" ? "Stopped." : err.message || "Please retry.");
    if (!answer) input.value = q;
  } finally {
    if (answer) h.push(q, answer);
    controller = null;
    statusLine();
    bottom();
  }
};
render();
check();

// Keep recent complete exchanges within the proxy's 16 KiB request budget.
function chatBody(history, question, mode) {
  const turns = [...history.slice(-6), question];
  const bytes = new TextEncoder();
  let body = JSON.stringify({ turns, mode });
  while (turns.length > 1 && bytes.encode(body).length > 16384) {
    turns.splice(0, 2);
    body = JSON.stringify({ turns, mode });
  }
  return body;
}
