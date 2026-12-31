(() => {
  const $ = (id) => document.getElementById(id);
  const STORAGE_KEY = "au-it-chat";
  const HISTORY_TURNS = 6; // must match the API's limit
  const SUGGESTIONS = [
    "What courses does the IT department offer?",
    "Who is the head of the department, and how do I contact them?",
    "What are the latest announcements?",
    "What labs and facilities does the department have?",
    "What are the research thrust areas?",
  ];

  let messages = load(); // [{question, answer, sources, used_search, cache_hit, ...}]
  let controller = null; // set while an answer is streaming

  // ---- Storage (this browser only) ----

  function load() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY));
      return Array.isArray(saved) ? saved : [];
    } catch { return []; }
  }

  function save() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(messages.slice(-50))); } catch { /* storage full or blocked */ }
  }

  // ---- Rendering ----

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function safeUrl(url) {
    return /^https?:\/\//i.test(url) || url.startsWith("/documents/") ? url : null;
  }

  function sourceLabel(url) {
    if (url.startsWith("/documents/")) {
      return decodeURIComponent(url.slice("/documents/".length)).replace("#page=", ", page ");
    }
    return url.replace(/^https?:\/\/(www\.)?/, "").replace(/\/$/, "");
  }

  function externalLink(url, text) {
    const a = el("a", "", text);
    a.href = url;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    return a;
  }

  function renderMarkdown(target, text, sources = []) {
    target.innerHTML = DOMPurify.sanitize(marked.parse(text), {
      FORBID_TAGS: ["img", "style", "form", "input", "button", "svg", "math"],
      FORBID_ATTR: ["style", "class", "id"],
    });
    for (const a of target.querySelectorAll("a")) { a.target = "_blank"; a.rel = "noopener noreferrer"; }

    // Turn [n] into a link to the n-th source
    const walker = document.createTreeWalker(target, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) if (!walker.currentNode.parentElement.closest("a, code")) nodes.push(walker.currentNode);
    for (const node of nodes) {
      const parts = node.data.split(/\[(\d+)\]/);
      if (parts.length === 1) continue;
      node.replaceWith(...parts.flatMap((part, i) => {
        if (i % 2 === 0) return part ? [part] : [];
        const url = sources[part - 1] && safeUrl(sources[part - 1]);
        if (!url) return [];
        const a = externalLink(url, part);
        a.className = "cite";
        a.title = sourceLabel(url);
        a.setAttribute("aria-label", `Source ${part}`);
        return [a];
      }));
    }
  }

  function originLabel(message) {
    if (message.stopped) return "Stopped";
    const origin = message.used_search ? "From the web, not department pages"
      : message.from_knowledge_base ? "From department pages" : "";
    return origin && message.cache_hit ? `${origin}, saved answer` : origin;
  }

  function finishAnswer(container, message) {
    const body = el("div", "answer");
    renderMarkdown(body, message.answer, message.sources);
    container.replaceChildren(body);

    if (message.sources.length) {
      const list = el("ol", "sources");
      for (const url of message.sources) {
        const item = el("li");
        item.append(safeUrl(url) ? externalLink(url, sourceLabel(url)) : sourceLabel(url));
        list.append(item);
      }
      container.append(list);
    }

    const actions = el("div", "actions");
    actions.append(el("span", "", originLabel(message)));
    const copy = el("button", "", "Copy");
    copy.onclick = async () => {
      try { await navigator.clipboard.writeText(message.answer); copy.textContent = "Copied"; }
      catch { copy.textContent = "Copy failed"; }
      setTimeout(() => { copy.textContent = "Copy"; }, 1500);
    };
    actions.append(copy);
    if (!message.stopped) {
      const buttons = [["Helpful", true], ["Not helpful", false]].map(([label, helpful]) => {
        const button = el("button", "", label);
        button.setAttribute("aria-pressed", message.helpful === helpful);
        button.onclick = () => rate(message, helpful, buttons, button);
        return button;
      });
      for (const button of buttons) button.disabled = message.helpful !== undefined;
      actions.append(...buttons);
    }
    container.append(actions);
  }

  async function rate(message, helpful, buttons, pressed) {
    for (const button of buttons) button.disabled = true;
    try {
      const response = await fetch("/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: message.question, answer: message.answer.slice(0, 8000), helpful }),
      });
      if (!response.ok) throw new Error();
      message.helpful = helpful;
      pressed.setAttribute("aria-pressed", "true");
      save();
    } catch {
      for (const button of buttons) button.disabled = false;
    }
  }

  function addExchange(question) {
    const answer = el("div");
    $("messages").append(el("div", "question", question), answer);
    return answer;
  }

  function showAll() {
    $("messages").replaceChildren();
    for (const message of messages) finishAnswer(addExchange(message.question), message);
    $("welcome").hidden = messages.length > 0;
    $("scroller").scrollTop = $("scroller").scrollHeight;
  }

  // ---- Asking ----

  async function* readEvents(response) {
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) return;
      buffer += value;
      const events = buffer.split("\n\n");
      buffer = events.pop();
      for (const event of events) if (event.startsWith("data: ")) yield JSON.parse(event.slice(6));
    }
  }

  async function errorText(response) {
    try {
      const { detail } = await response.json();
      if (typeof detail === "string") return detail;
    } catch { /* not JSON */ }
    return "The server had a problem. Please try again.";
  }

  async function ask(question) {
    question = question.trim();
    if (!question || controller) return;
    if (question.length < 2) question += "?";

    const history = messages.flatMap((m) => [
      { role: "user", content: m.question },
      { role: "assistant", content: m.answer.slice(0, 1000) },
    ]).slice(-HISTORY_TURNS);

    const active = controller = new AbortController();
    setBusy(true);
    $("welcome").hidden = true;
    const container = addExchange(question);
    const progress = el("p", "progress", "Thinking…");
    const body = el("div", "answer");
    container.append(body, progress);
    const scroller = $("scroller");
    scroller.scrollTop = scroller.scrollHeight;

    let text = "", finished = null, framePending = false;
    const draw = () => {
      framePending = false;
      if (finished || active.signal.aborted) return;
      const atBottom = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 80;
      renderMarkdown(body, text);
      if (atBottom) scroller.scrollTop = scroller.scrollHeight;
    };

    try {
      const response = await fetch("/query/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, history }),
        signal: active.signal,
      });
      if (!response.ok) throw new Error(await errorText(response));

      for await (const event of readEvents(response)) {
        if (event.type === "status") { progress.textContent = `${event.text}…`; progress.hidden = false; }
        else if (event.type === "reset") { text = ""; body.replaceChildren(); }
        else if (event.type === "token") {
          text += event.text;
          progress.hidden = true;
          if (!framePending) { framePending = true; requestAnimationFrame(draw); }
        }
        else if (event.type === "error") throw new Error(event.text);
        else if (event.type === "done") { const { type, ...result } = event; finished = { question, ...result }; }
      }
      if (!finished) throw new Error("The connection dropped before the answer finished. Please try again.");
    } catch (error) {
      if (active.signal.aborted) {
        if (text) finished = { question, answer: text, sources: [], stopped: true };
        else container.replaceChildren(el("p", "progress", "Stopped."));
      } else {
        const message = error instanceof TypeError
          ? "Can't reach the server. Check your connection and try again." : error.message;
        const retry = el("button", "", "Try again");
        retry.onclick = () => {
          if (controller) return;
          container.previousElementSibling.remove();
          container.remove();
          ask(question);
        };
        container.replaceChildren(el("p", "failed", message), retry);
      }
    }

    if (controller !== active) return; // a new chat was started meanwhile
    controller = null;
    setBusy(false);
    if (finished) {
      messages.push(finished);
      save();
      const atBottom = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 80;
      finishAnswer(container, finished);
      if (atBottom) scroller.scrollTop = scroller.scrollHeight;
    }
  }

  function setBusy(busy) {
    $("send").textContent = busy ? "Stop" : "Ask";
    $("messages").setAttribute("aria-busy", busy); // announce whole answers, not every token
  }

  // ---- Composer ----

  const input = $("question");
  function resize() {
    input.style.height = "auto";
    input.style.height = `${input.scrollHeight + 2}px`;
  }
  input.addEventListener("input", resize);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!controller) $("composer").requestSubmit();
    }
  });
  $("composer").addEventListener("submit", (event) => {
    event.preventDefault();
    if (controller) { controller.abort(); return; }
    const question = input.value;
    input.value = "";
    resize();
    ask(question);
  });
  $("new-chat").onclick = () => {
    controller?.abort();
    controller = null;
    setBusy(false);
    messages = [];
    save();
    showAll();
    input.focus();
  };

  for (const text of SUGGESTIONS) {
    const item = el("li");
    const button = el("button", "", text);
    button.type = "button";
    button.onclick = () => ask(text);
    item.append(button);
    $("suggestions").append(item);
  }

  const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (Recognition) {
    const voice = $("voice");
    const recognition = new Recognition();
    recognition.lang = "en-IN";
    let listening = false;
    const setListening = (on) => { listening = on; voice.setAttribute("aria-pressed", on); };
    recognition.onresult = (event) => { input.value = event.results[0][0].transcript.slice(0, 500); resize(); input.focus(); };
    recognition.onend = () => setListening(false);
    voice.onclick = () => {
      if (listening) { recognition.stop(); return; }
      recognition.start();
      setListening(true);
    };
    voice.hidden = false;
  }

  // ---- Status line ----

  async function updateStatus() {
    let text;
    try {
      const status = await (await fetch("/status")).json();
      if (!status.llm_configured) text = "Not set up yet: the server has no LLM key";
      else if (!status.knowledge_chunks) text = status.refreshing ? "Loading department pages…" : "Department pages unavailable, using web search";
      else if (status.last_refreshed) {
        text = `Pages checked ${new Date(status.last_refreshed * 1000).toLocaleString([], { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" })}`;
      } else text = "";
      setTimeout(updateStatus, status.refreshing ? 5000 : 300000);
    } catch {
      text = "Offline";
      setTimeout(updateStatus, 15000);
    }
    $("status").textContent = text;
  }

  showAll();
  updateStatus();
})();
