// pi extension for pi-bonsai: a text-only browser for a model that cannot see images.
// Ideas taken from existing agent browsers, trimmed for a slow 9B model:
//  - Playwright MCP / Vercel agent-browser: page state as text with short refs (@e1) to act on, interactive
//    elements only (agent-browser `snapshot -i`; refs for every element cost 51-79% more tokens).
//  - agent-browser: one persistent browser session across calls, and several commands batched per call
//    (each tool call costs this model a full turn).
//  - Added for canvas apps and games, where an accessibility tree shows nothing: an ASCII picture of each canvas,
//    JS eval to read game state, held keys, and console errors after every call.
// Runs the installed Google Chrome headless over the DevTools protocol: no downloads, no extra packages.
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { isAbsolute, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const CHROME = process.env.BONSAI_CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const MAX_OUT = 6000;

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

class CDP {
  private ws: WebSocket;
  private id = 0;
  private pending = new Map<number, (m: any) => void>();
  private listeners: ((m: any) => void)[] = [];
  constructor(ws: WebSocket) {
    this.ws = ws;
    ws.onmessage = (ev: any) => {
      const m = JSON.parse(String(ev.data));
      if (m.id && this.pending.has(m.id)) {
        this.pending.get(m.id)!(m);
        this.pending.delete(m.id);
      } else for (const l of this.listeners) l(m);
    };
  }
  static async open(url: string): Promise<CDP> {
    const ws = new WebSocket(url);
    await new Promise((res, rej) => {
      ws.onopen = res;
      ws.onerror = () => rej(new Error("devtools websocket failed"));
    });
    return new CDP(ws);
  }
  send(method: string, params: any = {}, timeoutMs = 10000): Promise<any> {
    const id = ++this.id;
    this.ws.send(JSON.stringify({ id, method, params }));
    return new Promise((res, rej) => {
      const t = setTimeout(() => rej(new Error(`${method} timed out`)), timeoutMs);
      this.pending.set(id, (m) => {
        clearTimeout(t);
        m.error ? rej(new Error(m.error.message)) : res(m.result);
      });
    });
  }
  on(f: (m: any) => void) {
    this.listeners.push(f);
  }
  close() {
    try {
      this.ws.close();
    } catch {}
  }
}

// Key name -> CDP key event fields.
function keyInfo(name: string) {
  const n = name.trim();
  const named: Record<string, [string, string, number]> = {
    space: [" ", "Space", 32], enter: ["Enter", "Enter", 13], escape: ["Escape", "Escape", 27], esc: ["Escape", "Escape", 27],
    tab: ["Tab", "Tab", 9], backspace: ["Backspace", "Backspace", 8], arrowup: ["ArrowUp", "ArrowUp", 38], up: ["ArrowUp", "ArrowUp", 38],
    arrowdown: ["ArrowDown", "ArrowDown", 40], down: ["ArrowDown", "ArrowDown", 40], arrowleft: ["ArrowLeft", "ArrowLeft", 37],
    left: ["ArrowLeft", "ArrowLeft", 37], arrowright: ["ArrowRight", "ArrowRight", 39], right: ["ArrowRight", "ArrowRight", 39],
  };
  const k = named[n.toLowerCase()];
  if (k) return { key: k[0], code: k[1], windowsVirtualKeyCode: k[2], text: k[0] === " " ? " " : k[0] === "Enter" ? "\r" : undefined };
  if (n.length === 1) {
    const up = n.toUpperCase();
    const code = /[A-Z]/.test(up) ? `Key${up}` : /[0-9]/.test(n) ? `Digit${n}` : n;
    return { key: n, code, windowsVirtualKeyCode: up.charCodeAt(0), text: n };
  }
  return { key: n, code: n, windowsVirtualKeyCode: 0, text: undefined };
}

// Runs in the page: an ASCII picture of every canvas plus what is drawn (background, colored regions).
const CANVAS_JS = `(() => {
  const out = [];
  const cs = [...document.querySelectorAll('canvas')];
  if (!cs.length) return 'no <canvas> on the page';
  cs.forEach((c, ci) => {
    const r = c.getBoundingClientRect();
    let head = 'canvas #' + ci + (c.id ? ' id=' + c.id : '') + ': drawing buffer ' + c.width + 'x' + c.height +
      ', shown at ' + Math.round(r.width) + 'x' + Math.round(r.height) + ' css px at (' + Math.round(r.left) + ',' + Math.round(r.top) + ')';
    if (c.width === 300 && c.height === 150) head += '  [WARNING: 300x150 is the browser default; canvas.width/height were never set]';
    let ctx; try { ctx = c.getContext('2d'); } catch (e) {}
    if (!ctx) { out.push(head + ' (not a 2d canvas)'); return; }
    let d; try { d = ctx.getImageData(0, 0, c.width, c.height).data; } catch (e) { out.push(head + ' (cannot read pixels)'); return; }
    const W = 64, H = Math.max(8, Math.min(32, Math.round(64 * c.height / c.width / 2)));
    const q = (i) => ((d[i] >> 5) << 6) | ((d[i + 1] >> 5) << 3) | (d[i + 2] >> 5);
    const cells = [], count = new Map();
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const px = Math.min(c.width - 1, Math.floor((x + 0.5) * c.width / W)), py = Math.min(c.height - 1, Math.floor((y + 0.5) * c.height / H));
      const i = (py * c.width + px) * 4;
      const k = d[i + 3] < 16 ? -1 : q(i);
      cells.push(k); count.set(k, (count.get(k) || 0) + 1);
    }
    // Background: the colors of the top and bottom rows plus the most common color (gradients span several).
    const bg = new Set();
    const top = [...count.entries()].sort((a, b) => b[1] - a[1]);
    bg.add(top[0][0]);
    for (const [k, n] of top) if (n > W * H * 0.08) bg.add(k);
    const sym = new Map(); const letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz';
    const legend = [];
    const rows = [];
    for (let y = 0; y < H; y++) {
      let row = '';
      for (let x = 0; x < W; x++) {
        const k = cells[y * W + x];
        if (k === -1) { row += ' '; continue; }
        if (bg.has(k)) { row += '.'; continue; }
        if (!sym.has(k)) {
          const ch = letters[sym.size] || '#'; sym.set(k, ch);
          const rr = ((k >> 6) & 7) * 36, gg = ((k >> 3) & 7) * 36, bb = (k & 7) * 36;
          legend.push(ch + '=rgb(' + rr + ',' + gg + ',' + bb + ')');
        }
        row += sym.get(k);
      }
      rows.push(row);
    }
    const fg = cells.filter((k) => k !== -1 && !bg.has(k)).length;
    const clear = cells.filter((k) => k === -1).length;
    if (clear === cells.length) { out.push(head + '\\nthe canvas is fully transparent: nothing has been drawn on it'); return; }
    if (fg === 0) { out.push(head + '\\nonly a plain background is drawn (one color or a gradient), no shapes'); return; }
    out.push(head + '\\npicture ' + W + 'x' + H + ' (. = background, blank = transparent, ' + legend.slice(0, 12).join(' ') + '):\\n' +
      rows.map((r) => r.replace(/\\s+$/, '')).join('\\n'));
  });
  return out.join('\\n\\n');
})()`;

// Runs in the page: visible interactive elements (plus headings) tagged with refs @e1.., like agent-browser -i.
const SNAPSHOT_JS = `(() => {
  document.querySelectorAll('[data-pb-ref]').forEach((e) => e.removeAttribute('data-pb-ref'));
  const sel = 'a[href],button,input,select,textarea,summary,[role=button],[role=link],[role=checkbox],[role=tab],[role=menuitem],[onclick],[contenteditable=true],h1,h2,h3,canvas';
  const lines = []; let n = 0;
  for (const e of document.querySelectorAll(sel)) {
    const r = e.getBoundingClientRect(); const st = getComputedStyle(e);
    if (r.width < 1 || r.height < 1 || st.visibility === 'hidden' || st.display === 'none' || st.opacity === '0') continue;
    const tag = e.tagName.toLowerCase();
    let role = e.getAttribute('role') || ({a:'link',button:'button',select:'select',textarea:'textbox',summary:'button',canvas:'canvas'}[tag]) ||
      (tag === 'input' ? ((e.type === 'checkbox' || e.type === 'radio') ? e.type : (e.type === 'submit' || e.type === 'button') ? 'button' : 'textbox') : /^h[1-3]$/.test(tag) ? 'heading' : 'clickable');
    let name = (e.getAttribute('aria-label') || e.innerText || e.value || e.placeholder || e.title || e.alt || e.id || '').trim().replace(/\\s+/g, ' ').slice(0, 60);
    let extra = '';
    if (role === 'textbox' && e.value) extra += ' value=' + JSON.stringify(String(e.value).slice(0, 40));
    if (e.checked) extra += ' checked';
    if (e.disabled) extra += ' disabled';
    if (role === 'canvas') extra += ' ' + e.width + 'x' + e.height;
    if (role === 'heading') { lines.push('heading ' + JSON.stringify(name)); continue; }
    n++; e.setAttribute('data-pb-ref', 'e' + n);
    lines.push('@e' + n + ' ' + role + (name ? ' ' + JSON.stringify(name) : '') + extra);
    if (n >= 60) { lines.push('... more elements cut'); break; }
  }
  return (document.title ? 'title: ' + document.title + '\\n' : '') + (lines.join('\\n') || 'no interactive elements visible');
})()`;

type Session = { proc: any; dir: string; cdp: CDP; consoleLines: string[]; url: string; width: number; height: number };
let session: Session | null = null;

function closeSession() {
  if (!session) return;
  session.cdp.close();
  try { session.proc.kill("SIGKILL"); } catch {}
  try { rmSync(session.dir, { recursive: true, force: true }); } catch {}
  session = null;
}
process.on("exit", closeSession);

async function openSession(width: number, height: number): Promise<Session> {
  closeSession();
  const dir = mkdtempSync(join(tmpdir(), "pi-bonsai-chrome-"));
  const proc = spawn(CHROME, [
    "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${dir}`, `--window-size=${width},${height}`,
    "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--mute-audio", "--allow-file-access-from-files",
    "about:blank",
  ], { stdio: "ignore" });
  let port = 0;
  for (let i = 0; i < 100 && !port; i++) {
    await sleep(100);
    const f = join(dir, "DevToolsActivePort");
    if (existsSync(f)) port = parseInt(readFileSync(f, "utf8").split("\\n")[0], 10) || 0;
  }
  if (!port) {
    try { proc.kill("SIGKILL"); } catch {}
    throw new Error("Chrome did not start");
  }
  const list: any[] = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const page = list.find((t) => t.type === "page");
  if (!page) throw new Error("no page target");
  const cdp = await CDP.open(page.webSocketDebuggerUrl);
  const consoleLines: string[] = [];
  cdp.on((m) => {
    if (m.method === "Runtime.consoleAPICalled") {
      const args = (m.params.args ?? []).map((a: any) => a.value ?? a.description ?? a.type).join(" ");
      consoleLines.push(`console.${m.params.type}: ${String(args).slice(0, 300)}`);
    } else if (m.method === "Runtime.exceptionThrown") {
      const e = m.params.exceptionDetails;
      consoleLines.push(`UNCAUGHT ERROR: ${(e.exception?.description ?? e.text ?? "").split("\\n").slice(0, 3).join(" | ")} (line ${e.lineNumber + 1})`);
    } else if (m.method === "Log.entryAdded" && m.params.entry.level === "error") {
      consoleLines.push(`browser error: ${m.params.entry.text} ${m.params.entry.url ?? ""}`);
    }
  });
  await cdp.send("Runtime.enable");
  await cdp.send("Log.enable");
  await cdp.send("Page.enable");
  await cdp.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
  session = { proc, dir, cdp, consoleLines, url: "", width, height };
  return session;
}

async function navigate(s: Session, target: string): Promise<string> {
  let loaded = false;
  s.cdp.on((m) => { if (m.method === "Page.loadEventFired") loaded = true; });
  const nav = await s.cdp.send("Page.navigate", { url: target });
  if (nav.errorText) throw new Error(`cannot open ${target}: ${nav.errorText}`);
  for (let i = 0; i < 100 && !loaded; i++) await sleep(100);
  await sleep(300);
  s.url = target;
  return `opened ${target} (${s.width}x${s.height} viewport)${loaded ? "" : " [load event not seen after 10 s]"}`;
}

async function runBrowser(target: string | null, actions: string[], width: number, height: number, signal?: AbortSignal): Promise<string> {
  if (!existsSync(CHROME)) return `browser error: Chrome not found at ${CHROME} (set BONSAI_CHROME)`;
  const log: string[] = [];
  const onAbort = () => closeSession();
  signal?.addEventListener("abort", onAbort);
  try {
    let s = session;
    if (!s || target) {
      if (!target) return "browser error: no page open yet; pass url";
      if (!s || s.width !== width || s.height !== height) s = await openSession(width, height);
      s.consoleLines.length = 0;
      log.push(await navigate(s, target));
    } else {
      log.push(`(same page as before: ${s.url})`);
    }
    const cdp = s.cdp;
    const evaluate = async (expr: string) => {
      const r = await cdp.send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true }, 15000);
      if (r.exceptionDetails) return `ERROR ${r.exceptionDetails.exception?.description?.split("\n")[0] ?? r.exceptionDetails.text}`;
      const v = r.result.value;
      return v === undefined ? String(r.result.description ?? r.result.type) : typeof v === "string" ? v : JSON.stringify(v);
    };
    const key = async (name: string, type: "keyDown" | "keyUp") => {
      const k = keyInfo(name);
      await cdp.send("Input.dispatchKeyEvent", { type, ...k, ...(type === "keyDown" && k.text ? { text: k.text } : {}) });
    };
    // A target is x y, @eN (ref from snapshot), or a CSS selector; returns the element center.
    const locate = async (t: string): Promise<[number, number] | null> => {
      const [a, b] = t.split(/\s+/).map(parseFloat);
      if (Number.isFinite(a) && Number.isFinite(b)) return [a, b];
      const css = /^@?e\d+$/.test(t) ? `[data-pb-ref="${t.replace(/^@/, "")}"]` : t;
      const pos = await evaluate(`(() => { const e = document.querySelector(${JSON.stringify(css)}); if (!e) return null; e.scrollIntoView({block:'center'}); const r = e.getBoundingClientRect(); return [r.left + r.width/2, r.top + r.height/2]; })()`);
      return pos && pos.startsWith("[") ? JSON.parse(pos) : null;
    };

    for (const raw of actions) {
      const a = String(raw).trim();
      if (!a) continue;
      const cmd = a.split(/\s+/)[0];
      const rest = a.split(/\s+/).slice(1);
      const arg = a.slice(cmd.length).trim();
      const c = cmd.toLowerCase();
      if (c === "wait") {
        const ms = Math.max(0, Math.min(20000, parseInt(rest[0] ?? "500", 10) || 0));
        await sleep(ms);
        log.push(`> wait ${ms}`);
      } else if (c === "key" || c === "press") {
        const times = Math.max(1, Math.min(50, parseInt(rest[1] ?? "1", 10) || 1));
        for (let i = 0; i < times; i++) {
          await key(rest[0] ?? "Space", "keyDown");
          await sleep(30);
          await key(rest[0] ?? "Space", "keyUp");
          if (times > 1) await sleep(150);
        }
        log.push(`> key ${rest[0] ?? "Space"}${times > 1 ? ` x${times}` : ""}`);
      } else if (c === "hold") {
        const ms = Math.max(0, Math.min(10000, parseInt(rest[1] ?? "300", 10) || 0));
        await key(rest[0] ?? "Space", "keyDown");
        await sleep(ms);
        await key(rest[0] ?? "Space", "keyUp");
        log.push(`> hold ${rest[0] ?? "Space"} ${ms}ms`);
      } else if (c === "click") {
        const p = await locate(arg);
        if (!p) { log.push(`> click ${arg}: no such element (take a snapshot for current refs)`); continue; }
        for (const type of ["mousePressed", "mouseReleased"])
          await cdp.send("Input.dispatchMouseEvent", { type, x: p[0], y: p[1], button: "left", clickCount: 1 });
        await sleep(100);
        log.push(`> click ${arg} at (${Math.round(p[0])},${Math.round(p[1])})`);
      } else if (c === "type" || c === "fill") {
        const [t, ...words] = rest;
        const p = await locate(t ?? "");
        if (!p) { log.push(`> ${c} ${t}: no such element`); continue; }
        for (const type of ["mousePressed", "mouseReleased"])
          await cdp.send("Input.dispatchMouseEvent", { type, x: p[0], y: p[1], button: "left", clickCount: 1 });
        if (c === "fill") await evaluate(`(() => { const e = document.activeElement; if (e && 'value' in e) e.value = ''; })()`);
        await cdp.send("Input.insertText", { text: words.join(" ") });
        log.push(`> ${c} ${t} ${JSON.stringify(words.join(" "))}`);
      } else if (c === "scroll") {
        const dy = parseInt(rest[0] ?? "600", 10) || 600;
        await evaluate(`window.scrollBy(0, ${dy})`);
        log.push(`> scroll ${dy}`);
      } else if (c === "eval" || c === "js") {
        log.push(`> eval ${arg.slice(0, 120)}\n${(await evaluate(arg)).slice(0, 1500)}`);
      } else if (c === "snapshot" || c === "snap") {
        log.push(`> snapshot\n${(await evaluate(SNAPSHOT_JS)).slice(0, 3000)}`);
      } else if (c === "text") {
        log.push(`> text\n${(await evaluate("document.body ? document.body.innerText : ''")).slice(0, 1500)}`);
      } else if (c === "canvas" || c === "look") {
        log.push(`> canvas\n${await evaluate(CANVAS_JS)}`);
      } else if (c === "reload") {
        log.push(`> ${await navigate(s, s.url)}`);
      } else {
        log.push(`> ${a}: unknown action (wait/key/hold/click/type/fill/scroll/eval/snapshot/text/canvas/reload)`);
      }
    }
    const cons = s.consoleLines.length ? s.consoleLines.slice(-30).join("\n") : "(no console output or errors)";
    s.consoleLines.length = 0;
    let out = `${log.join("\n")}\n\nconsole since last call:\n${cons}`;
    if (out.length > MAX_OUT) out = out.slice(0, MAX_OUT) + "\n[... cut; use fewer actions]";
    return out;
  } catch (e: any) {
    closeSession();
    return `browser error: ${e?.message ?? e}\n${log.join("\n")}`;
  } finally {
    signal?.removeEventListener("abort", onAbort);
  }
}

export default function (pi: ExtensionAPI) {
  pi.registerTool({
    name: "browser",
    label: "Browser",
    description:
      "Headless Chrome for testing pages and canvas games; answers in text. The page stays open between calls (pass url to open or reload). " +
      "actions run in order, one per string: 'snapshot' (interactive elements as @e1 refs), 'click @e3' / 'click X Y' / 'click CSS', " +
      "'type @e2 hello', 'fill @e2 hello', 'key Space [TIMES]', 'hold ArrowUp 400', 'wait 500', 'scroll 600', " +
      "'eval EXPR' (read JS state, e.g. eval JSON.stringify({y: player.y, score})), 'canvas' (ASCII picture: . = background, letters = drawn colors), " +
      "'text', 'reload'. Console errors since the last call are always included.",
    promptSnippet: "browser: open/test a page or HTML file headless; snapshot refs, click/type/keys, eval JS state, ASCII canvas, console errors",
    promptGuidelines: [
      "After building or changing anything that runs in a browser (pages, canvas games), test it with browser before saying it works: open it, interact (snapshot + click, or key/wait for games), check state with eval and the picture with canvas, read console errors, fix, and test again.",
      "Batch several actions in one browser call, e.g. [\"canvas\", \"key Space\", \"wait 300\", \"eval JSON.stringify({y: player.y})\", \"wait 1000\", \"canvas\"].",
    ],
    parameters: Type.Object({
      url: Type.Optional(Type.String({ description: "http(s) URL or local .html file to open (or reload); omit to keep using the open page" })),
      actions: Type.Optional(Type.Array(Type.String(), { description: "e.g. [\"snapshot\", \"click @e1\", \"key Space\", \"wait 500\", \"eval player.y\", \"canvas\"]; default [\"snapshot\", \"canvas\"]" })),
      width: Type.Optional(Type.Number({ description: "viewport width, default 1000" })),
      height: Type.Optional(Type.Number({ description: "viewport height, default 800" })),
    }),
    async execute(_id, p: any, signal, _u, ctx: any) {
      let target: string | null = p.url ? String(p.url).trim().replace(/^@/, "") : null;
      if (target && !/^(https?|file|about|data):/i.test(target)) {
        const abs = isAbsolute(target) ? target : resolve(ctx?.cwd ?? process.cwd(), target);
        if (!existsSync(abs)) return { content: [{ type: "text" as const, text: `browser error: no such file ${abs}` }], details: {} };
        target = pathToFileURL(abs).href;
      }
      const actions = Array.isArray(p.actions) && p.actions.length ? p.actions.map(String).slice(0, 40) : ["snapshot", "canvas"];
      const w = Math.max(320, Math.min(1920, Math.floor(p.width ?? 1000)));
      const h = Math.max(240, Math.min(1200, Math.floor(p.height ?? 800)));
      const text = await runBrowser(target, actions, w, h, signal);
      return { content: [{ type: "text" as const, text }], details: {} };
    },
  });
}
