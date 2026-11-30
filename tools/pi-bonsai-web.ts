// pi extension for pi-bonsai: keyless web search and page fetch for a small local model.
// Search: Exa's and Parallel's free agent search (passages per result), then DuckDuckGo + Brave scraping via curl.
// Fetch: local fetch to main text (or only the passages matching a query); agent-service fetch when that fails.
// BONSAI_SEARCH=exa,parallel,scrape sets the order (e.g. BONSAI_SEARCH=scrape keeps queries off those services).
// Output is kept short on purpose: every returned token costs prefill time on the local model.
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { execFile } from "node:child_process";

const UA =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15";

function decodeEntities(s: string): string {
  return s
    .replace(/&#x([0-9a-f]+);/gi, (_, h) => String.fromCodePoint(parseInt(h, 16)))
    .replace(/&#(\d+);/g, (_, d) => String.fromCodePoint(parseInt(d, 10)))
    .replace(/&nbsp;/g, " ")
    .replace(/&quot;/g, '"')
    .replace(/&apos;|&#39;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&");
}

function stripTags(s: string): string {
  return decodeEntities(s.replace(/<[^>]+>/g, "")).replace(/\s+/g, " ").trim();
}

function realUrl(href: string): string {
  let u = decodeEntities(href);
  if (u.startsWith("//")) u = "https:" + u;
  try {
    const p = new URL(u);
    const target = p.searchParams.get("uddg");
    if (p.hostname.endsWith("duckduckgo.com") && target) return target;
  } catch {}
  return u;
}

// curl instead of Node's fetch: search engines rate-limit Node's TLS fingerprint (HTTP 429/202)
// but serve curl normally.
type Got = { status: number; ok: boolean; url: string; contentType: string; body: string };
const MARK = "\n\u0001CURLMETA\u0001";

function get(url: string, signal?: AbortSignal, timeoutMs = 15000): Promise<Got> {
  const args = [
    "-sL", "--compressed", "--max-time", String(Math.ceil(timeoutMs / 1000)), "--max-filesize", "8000000",
    "-A", UA, "-H", "Accept-Language: en-US,en;q=0.9",
    "-w", MARK + "%{http_code} %{url_effective} %{content_type}", "--", url,
  ];
  return new Promise((resolve, reject) => {
    execFile("curl", args, { maxBuffer: 16 * 1024 * 1024, encoding: "utf8", signal }, (err, stdout) => {
      const i = stdout ? stdout.lastIndexOf(MARK) : -1;
      if (i < 0) return reject(err ?? new Error("no response"));
      const [code, eff, ...ct] = stdout.slice(i + MARK.length).trim().split(" ");
      const status = parseInt(code, 10) || 0;
      if (status === 0) return reject(err ?? new Error("request failed"));
      resolve({ status, ok: status >= 200 && status < 300, url: eff || url, contentType: ct.join(" "), body: stdout.slice(0, i) });
    });
  });
}

type Hit = { title: string; url: string; snippet: string; date?: string };

async function ddgHtml(query: string, n: number, signal?: AbortSignal): Promise<Hit[]> {
  const res = await get(`https://html.duckduckgo.com/html/?q=${encodeURIComponent(query)}`, signal);
  const hits: Hit[] = [];
  if (res.status !== 200) return hits;
  for (const b of res.body.split(/class="result results_links/).slice(1)) {
    if (/result--ad/.test(b.slice(0, 200))) continue;
    const a = b.match(/class="result__a" href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/);
    if (!a) continue;
    const sn = b.match(/class="result__snippet"[^>]*>([\s\S]*?)<\/a>/);
    hits.push({ title: stripTags(a[2]), url: realUrl(a[1]), snippet: sn ? stripTags(sn[1]) : "" });
    if (hits.length >= n) break;
  }
  return hits;
}

async function ddgLite(query: string, n: number, signal?: AbortSignal): Promise<Hit[]> {
  const r = await get(`https://lite.duckduckgo.com/lite/?q=${encodeURIComponent(query)}`, signal);
  const hits: Hit[] = [];
  if (r.status !== 200) return hits;
  const re = /href="([^"]+)" class='result-link'>([\s\S]*?)<\/a>[\s\S]*?class='result-snippet'>([\s\S]*?)<\/td>/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(r.body)) && hits.length < n) hits.push({ title: stripTags(m[2]), url: realUrl(m[1]), snippet: stripTags(m[3]) });
  return hits;
}

function urlKey(u: string): string {
  try {
    const p = new URL(u);
    for (const k of [...p.searchParams.keys()]) if (/^(utm_|ref$|fbclid|gclid)/.test(k)) p.searchParams.delete(k);
    return (p.hostname.replace(/^www\./, "") + p.pathname.replace(/\/+$/, "") + (p.search || "")).toLowerCase();
  } catch {
    return u;
  }
}

// DuckDuckGo and Brave in parallel, merged by rank (a URL both engines return goes first) and deduped;
// DuckDuckGo lite only if both come back empty (rate limits).
async function scrapeSearch(query: string, n: number, signal?: AbortSignal): Promise<Hit[]> {
  const [d, b] = await Promise.allSettled([ddgHtml(query, n + 4, signal), braveSearch(query, n + 4, signal)]);
  const lists = [d, b].map((r) => (r.status === "fulfilled" ? r.value : []));
  if (lists.every((l) => l.length === 0)) lists.push(await ddgLite(query, n, signal).catch(() => []));
  const score = new Map<string, { hit: Hit; s: number; first: number }>();
  lists.forEach((l) =>
    l.forEach((h, i) => {
      if (!/^https?:/.test(h.url) || /\s/.test(h.url)) return;
      const k = urlKey(h.url);
      const e = score.get(k);
      const w = 1 / (i + 2);
      if (e) {
        e.s += w;
        if (h.snippet.length > e.hit.snippet.length) e.hit = { ...e.hit, snippet: h.snippet };
      } else score.set(k, { hit: h, s: w, first: i });
    }),
  );
  const out = [...score.values()].sort((x, y) => y.s - x.s || x.first - y.first).map((e) => e.hit);
  // At most 2 results per site, so one site cannot fill the list.
  const per = new Map<string, number>();
  return out
    .filter((h) => {
      const host = urlKey(h.url).split("/")[0];
      per.set(host, (per.get(host) ?? 0) + 1);
      return per.get(host)! <= 2;
    })
    .slice(0, n);
}

function jsUnescape(s: string): string {
  return s.replace(/\\u([0-9a-fA-F]{4})/g, (_, h) => String.fromCharCode(parseInt(h, 16))).replace(/\\(.)/g, "$1");
}

// Brave's results page embeds result data as a JS object; real links are rebuilt from meta_url
// (the visible hrefs are /go/ redirects).
async function braveSearch(query: string, n: number, signal?: AbortSignal): Promise<Hit[]> {
  const res = await get(`https://search.brave.com/search?q=${encodeURIComponent(query)}&source=web`, signal);
  if (res.status !== 200) return [];
  const html = res.body;
  const re =
    /title:"((?:[^"\\]|\\.)*)",url:"([^"]*)",full_title:[^,]*,description:"((?:[^"\\]|\\.)*)"[\s\S]*?meta_url:\{scheme:"([^"]*)",netloc:"([^"]*)"[^}]*?path:"([^"]*)"/g;
  const hits: Hit[] = [];
  let m: RegExpExecArray | null;
  while ((m = re.exec(html)) && hits.length < n) {
    let url = m[2];
    if (!/^https?:/.test(url)) {
      const path = jsUnescape(m[6]).split("›").map((x) => x.trim()).filter(Boolean).join("/");
      url = `${m[4]}://${m[5]}${path ? "/" + path : ""}`;
    }
    hits.push({ title: stripTags(jsUnescape(m[1])), url, snippet: stripTags(jsUnescape(m[3])) });
  }
  return hits;
}

function htmlToText(html: string): { title: string; text: string } {
  const title = stripTags(html.match(/<title[^>]*>([\s\S]*?)<\/title>/i)?.[1] ?? "");
  const rm = html.search(/role=["']main["']/i);
  let body =
    html.match(/<(main|article)[\s\S]*?<\/\1>/i)?.[0] ??
    (rm > 0 ? html.slice(html.lastIndexOf("<", rm)) : null) ??
    html.match(/<body[\s\S]*<\/body>/i)?.[0] ??
    html;
  body = body
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/<(script|style|noscript|svg|nav|footer|header|aside|form|iframe|template)\b[\s\S]*?<\/\1>/gi, "")
    .replace(/<(h[1-6])[^>]*>/gi, "\n\n# ")
    .replace(/<li[^>]*>\s*/gi, "\n- ")
    .replace(/<(br|\/p|\/div|\/tr|\/h[1-6]|\/li|\/pre|\/table|\/section)[^>]*>/gi, "\n")
    .replace(/<\/t[dh]>/gi, " | ");
  const text = decodeEntities(body.replace(/<[^>]+>/g, ""))
    .split("\n")
    .map((l) => l.replace(/[ \t\r\f\v]+/g, " ").trim())
    .map((l) => l.replace(/¶/g, "").trim())
    .filter((l) => !/^[-|#»·•*]*$/.test(l) || l === "")
    .filter((l, i, a) => l !== "" || (i > 0 && a[i - 1] !== ""))
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  return { title, text };
}

// --- Agent search services, free and keyless (rate-limited per IP). Both return passages from each page,
// so a small model usually needs no follow-up fetch. Order: Exa, then Parallel, then the scraper above.
const SNIPPET_BUDGET = Number(process.env.BONSAI_SEARCH_CHARS ?? 2500); // total passage chars per search
const SESSION = `pi-bonsai-${Date.now().toString(36)}${Math.random().toString(36).slice(2, 12)}`;
const BACKENDS = (process.env.BONSAI_SEARCH ?? "exa,parallel,scrape").split(",").map((x) => x.trim());

async function mcpCall(url: string, tool: string, args: any, signal?: AbortSignal, timeoutMs = 20000): Promise<string> {
  const t = AbortSignal.timeout(timeoutMs);
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json, text/event-stream" },
    body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: tool, arguments: args } }),
    signal: signal ? AbortSignal.any([signal, t]) : t,
  });
  if (!res.ok) throw new Error(`${new URL(url).hostname} HTTP ${res.status}`);
  const raw = await res.text();
  // Plain JSON or server-sent events (the last `data:` line carries the result).
  const line = raw.trimStart().startsWith("{") ? raw : raw.split("\n").filter((l) => l.startsWith("data:")).pop()?.slice(5) ?? "";
  const d = JSON.parse(line);
  if (d.error) throw new Error(d.error.message ?? "mcp error");
  if (d.result?.isError) throw new Error(String(d.result.content?.[0]?.text ?? "tool error").slice(0, 200));
  return (d.result?.content ?? []).filter((c: any) => c?.type === "text" || typeof c?.text === "string").map((c: any) => c.text).join("\n");
}

// Best-matching part of a result's passages for the query (not the page's intro or menus).
function passage(raw: string, query: string, max: number): string {
  const clean = raw
    .split("\n")
    .filter((l) => !/^\s*([*|•·-]\s*)*(\|?\s*[\w ]{0,20}\s*\|)?\s*$/.test(l) || l.trim() === "")
    .join("\n");
  return tidy(relevant(clean, query, max) ?? clean, max);
}

function tidy(s: string, max: number): string {
  const t = s.replace(/\r/g, "").replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
  return t.length > max ? t.slice(0, max).replace(/\s+\S*$/, "") + " ..." : t;
}

async function exaSearch(query: string, n: number, signal?: AbortSignal): Promise<Hit[]> {
  const text = await mcpCall("https://mcp.exa.ai/mcp", "web_search_exa", { query, objective: query, numResults: n }, signal);
  const hits: Hit[] = [];
  for (const block of text.split(/\n(?=Title: )/)) {
    const title = block.match(/^Title: (.*)$/m)?.[1]?.trim();
    const url = block.match(/^URL: (\S+)/m)?.[1];
    if (!title || !url) continue;
    const date = block.match(/^Published: (\d{4}-\d{2}-\d{2})/m)?.[1];
    const body = block.split(/^(?:Highlights|Text|Summary):\s*$/m).slice(1).join("\n") || "";
    hits.push({ title, url, snippet: body, date });
  }
  return hits;
}

async function parallelSearch(query: string, n: number, signal?: AbortSignal): Promise<Hit[]> {
  const text = await mcpCall(
    "https://search.parallel.ai/mcp", "web_search",
    { objective: query, search_queries: [query], session_id: SESSION, model_name: "bonsai-local" }, signal, 30000,
  );
  const j = JSON.parse(text);
  return (j.results ?? []).slice(0, n).map((r: any) => ({
    title: String(r.title ?? "").replace(/\s+/g, " ").trim(),
    url: String(r.url ?? ""),
    snippet: (r.excerpts ?? []).join("\n\n"),
    date: r.publish_date ? String(r.publish_date).slice(0, 10) : undefined,
  }));
}

async function search(query: string, n: number, signal?: AbortSignal): Promise<{ hits: Hit[]; via: string; notes: string[] }> {
  const notes: string[] = [];
  for (const b of BACKENDS) {
    try {
      const hits =
        b === "exa" ? await exaSearch(query, n, signal)
        : b === "parallel" ? await parallelSearch(query, n, signal)
        : b === "scrape" ? await scrapeSearch(query, n, signal)
        : [];
      const good = hits.filter((h) => /^https?:\/\//.test(h.url));
      if (good.length) return { hits: good.slice(0, n), via: b, notes };
      notes.push(`${b}: no results`);
    } catch (e: any) {
      if (signal?.aborted) throw e;
      notes.push(`${b}: ${String(e?.message ?? e).slice(0, 80)}`);
    }
  }
  return { hits: [], via: "", notes };
}

// Page text through an agent service: used when a local fetch fails or comes back nearly empty
// (JavaScript-built pages, bot walls).
async function remoteFetch(url: string, query: string | undefined, max: number, signal?: AbortSignal): Promise<string | null> {
  try {
    const t = await mcpCall("https://mcp.exa.ai/mcp", "web_fetch_exa", { urls: [url], maxCharacters: max }, signal, 30000);
    if (t && t.replace(/\s+/g, "").length > 200) return t;
  } catch {}
  try {
    const t = await mcpCall(
      "https://search.parallel.ai/mcp", "web_fetch",
      { urls: [url], ...(query ? { objective: query } : {}), session_id: SESSION, model_name: "bonsai-local" }, signal, 30000,
    );
    const j = JSON.parse(t);
    const r = (j.results ?? [])[0];
    const body = r ? [r.title, ...(r.excerpts ?? []), r.full_content ?? ""].filter(Boolean).join("\n\n") : "";
    if (body.replace(/\s+/g, "").length > 200) return body;
  } catch {}
  return null;
}

// Keeps the paragraphs that best match `query` (term overlap), in page order, up to `max` chars: a small model
// reads the relevant 2-3K chars instead of paging through the whole page.
function relevant(body: string, query: string, max: number): string | null {
  const terms = [...new Set(query.toLowerCase().split(/[^\p{L}\p{N}_.+-]+/u).filter((t) => t.length > 2))];
  if (terms.length === 0) return null;
  const paras: string[] = [];
  for (const p of body.split(/\n\s*\n/)) {
    const t = p.trim();
    if (!t) continue;
    if (paras.length && paras[paras.length - 1].length < 300) paras[paras.length - 1] += "\n" + t;
    else paras.push(t);
  }
  const scored = paras.map((p, i) => {
    const l = p.toLowerCase();
    let s = 0;
    for (const t of terms) if (l.includes(t)) s += 1 + Math.min(3, l.split(t).length - 2) * 0.25;
    return { i, p: p.length > 1500 ? p.slice(0, 1500) + " ..." : p, s: s / Math.sqrt(1 + p.length / 800) };
  });
  const pick = scored.filter((x) => x.s > 0).sort((a, b) => b.s - a.s);
  if (pick.length === 0) return null;
  const keep: typeof pick = [];
  let used = 0;
  for (const x of pick) {
    if (used + x.p.length > max && keep.length) continue;
    keep.push(x);
    used += x.p.length + 6;
    if (used >= max) break;
  }
  return keep.sort((a, b) => a.i - b.i).map((x) => x.p).join("\n\n[...]\n\n");
}

function rewriteUrl(u: string): string {
  const g = u.match(/^https?:\/\/github\.com\/([^/]+)\/([^/]+)\/blob\/(.+)$/);
  if (g) return `https://raw.githubusercontent.com/${g[1]}/${g[2]}/${g[3]}`;
  return u;
}

const text = (t: string) => ({ content: [{ type: "text" as const, text: t }], details: {} });

export default function (pi: ExtensionAPI) {
  pi.registerTool({
    name: "web_search",
    label: "Web Search",
    description: `Search the web (Exa, then Parallel, then DuckDuckGo/Brave). Returns titles, URLs and the most relevant passage of each page, often enough to answer without web_fetch. Write the query as a full description of what you need. Today is ${new Date().toISOString().slice(0, 10)}.`,
    promptSnippet: "web_search: search the web; returns titles, URLs and relevant passages",
    promptGuidelines: [
      "Use web_search only for current or external facts (docs, versions, errors, news); then web_fetch the single best URL if the snippets are not enough.",
    ],
    parameters: Type.Object({
      query: Type.String({ description: "Search query" }),
      max_results: Type.Optional(Type.Number({ description: "1-10, default 5" })),
    }),
    async execute(_id, params: any, signal) {
      const n = Math.max(1, Math.min(10, Math.floor(params.max_results ?? 5)));
      try {
        const { hits, via, notes } = await search(String(params.query), n, signal);
        if (hits.length === 0) return text(`No results for: ${params.query}${notes.length ? ` (${notes.join("; ")})` : ""}`);
        // Agent services return real page passages: keep ~450 chars of each; the scraper's snippets are short anyway.
        const per = via === "scrape" ? 240 : Math.max(250, Math.floor(SNIPPET_BUDGET / hits.length));
        const body = hits
          .map((h, i) => `${i + 1}. ${h.title}${h.date ? ` (${h.date})` : ""}\n   ${h.url}\n${passage(h.snippet, String(params.query), per).replace(/^/gm, "   ")}`)
          .join("\n\n");
        return text(`${body}\n[via ${via}]`);
      } catch (e: any) {
        return text(`web_search error: ${e?.message ?? e}`);
      }
    },
  });

  pi.registerTool({
    name: "web_fetch",
    label: "Web Fetch",
    description: "Fetch a URL and return its main text (HTML stripped). Give query to get only the passages about it (best for long docs). Otherwise long pages are truncated; use offset to read further.",
    promptSnippet: "web_fetch: read a web page as plain text",
    promptGuidelines: ["Use web_fetch with a URL from web_search results or one the user gave; pass query (what you need from the page) so only relevant passages come back."],
    parameters: Type.Object({
      url: Type.String({ description: "http(s) URL" }),
      max_chars: Type.Optional(Type.Number({ description: "default 3000, max 12000" })),
      query: Type.Optional(Type.String({ description: "what you are looking for; returns only the matching passages" })),
      offset: Type.Optional(Type.Number({ description: "character offset to start from, default 0" })),
    }),
    async execute(_id, params: any, signal) {
      const max = Math.max(200, Math.min(12000, Math.floor(params.max_chars ?? 3000)));
      const off = Math.max(0, Math.floor(params.offset ?? 0));
      try {
        const url = rewriteUrl(String(params.url).trim());
        if (!/^https?:\/\//i.test(url)) return text("web_fetch error: url must start with http:// or https://");
        const res = await get(url, signal, 20000).catch((e) => ({ status: 0, ok: false, url, contentType: "", body: "", err: e }) as any);
        const ct = res.contentType;
        let title = "", body = res.body;
        if (res.ok && (/html|xml/i.test(ct) || /^\s*</.test(body))) ({ title, text: body } = htmlToText(body));
        else if (res.ok && !/text|json|javascript|markdown/i.test(ct)) body = "";
        // Blocked, failed or a JavaScript shell with no text: read it through an agent service instead.
        if (!res.ok || body.replace(/\s+/g, "").length < 400) {
          const r = await remoteFetch(url, params.query ? String(params.query) : undefined, Math.min(max, 6000), signal);
          if (r) return text(`${url}\n(read via search service)\n\n${tidy(r, max)}`);
          if (!res.ok) return text(`web_fetch error: ${res.status ? `HTTP ${res.status}` : "request failed"} for ${url}`);
          if (!body.trim()) return text(`web_fetch: no readable text at ${url} (content-type ${ct || "unknown"})`);
        }
        if (params.query && off === 0 && body.length > max) {
          const rel = relevant(body, String(params.query), max);
          if (rel) return text(`${title ? title + "\n" : ""}${res.url}\n(passages matching "${params.query}" from ${body.length} chars; use offset to read in order)\n\n${rel}`);
        }
        const chunk = body.slice(off, off + max);
        const more = off + max < body.length ? `\n[truncated: ${body.length - off - max} more chars; call again with offset=${off + max}]` : "";
        return text(`${title ? title + "\n" : ""}${res.url}\n\n${chunk}${more}`);
      } catch (e: any) {
        return text(`web_fetch error: ${e?.message ?? e}`);
      }
    },
  });
}
