// pi extension for pi-bonsai: live engine stats in the footer (TTFT, decode tok/s, prefill, context use).
// Polls the local server's GET /stats every 250 ms while the agent is working; cheap (localhost JSON).
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const PORT = process.env.BONSAI_PORT ?? "8090";
const URL_STATS = `http://127.0.0.1:${PORT}/stats`;
const KEY = "bonsai";

const sec = (ms: number) => (ms >= 10000 ? `${(ms / 1000).toFixed(0)}s` : `${(ms / 1000).toFixed(1)}s`);
const k = (n: number) => (n >= 1000 ? `${(n / 1000).toFixed(1)}K` : `${n}`);

function fmt(st: any): string {
  if (st.state === "prefill") return `⏳ prefill ${sec(st.elapsed_ms ?? 0)}`;
  if (st.state === "decode") {
    const tps = st.tps != null ? `${st.tps.toFixed(1)} tok/s` : "… tok/s";
    return `⚡ ${tps} · TTFT ${sec(st.ttft_ms ?? 0)} · ${st.gen ?? 0} tok`;
  }
  const l = st.last;
  if (!l) return `bonsai ${st.mode ?? ""} · idle`;
  const newTok = l.prompt - l.reused;
  return (
    `✓ ${l.tps.toFixed(1)} tok/s · TTFT ${sec(l.ttft_ms)} · ${l.gen} tok` +
    ` · prefill ${k(newTok)} new (${k(l.reused)} cached) @ ${l.prefill_tps.toFixed(0)} tok/s` +
    ` · ctx ${k(l.ctx_used)}/${st.ctx % 1024 === 0 ? st.ctx / 1024 + "K" : k(st.ctx)}`
  );
}

export default function (pi: ExtensionAPI) {
  let timer: ReturnType<typeof setInterval> | null = null;
  let ui: any = null;
  let busy = false;

  async function poll() {
    if (busy || !ui) return;
    busy = true;
    try {
      const r = await fetch(URL_STATS, { signal: AbortSignal.timeout(1000) });
      if (r.ok) ui.setStatus(KEY, fmt(await r.json()));
    } catch {
      // server not reachable: leave the last status
    } finally {
      busy = false;
    }
  }

  function start(ctx: any) {
    if (!ctx?.hasUI) return;
    ui = ctx.ui;
    if (!timer) timer = setInterval(poll, 250);
    poll();
  }

  async function stop(ctx: any) {
    if (timer) clearInterval(timer);
    timer = null;
    if (ctx?.hasUI) ui = ctx.ui;
    setTimeout(poll, 100); // final numbers of the last request
  }

  pi.on("session_start", async (_e, ctx) => {
    if (!ctx?.hasUI) return;
    ui = ctx.ui;
    poll();
  });
  pi.on("agent_start", async (_e, ctx) => start(ctx));
  pi.on("turn_start", async (_e, ctx) => start(ctx));
  pi.on("agent_end", async (_e, ctx) => stop(ctx));
  pi.on("session_shutdown", async () => {
    if (timer) clearInterval(timer);
    timer = null;
  });
}
