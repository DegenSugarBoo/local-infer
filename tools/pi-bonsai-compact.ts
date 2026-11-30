// pi extension for pi-bonsai: cache-reusing compaction.
// pi's default compaction sends a fresh summarization prompt (different system prompt), so the local
// engine must prefill ~9K tokens from scratch (~4 min). Instead, ask the server to append a
// "summarize the above" turn to the conversation it already holds in its KV/GDN state: only the
// instruction (~300 tokens) is prefilled. Any problem -> return nothing, and pi runs its default compaction.
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const PORT = process.env.BONSAI_PORT ?? "8090";
const URL_SUM = `http://127.0.0.1:${PORT}/v1/bonsai/summarize`;

const FORMAT = `## Goal
[What the user is trying to accomplish]

## Constraints & Preferences
- [Requirements mentioned by user]

## Progress
### Done
- [x] [Completed tasks]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues, if any]

## Key Decisions
- **[Decision]**: [Rationale]

## Next Steps
1. [What should happen next]

## Critical Context
- [Data needed to continue: exact file paths, function names, commands, error messages, values]`;

function textOf(m: any): string {
  const c = m?.content;
  if (typeof c === "string") return c;
  if (Array.isArray(c)) return c.filter((p: any) => p?.type === "text").map((p: any) => p.text ?? "").join("");
  return "";
}

function fileLists(ops: any): { readFiles: string[]; modifiedFiles: string[] } {
  const toArr = (x: any): string[] => (x ? Array.from(x as Iterable<string>) : []);
  const modified = new Set([...toArr(ops?.written), ...toArr(ops?.edited)]);
  const readFiles = toArr(ops?.read).filter((f) => !modified.has(f)).sort();
  return { readFiles, modifiedFiles: Array.from(modified).sort() };
}

export default function (pi: ExtensionAPI) {
  pi.on("session_before_compact", async (event: any, ctx: any) => {
    const { preparation, customInstructions, reason, signal } = event;
    // Overflow: the turn that overflowed never reached the model, so the server's state is behind.
    if (reason === "overflow") return;

    // Make sure the server's last conversation is this session's: its prompt must contain
    // the first and last user messages being summarized.
    const users = (preparation?.messagesToSummarize ?? []).filter((m: any) => m?.role === "user");
    const checks = [textOf(users[0]), textOf(users[users.length - 1])].filter((t) => t.trim().length > 0);

    const instructions =
      "Stop the task now. Do NOT call tools and do NOT continue the work. Write a structured summary of " +
      "this whole conversation so far so that another agent can continue it without the history. " +
      "The most recent messages will stay visible after this, so spend most detail on older work. " +
      "Use exactly this format (no preamble):\n\n" + FORMAT +
      (customInstructions ? `\n\nAdditional focus: ${customInstructions}` : "");

    const ui = ctx?.hasUI ? ctx.ui : null;
    ui?.notify("Compacting in place (reusing the model's cache)…", "info");
    try {
      const r = await fetch(URL_SUM, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ instructions, check: checks, max_tokens: 1500 }),
        signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(15 * 60_000)]) : AbortSignal.timeout(15 * 60_000),
      });
      const j: any = await r.json().catch(() => ({}));
      if (!r.ok || !j.summary || j.summary.length < 80) {
        ui?.notify(`In-place compaction unavailable (${j?.error?.message ?? r.status}); using pi's default.`, "warning");
        return;
      }
      const { readFiles, modifiedFiles } = fileLists(preparation.fileOps);
      let summary = j.summary.trim();
      if (readFiles.length) summary += `\n\n<read-files>\n${readFiles.join("\n")}\n</read-files>`;
      if (modifiedFiles.length) summary += `\n\n<modified-files>\n${modifiedFiles.join("\n")}\n</modified-files>`;
      ui?.notify(
        `Compacted in ${(j.total_ms / 1000).toFixed(0)}s (reused ${j.reused_tokens} of ${j.prompt_tokens} prompt tokens).`,
        "info",
      );
      return {
        compaction: {
          summary,
          firstKeptEntryId: preparation.firstKeptEntryId,
          tokensBefore: preparation.tokensBefore,
          details: { readFiles, modifiedFiles, inPlace: true },
        },
      };
    } catch (e: any) {
      if (signal?.aborted) return { cancel: true };
      ui?.notify(`In-place compaction failed (${e?.message ?? e}); using pi's default.`, "warning");
      return;
    }
  });
}
