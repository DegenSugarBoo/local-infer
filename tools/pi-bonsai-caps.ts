// pi extension for pi-bonsai: keep tool output small. Every token a tool returns is prefilled by the
// local model, so a 400-line read costs ~1 min on the 27B (~15 s on the 9B). pi-bonsai sets the caps per model. Caps:
//  - read: at most READ_LINES lines per call (the model pages with offset/limit)
//  - every tool result: at most MAX_CHARS characters of text, keeping the head and the tail
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const READ_LINES = Number(process.env.BONSAI_READ_LINES ?? 150);
const MAX_CHARS = Number(process.env.BONSAI_TOOL_CHARS ?? 3000);

function cap(text: string, tool: string): string {
  if (text.length <= MAX_CHARS) return text;
  const head = Math.floor(MAX_CHARS * 0.6);
  const tail = MAX_CHARS - head;
  const cut = text.length - head - tail;
  const hint =
    tool === "bash"
      ? "narrow the command with grep/head/tail/sed -n"
      : tool === "read"
        ? "use read with a smaller offset/limit"
        : "ask for a smaller part";
  return `${text.slice(0, head)}\n\n[... ${cut} characters cut to save time; ${hint} ...]\n\n${text.slice(-tail)}`;
}

export default function (pi: ExtensionAPI) {
  pi.on("tool_call", async (event: any) => {
    if (event.toolName !== "read" || !event.input) return;
    const lim = Number(event.input.limit);
    if (!Number.isFinite(lim) || lim <= 0 || lim > READ_LINES) event.input.limit = READ_LINES;
  });

  pi.on("tool_result", async (event: any) => {
    if (!Array.isArray(event.content)) return;
    let changed = false;
    const content = event.content.map((p: any) => {
      if (p?.type !== "text" || typeof p.text !== "string" || p.text.length <= MAX_CHARS) return p;
      changed = true;
      return { ...p, text: cap(p.text, event.toolName) };
    });
    if (changed) return { content };
  });
}
