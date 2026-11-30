// pi extension for pi-bonsai: agent-computer interface fixes for a small local model (after SWE-agent's ACI findings).
// Each one saves a wasted turn (a full prefill + decode round trip):
//  1. Syntax check after edit/write. If an edit breaks a file that parsed before, the edit is reverted and the
//     model gets the parser error, so it never builds on a broken file (SWE-agent's lint-on-edit).
//  2. An edit whose oldText is not in the file gets the closest matching lines (with line numbers) appended,
//     so the retry can copy the exact text instead of re-reading the file.
//  3. A command with no output says so explicitly instead of returning an empty result.
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { extname, isAbsolute, resolve } from "node:path";

type Check = (path: string, text: string) => string | null; // null = OK, else error text

function run(cmd: string, args: string[]): string | null {
  try {
    execFileSync(cmd, args, { timeout: 8000, stdio: ["ignore", "pipe", "pipe"] });
    return null;
  } catch (e: any) {
    if (e?.code === "ENOENT") return null; // checker not installed: skip
    if (e?.signal) return null; // timeout: do not block the edit
    const out = `${e?.stderr ?? ""}${e?.stdout ?? ""}`.trim();
    return out ? out.split("\n").slice(-12).join("\n") : "syntax check failed";
  }
}

const PY = `import ast, sys
src = open(sys.argv[1], encoding="utf-8").read()
try:
    ast.parse(src, sys.argv[1])
except SyntaxError as e:
    sys.exit("line %s: %s\\n    %s" % (e.lineno, e.msg, (e.text or "").rstrip()))
`;
const TOML = "import tomllib,sys\ntomllib.load(open(sys.argv[1],'rb'))";

const CHECKS: Record<string, Check> = {
  ".py": (p) => run("python3", ["-c", PY, p]),
  ".js": (p) => run("node", ["--check", p]),
  ".mjs": (p) => run("node", ["--check", p]),
  ".cjs": (p) => run("node", ["--check", p]),
  ".sh": (p) => run("bash", ["-n", p]),
  ".bash": (p) => run("bash", ["-n", p]),
  ".zig": (p) => run("zig", ["ast-check", p]),
  ".go": (p) => run("gofmt", ["-e", "-l", p]),
  ".rb": (p) => run("ruby", ["-c", p]),
  ".toml": (p) => run("python3", ["-c", TOML, p]),
  ".json": (_p, t) => {
    try {
      JSON.parse(t);
      return null;
    } catch (e: any) {
      return String(e?.message ?? e);
    }
  },
};

function checkFile(path: string, text: string): string | null {
  const c = CHECKS[extname(path).toLowerCase()];
  return c ? c(path, text) : null;
}

function absPath(p: string, cwd: string): string {
  return isAbsolute(p) ? p : resolve(cwd, p);
}

// Closest window of lines in `file` to `needle` (whitespace-insensitive line similarity).
function closest(file: string, needle: string): string | null {
  const norm = (s: string) => s.replace(/\s+/g, ""); // whitespace-blind: catches spacing/indent slips
  const lines = file.split("\n");
  const want = needle.split("\n").map(norm).filter((s) => s.length > 0);
  if (want.length === 0 || lines.length === 0) return null;
  const n = Math.max(1, needle.split("\n").length);
  const set = new Map<string, number>();
  for (const w of want) set.set(w, (set.get(w) ?? 0) + 1);
  let best = -1, bestAt = 0;
  for (let i = 0; i + 1 <= lines.length; i++) {
    const seen = new Map(set);
    let score = 0;
    for (let j = i; j < Math.min(lines.length, i + n); j++) {
      const k = norm(lines[j]);
      const c = seen.get(k);
      if (c) { score++; seen.set(k, c - 1); }
    }
    if (score > best) { best = score; bestAt = i; }
  }
  if (best <= 0) return null;
  const from = Math.max(0, bestAt - 2), to = Math.min(lines.length, bestAt + n + 2);
  const body = lines.slice(from, to).map((l, i) => `${String(from + i + 1).padStart(5)}  ${l}`).join("\n");
  return `Closest match (${best}/${want.length} lines equal), lines ${from + 1}-${to}:\n${body}`;
}

export default function (pi: ExtensionAPI) {
  const before = new Map<string, { path: string; text: string | null; ok: boolean }>();

  pi.on("tool_call", async (event: any, ctx: any) => {
    if ((event.toolName !== "edit" && event.toolName !== "write") || !event.input?.path) return;
    const p = absPath(String(event.input.path), ctx?.cwd ?? process.cwd());
    const text = existsSync(p) ? readFileSync(p, "utf8") : null;
    before.set(event.toolCallId, { path: p, text, ok: text === null ? true : checkFile(p, text) === null });
  });

  pi.on("tool_result", async (event: any) => {
    const tool = event.toolName;
    const content: any[] = Array.isArray(event.content) ? event.content : [];
    const textOf = () => content.filter((c) => c?.type === "text").map((c) => c.text).join("\n");

    if (tool === "bash" && !event.isError && textOf().trim() === "") {
      return { content: [{ type: "text", text: "(command succeeded with no output)" }] };
    }

    if (tool !== "edit" && tool !== "write") return;
    const snap = before.get(event.toolCallId);
    before.delete(event.toolCallId);
    if (!snap) return;

    if (event.isError) {
      if (tool !== "edit" || snap.text === null) return;
      const edits: any[] = Array.isArray(event.input?.edits) ? event.input.edits : event.input?.oldText ? [event.input] : [];
      const hints = edits
        .filter((e) => typeof e?.oldText === "string" && !snap.text!.includes(e.oldText))
        .map((e) => closest(snap.text!, e.oldText))
        .filter(Boolean);
      if (hints.length === 0) return;
      return { content: [...content, { type: "text", text: `\n${hints.join("\n\n")}\nCopy oldText exactly from these lines (no line numbers).` }] };
    }

    if (!existsSync(snap.path)) return;
    const now = readFileSync(snap.path, "utf8");
    const err = checkFile(snap.path, now);
    if (!err) return;
    if (snap.text !== null && snap.ok) {
      writeFileSync(snap.path, snap.text, "utf8");
      return {
        isError: true,
        content: [{ type: "text", text: `${tool} REVERTED: the change would leave ${snap.path} with a syntax error, so the file is unchanged.\n${err}\nFix the change and try again.` }],
      };
    }
    return { content: [...content, { type: "text", text: `\nWarning: ${snap.path} has a syntax error now:\n${err}` }] };
  });
}
