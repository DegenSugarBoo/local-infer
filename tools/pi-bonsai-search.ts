// pi extension for pi-bonsai: a grep tool shaped for a small local model (replaces pi's built-in grep).
// After SWE-agent's ACI finding that terse, summarized search output beats raw match dumps:
//  - few matches: line-numbered matches grouped under each file (optionally with context lines)
//  - many matches: a per-file count summary instead of a wall of lines, plus how to narrow it
//  - no matches: says so, and retries case-insensitively / as a literal so the model does not waste a turn
// Respects .gitignore (ripgrep), skips binary files, truncates long lines.
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { execFile } from "node:child_process";
import { isAbsolute, resolve } from "node:path";

const MAX_LINES = Number(process.env.BONSAI_GREP_LINES ?? 60); // match lines shown before switching to a summary
const MAX_FILES = 25;

function rg(args: string[], cwd: string, signal?: AbortSignal): Promise<{ code: number; out: string; err: string }> {
  return new Promise((res) => {
    execFile("rg", ["--no-config", ...args], { cwd, maxBuffer: 32 * 1024 * 1024, encoding: "utf8", signal, timeout: 30000 }, (e: any, out, err) =>
      res({ code: e ? (typeof e.code === "number" ? e.code : 2) : 0, out: out ?? "", err: err ?? "" }),
    );
  });
}

const text = (t: string) => ({ content: [{ type: "text" as const, text: t }], details: {} });

export default function (pi: ExtensionAPI) {
  pi.registerTool({
    name: "grep",
    label: "Grep",
    description:
      "Search file contents with ripgrep (respects .gitignore). Few matches: returns `file` then `line: text` lines. " +
      `More than ${MAX_LINES} matches: returns match counts per file instead; narrow with path, glob or a more specific pattern. ` +
      "If nothing matches it also tries case-insensitive.",
    promptSnippet: "grep: search code for a regex; line-numbered matches, or per-file counts when there are many",
    promptGuidelines: [
      "Use grep (not bash) to find code: a function name, an error string, a config key. Then read only the lines around the hit.",
    ],
    parameters: Type.Object({
      pattern: Type.String({ description: "Regex (Rust syntax), or a plain string with literal=true" }),
      path: Type.Optional(Type.String({ description: "File or directory to search (default: current directory)" })),
      glob: Type.Optional(Type.String({ description: "Only files matching this glob, e.g. '*.py' or 'src/**/*.ts'; prefix '!' to exclude" })),
      ignoreCase: Type.Optional(Type.Boolean({ description: "Case-insensitive (default false)" })),
      literal: Type.Optional(Type.Boolean({ description: "Treat pattern as a plain string (default false)" })),
      context: Type.Optional(Type.Number({ description: "Lines of context around each match, 0-5 (default 0)" })),
      files_only: Type.Optional(Type.Boolean({ description: "Only list the matching files with counts" })),
    }),
    async execute(_id, p: any, signal, _u, ctx: any) {
      const cwd = ctx?.cwd ?? process.cwd();
      let target = String(p.path ?? ".").replace(/^@/, "") || ".";
      if (!isAbsolute(target)) target = resolve(cwd, target);
      const ctxN = Math.max(0, Math.min(5, Math.floor(Number(p.context ?? 0)) || 0));
      const base = ["--max-columns", "200", "--max-columns-preview", "--no-messages"];
      if (p.glob) base.push("--glob", String(p.glob).replace(/^\.\//, ""));
      const pattern = String(p.pattern ?? "");
      if (!pattern) return text("grep error: empty pattern");

      const attempt = async (icase: boolean, lit: boolean) => {
        const flags = [...base, ...(icase ? ["-i"] : []), ...(lit ? ["-F"] : [])];
        const c = await rg([...flags, "--count-matches", "--with-filename", "--", pattern, target], cwd, signal);
        return { flags, c };
      };

      let note = "";
      let { flags, c } = await attempt(!!p.ignoreCase, !!p.literal);
      if (c.code === 2 && !p.literal && /regex parse error|error parsing/i.test(c.err)) {
        ({ flags, c } = await attempt(!!p.ignoreCase, true));
        note = "(pattern was not a valid regex; searched it as a literal string)\n";
      }
      if (c.code === 2 && c.out.trim() === "") return text(`grep error: ${c.err.trim().split("\n").slice(0, 3).join(" ") || "rg failed"}`);
      if (c.out.trim() === "" && !p.ignoreCase) {
        const r = await attempt(true, !!p.literal || note !== "");
        if (r.c.out.trim() !== "") {
          ({ flags, c } = r);
          note += "(no exact-case matches; these are case-insensitive)\n";
        }
      }
      if (c.out.trim() === "") return text(`No matches for ${JSON.stringify(pattern)} in ${p.path ?? "."}${p.glob ? ` (glob ${p.glob})` : ""}.`);

      const rel = (f: string) => (f.startsWith(cwd + "/") ? f.slice(cwd.length + 1) : f);
      const counts = c.out
        .trim()
        .split("\n")
        .map((l) => {
          const i = l.lastIndexOf(":");
          return { file: rel(l.slice(0, i)), n: parseInt(l.slice(i + 1), 10) || 0 };
        })
        .sort((a, b) => b.n - a.n || a.file.localeCompare(b.file));
      const total = counts.reduce((s, x) => s + x.n, 0);

      if (p.files_only || total > MAX_LINES) {
        const shown = counts.slice(0, MAX_FILES).map((x) => `${x.n.toString().padStart(5)}  ${x.file}`);
        const more = counts.length > MAX_FILES ? `\n  ... ${counts.length - MAX_FILES} more files` : "";
        const hint = p.files_only ? "" : `\nToo many to list. Narrow it: path to one of these files/dirs, glob, or a more specific pattern.`;
        return text(`${note}${total} matches in ${counts.length} files:\n${shown.join("\n")}${more}${hint}`);
      }

      const r = await rg([...flags, "-n", "--with-filename", "--heading", "--color", "never", ...(ctxN ? ["-C", String(ctxN)] : []), "--", pattern, target], cwd, signal);
      const out = r.out
        .split("\n")
        .map((l) => (l.startsWith(cwd + "/") ? l.slice(cwd.length + 1) : l))
        .join("\n")
        .trim();
      return text(`${note}${total} matches in ${counts.length} files:\n${out}`);
    },
  });
}
