# The agent harness: getting more out of a small model without training it

Once the engine was near the hardware's limit, the next question was how much useful work a 9B model can do as a coding agent, with no fine-tuning or post-training: only better tools.

The harness runs on the [`pi`](https://www.npmjs.com/package/@earendil-works/pi-coding-agent) coding agent. `tools/pi-bonsai` starts the model server, loads the extensions below, and stops the server on exit.

## The principle

On a local model, every tool result costs prefill time, and every failed tool call costs a whole turn (a prefill plus a decode round trip). So each tool change either shrinks what the model has to read, or removes a wasted turn. Much of this follows SWE-agent's agent-computer-interface findings: summarized search, windowed reads, lint on edit, explicit empty output.

## The tools

### `grep` (`tools/pi-bonsai-search.ts`, replaces pi's built-in)
- Ripgrep, respects `.gitignore`, skips binaries, truncates long lines.
- Up to 60 matches: line-numbered matches grouped under each file, optional context lines.
- More than 60: match counts per file, plus "narrow it with path, glob or a more specific pattern". A small model drowns in a wall of matches; a summary lets it choose.
- No matches: retries case-insensitively and says so. An invalid regex is retried as a literal string. Both save a turn.

### Edit safety (`tools/pi-bonsai-aci.ts`)
- After every edit or write, a syntax check runs (Python, JS, shell, Zig, Go, Ruby, TOML, JSON).
- If the edit broke a file that parsed before, the edit is **reverted** and the model gets a one-line parser error. It never builds on a broken file.
- An edit whose old text is not found gets the closest matching lines with line numbers (whitespace-blind), so the retry can copy the exact text instead of re-reading the file.
- A command with no output says "(command succeeded with no output)" instead of returning nothing, which small models misread as failure.

### `web_search` and `web_fetch` (`tools/pi-bonsai-web.ts`)
- Search goes to free, keyless search services built for agents first (Exa and Parallel public MCP endpoints), then falls back to a DuckDuckGo + Brave scraper that merges results by agreement and dedupes by site. `BONSAI_SEARCH=scrape` keeps queries off the services.
- Each result carries its most relevant passage, not the page intro, in about 2.5K characters total. Often the model can answer from the search results alone.
- `web_fetch` takes an optional `query` and returns only the matching paragraphs. GitHub file URLs are fetched raw. Pages that need JavaScript or block bots are read through the search services' fetch.
- Measured: 0.6–1.3 s per search vs 1.2–1.9 s for the scraper, with far more on-target results.

### `browser` (`tools/pi-bonsai-browser.ts`)
A headless Chrome over the DevTools protocol, shaped for a model that cannot see.
- From agent-browser and Playwright MCP: a persistent session, batched actions in one call, and a `snapshot` that lists only interactive elements with `@e` refs to click or type into.
- Added for canvas games: `canvas` draws the canvas as an ASCII picture with a color legend, and warns when the canvas was never sized (the 300×150 browser default) or is blank. `eval` reads JS state. `key` and `hold` play the game. Console errors since the last call are appended to every result.

### Server-side forgiveness (`tools/bonsai_server.py`)
- Tool-name and parameter aliases: `read_file` → `read`, `shell` → `bash`, `str_replace` → `edit`, `file_path` → `path`, `old_str` → `oldText`, and so on. They are matched only against the tools the client offered. A small model's near-miss call still works.
- A stable prompt prefix: the working directory and date are moved out of the system prompt, so the cached system-prompt state is reused across projects and days (first request 27 s → 3 s).
- Compaction that reuses the engine's cached conversation state instead of re-prefilling it (implemented; not yet measured end to end).

### Caps and the system prompt (`tools/pi-bonsai-caps.ts`, `tools/pi-bonsai-system.md`)
- Per-model caps: the 9B reads up to 250 lines and 8,000 characters per tool result (it prefills ~250 tok/s); the 27B 150 lines and 3,000 characters. Long results keep the head and tail with a note on how to narrow.
- A short system prompt, templated with those numbers, that teaches one loop: locate → read the window → edit → verify by running.
- Thinking is on by default for the 9B.

## Results

| Task (9B) | Result | Time |
|---|---|---:|
| Fix a planted off-by-one bug and run the test | fixed, verified, 9 tool calls | 45 s |
| Repo question needing a `file:line` answer | grep → 3 targeted reads → correct | 22 s |
| Web question (Zig 0.15 stdout API) | 1 search, 0 fetches, correct with 3 citations | 23 s |

## The long-task test, and what it taught

`bench/agent/game1/TASK.md` asks for an original one-button cave-flyer canvas game, from scratch, with web search allowed.

The 9B wrote 430 lines in 145 seconds. The code was clean, passed the syntax check, and rendered a start screen. It was not playable: the canvas was never sized, the player's position never updated from its velocity, per-frame constants were mixed with per-second time steps, obstacles never spawned, and the score counted frames.

None of these are hard bugs. The model simply never ran what it wrote, because nothing let it. Capability was not the bottleneck; feedback was. The `browser` tool was built from that failure, so the model can play-test its own canvas output. Whether the 9B uses it unprompted is the next experiment. The game files in `bench/agent/game1/` are the model's own output, unedited.
