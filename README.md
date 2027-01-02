# barehand

`barehand` is a minimal, Rust-based coding agent harness inspired by [microsoft/FreeHand](https://github.com/microsoft/FreeHand).

`barehand` gives a frontier model a short runtime description, a single `bash` tool, direct read-write access to its own conversation transcript, and a per-turn telemetry meter, leaving task strategy and context management to the model.

## Status

As of 2026-12-19, `barehand` ships a runnable interactive, headless, and container CLI on `main`. The current implementation includes these pieces:

- `crates/barehand-core`: zero-dependency pure types, cost accounting, UTF-8 middle truncation, image sniffing, retry decisions, and Anthropic cache-breakpoint selection with Kani proofs.
- `src/providers/`: OpenAI Responses (`openai-responses`), Anthropic Messages (`anthropic`, also for Claude on Google Cloud), and OpenAI Chat Completions (`openai-chat`, also for compatible hosts) providers with SSE streaming, 4-slot Anthropic prompt caching, custom HTTP headers, unified retries, and cross-provider transcript conversion.
- `src/transcript.rs` and `src/agent.rs`: editable `transcript.json` persistence, two-stage rollback, `bash` execution, timed hooks, crash recovery, and the 8-step recovery cascade.
- `src/cli.rs` and `src/main.rs`: interactive REPL with slash commands, headless (`-p`), and container (`--session`) modes, plus folder trust prompts and signal handling.
- `verification/tla/`: TLA+ models for transcript lifecycle and recovery cascade invariants.

Track remaining work in [docs/implementation-plan.md](docs/implementation-plan.md) and the repository issues.

## Quick start

Building requires Rust 1.89 or newer. Build the release binary from the repository root:

```sh
cargo build --release
```

Store an API key with `barehand login`, or export `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` in your shell:

```sh
./target/release/barehand login anthropic
```

With a custom `api_key_env`, the key comes from that variable, or from `barehand login <VAR>`. If `api_base` is custom too, the key stored with `barehand login anthropic` (or `openai`) is not used, so that it never goes to another host.

Without a [preset](#presets), which has rules of its own, `--provider` with another provider than the one in `config.json` does not use the `api_key_env` there, so that the key of one company does not go to another. The new provider's usual variable applies. barehand prints a warning that names it, unless it is the one that was configured, or no key is used (`"auth": "none"`, or [Claude on Vertex AI](#claude-on-google-cloud-vertex-ai)). To choose another variable, pass `--api-key-env`. The configured one stays in use if both providers have the same usual variable (`openai-responses` and `openai-chat`), or if the key goes to the same address as before: with an `api_base` in `config.json` that `--api-base` does not change, such as a gateway for several providers (but not if that file has `"auth": "none"`, so that the key never went there). A `config.json` without a `provider` counts as one for `openai-responses`, the default.

The same goes for a container (`--session <dir>`) whose `config.json` names another provider than yours and has no `api_key_env`: it does not use the one in your `$BAREHAND_HOME/config.json`. There is no warning. The exceptions are the same: both providers have the same usual variable, or your file has an `api_base` that the container's does not replace. To choose another variable than the provider's usual one, set `api_key_env` in the container's `config.json`, or pass `--api-key-env`. With `--provider`, what counts is the provider in the file that `api_key_env` comes from. An `--api-base` that replaces the address of the second exception also drops the variable, with a warning.

Start an interactive session with Anthropic or OpenAI Responses:

```sh
./target/release/barehand --provider anthropic --model claude-sonnet-5-5
./target/release/barehand --provider openai-responses --model gpt-5.4
```

To run a single task headless and print the final reply to stdout, pass `-p`:

```sh
./target/release/barehand --provider anthropic --model claude-sonnet-5-5 -p "Summarize this repository."
```

Add `--json` to stream events (text, tool calls, usage, errors, and the final status) to stdout as JSON lines while the task runs. The schema is in [docs/design-spec.md](docs/design-spec.md#headless-jsonl-events---json).

To call `barehand` from a script or another agent, see [Headless delegation](docs/design-spec.md#headless-delegation): exit codes, what goes to stdout and stderr, folder trust, parallel runs, and how to find a session again. A headless run never asks for folder trust: in a folder you have not trusted, it leaves out `AGENTS.md`, `CLAUDE.md`, and project skills. To trust one from a script, run `barehand trust [<dir>]`; `--decline` records the opposite, and `--remove` forgets the decision. It covers every folder below as well, except those with their own decision, which keep it. The command refuses to run inside a `barehand` session, so that a model does not trust a folder by accident. That is not a security boundary, because a shell can get around it.

To teach another agent to delegate to `barehand`, answer questions about it, and file issues, run `barehand skill install`. It copies the [skill](contrib/skills/barehand/SKILL.md) built into the binary to `~/.agents/skills/barehand/`. Pass `--project` to install into the current directory's `.agents/skills/`, or `--dir <path>` for the skills directory of another agent, such as `~/.claude/skills`. After you update `barehand`, run it again with `--force` to replace the old copy, including any edits you made to it. `barehand` tells its own model about skills in `~/.agents/skills/` and `$BAREHAND_HOME/skills/` in any folder, and about those in `.agents/skills/` and `.barehand/skills/` of trusted folders. That includes this skill once it is installed in one of them; it tells `barehand` to delegate to itself only when you ask.

To drive a session from another program, such as an editor or a UI, run `barehand --rpc`: it reads commands from stdin and writes the same events to stdout. The protocol is in [docs/design-spec.md](docs/design-spec.md#rpc-mode---rpc).

In interactive mode, use these slash commands:

- `/model <name>`: switch models for the current run.
- `/model <provider> <name>`: also switch to another provider (`openai-responses`, `anthropic`, or `openai-chat`). See [Switching the provider](#switching-the-provider).
- `/model <preset>`: switch to a provider, model, and effort you gave a name. See [Presets](#presets).
- `/session`: show the current session's ID, directory, and cache key.
- `/context` and `/cost`: show context usage and session cost. Between turns, the prompt shows both in short, such as `61k (31%) | $0.43`.
- `/output [n]`: show the full output of tool call `n`, or of the last one. While a turn runs, it shows at most the last 200 lines (and 32 KB).
- `/new` and `/fork`: start a session, or go on in a copy of this one.
- `/resume`: choose a session from a list. Type to filter it by title, directory, or ID (letters may be left out), `Enter` opens the selected one, and `Esc` or `Ctrl-C` goes back. Without a terminal, it prints the latest sessions.
- `/resume <prefix>`: open the session whose ID starts with `prefix`.
- `/reopen`: go back to the old session after `barehand` continued it in a fresh one.
- `/edit`: open the session's `transcript.json` in `$VISUAL` or `$EDITOR`. A valid edit is in the next request; an invalid one is reported and stays in the file for you to repair. Until then, the conversation is not saved and the model cannot run commands; the repair saves what was said meanwhile.
- `/compact`: replace the older part of the conversation with a summary that the model writes, to free context. The first message and about the last 20,000 tokens stay as they are, and the full transcript is kept in the session's `log/outputs/`. `Ctrl-C` stops it. To have this happen by itself, see [`compaction`](docs/design-spec.md#configuration-schema-configjson).
- `/undo`: put the files of the folder back to how they were before the last turn. Run it again to go one more turn back. If you changed one of these files since the turn, nothing happens and you get a list. `/undo --force` restores them anyway, but saves the files as they are now first: a plain `/undo` after it brings them back, and another `/undo --force` goes one more turn back.
- `/<skill> [arguments]`: have the model use one of your skills, or one of the project if you trust the folder. Built-in commands win over a skill with the same name. The model gets a list of your skills with short descriptions; `barehand skill list [<name>...]` prints the full ones.
- `/exit`: save the session as idle and quit.

Start a line with `!` to run a shell command yourself, such as `!git status`. It runs in the session's working directory with the same environment as the model's commands (see `shell_environment_policy`), and the model does not see it. `!!git diff` also adds the command and its output to your next message; `!!` alone drops what is waiting. `Ctrl-C` stops the command. It gets no input, so programs that ask for something, such as a password, do not work. With `--no-tools`, these commands are refused.

Your commands and the model's have the functions, aliases, options, resource limits, and `PATH` of your login shell (`~/.bash_profile`). It runs once, when the session is opened, so changes to it count from the next time you open one. Other variables that it exports are not taken over: export them where you start `barehand`, or set them in `shell_environment_policy`. Functions are taken over also if they need such a variable. Without it they fail, even if there is a program with the same name: `nvm`, for example, needs `NVM_DIR`, and `conda` needs `CONDA_EXE`.

`Enter` sends the prompt. `Ctrl+J` or `Shift+Enter` starts a new line (not every terminal reports `Shift+Enter`), and a multiline paste stays one message. `Up` and `Ctrl+R` bring back earlier prompts, which `barehand` keeps across sessions in `$BAREHAND_HOME/history` (the last 10,000, readable only by you). To turn the file off, set `"prompt_history": false` in `$BAREHAND_HOME/config.json`; delete the file to clear it.

`Tab` completes the command or skill at the start of a prompt (`/res` becomes `/resume`), and a file or folder after an `@` (`@src/ma`), one folder at a time. If there are several matches, it adds what they have in common and lists them; type on to narrow them down. Files that git ignores are left out, and hidden ones appear once you type the dot. Skills of a project are only offered if you trust the folder. Paths with spaces are escaped (`@my\ notes.txt`), or quoted if you started with a quote. Unless it is an image, the model gets the path as text, not the contents of the file.

To show the model an image (PNG, JPEG, GIF, or WEBP), name it in the prompt as `@path/to/image.png`, or drop the file on the terminal. Quote a path with spaces (`@"my shot.png"`) or put a backslash in front of them. `Ctrl+V` puts the image on the clipboard into the prompt, and `/paste [message]` does the same as a command. On Linux that needs `wl-paste` (Wayland, in the package `wl-clipboard`) or `xclip` (X11). The session keeps a copy, so you can delete the file afterwards. A pasted image is also saved in the system's temporary folder, readable only by you. If an image is missing, unsupported, or too large (about 7.5 MB for the Claude API and Vertex AI, 3.75 MB for the `anthropic` provider at another `api_base`, 20 MB for the others, or `image_max_bytes`), nothing is sent and your text stays in the prompt. The `anthropic` provider gets an image with a side over 3000 pixels as a smaller copy, so coordinates that the model gives refer to the copy, whose longest side is 3000 pixels. To mention such a file without attaching it, put its name in backquotes. With `-p`, `@path` is plain text.

While a turn runs, the right end of the prompt line shows what it waits for and for how long, such as `⠹ waiting for model 6s` or `⠹ running 1m 12s`. The time starts again with each step. Not every model says when it thinks; then `waiting for model` stays until it answers. To leave out the spinner, set `"spinner": false` in `$BAREHAND_HOME/config.json`.

You can also type while a turn runs. What you send then is queued, and the model gets it with its next call; if the turn ends before that, it is answered in a turn of its own. Of the slash commands, `/help`, `/session`, `/context`, `/cost`, and `/output` work during a turn; `/context` and `/cost` then show the values after the last model call. The others and `!` commands do not. `Ctrl-C` stops the turn: your draft stays, and queued messages are saved, but not answered until you send the next one.

For `/undo`, `barehand` takes a snapshot of the folder before and after each turn of an interactive session, in `$BAREHAND_HOME/snapshots`, and tells the model with your next message which files you restored. It works in any folder but your home folder, needs `git`, and leaves the index, refs, and objects of the project's own repository as they are. What an undo replaces is saved first, and its report has a command that writes it to a folder. Not covered are what `.gitignore` names, `node_modules/`, `.venv/`, and `__pycache__/` folders, files over 1 MB, other git repositories inside the folder, and everything outside it, including git commits. What you change yourself while a turn runs counts as part of the turn, unless the turn runs no command (or `post_turn` hook). The last 20 turns per folder are kept, for at most 7 days. In a very large folder, the first snapshot can take several sessions: each stops after 30 seconds, and the next one goes on from there. To turn this off, set `"undo_snapshots": false` in `$BAREHAND_HOME/config.json`; you can delete the `snapshots` folder at any time.

A new session is saved when it is first needed: with a message, a `!` command, `/fork`, or a `/model` command that changes the provider. So opening `barehand` and leaving again leaves nothing behind.

Pass `-c` to continue the most recent session in the current directory, or `--resume <prefix>` (optionally with `--fork`) to reopen a specific session. Both also work with `-p`, which appends the prompt to that session and runs headless.

When you return to a large session after its prompt cache has expired, resending it all is expensive. In interactive mode, `barehand` then continues in a fresh session that can read the old one, tells you so, and keeps counting towards the same `--max-cost`. `/reopen` undoes that until the fresh session has run a command, `--full` always resends, and `--fresh` starts fresh right away. Headless runs resend unless you pass `--on-cold fresh` or `--on-cold fail`. The limits and details are in [docs/design-spec.md](docs/design-spec.md#cold-sessions).

For such a session, the prompt also shows how long the cache will last (`cache warm 12 min | 310k (31%) | $1.10`). To have the model write a savepoint shortly before it expires, from which a fresh session then starts, set `"auto_savepoint": true` in `$BAREHAND_HOME/config.json`. It is off by default because it costs one model call that you did not type. It never happens in headless runs. `barehand transcript digest <session>` prints a short version of any session. `barehand trace body <session> <n>` prints a request exactly as it was sent, and `barehand cache points <session>` lists the [live cache entries](docs/design-spec.md#live-cache-entries) on Anthropic. See [Savepoints before the expiry](docs/design-spec.md#savepoints-before-the-expiry).

The list of `/resume` shows the start of the first message of each session. To have the model write a short title instead, set `"auto_title": true` in `$BAREHAND_HOME/config.json`. It is off by default because it costs one small model call per session that you did not type. It never happens in headless runs, and the conversation does not contain it. See [Session list and titles](docs/design-spec.md#session-list-and-titles).

To be told when a long turn is over, set `"notify"` in `$BAREHAND_HOME/config.json` to `"bell"` (the terminal bell) or `"osc9"` (a desktop notification in terminals that support OSC 9, such as iTerm2, WezTerm, and Ghostty). It is off by default. Turns under 30 seconds do not count, which `"notify_min_s"` changes, nor do turns you cancelled. Headless and `--rpc` runs never notify, nor does a session whose output is not a terminal.

Each command the model runs is shown as one numbered line with its exit code and duration, and a short preview of its output. On a terminal, replies are formatted as Markdown, one block at a time as they arrive. A line across the terminal separates each prompt from the output before it, and your own text is bold, so prompts are easy to find when you scroll back. When stdout is not a terminal, or `NO_COLOR` is set, everything is plain text.

To give a session a role, pass `--append-system-prompt <text>` (adds to the built-in system prompt) or `--system-prompt <text>` (replaces it). Both work in interactive and headless runs, and resumed sessions keep them. Text after `--` is sent as the first message of an interactive session:

```sh
./target/release/barehand --append-system-prompt "You are a release manager." -- "What changed since the last tag?"
```

### Switching the provider

`/model anthropic claude-sonnet-4-6` converts the history of the session, tool calls and results included, and goes on with the new provider. Its reasoning is dropped. If something is wrong, such as a missing key, nothing changes.

The new provider does not get the settings of the old one: `api_base`, `api_key_env`, `auth`, `request_extra`, `service_tier`, `max_output_tokens`, and `context_window` start with their defaults, or with what they were when the session last used that provider. For another address or key, say so in the command:

```text
/model anthropic claude-sonnet-4-6 --api-base https://gateway.example.com --api-key-env GATEWAY_KEY
```

The address is saved in the session, so it must not hold a user or password: put the key in a variable and name it with `--api-key-env`. An `--api-base` other than the provider's usual address needs `--api-key-env` or `--no-key` as well, so that the usual key does not go there unasked. To send it anyway, name its variable, such as `--api-key-env ANTHROPIC_API_KEY`.

Custom headers can hold a key too. If any are set, the switch is refused until you add `--send-headers`, which sends them to the new provider as well. Switching back to a provider that already got the same headers with the same values needs no confirmation. Only those values count as confirmed: another value under the same name is warned about when the session is reopened.

A `prompt.md` you wrote or changed is kept. Web searches the old provider ran are kept as text. If the history has an image or file that only the old provider can look up (by a file id, for example), the switch is refused until you remove it.

The session remembers the provider, model, reasoning effort, address, and key variable it was switched to, and uses them when you resume or fork it. Headers are not saved, so pass `-H` again. barehand warns if a flag may have been meant for the old provider; add `--provider` to say that it is not. If its `config.json` names the provider in use, as after switching back, the settings there apply.

## Configuration and gateways

User-level defaults live in `$BAREHAND_HOME/config.json` (default `~/.barehand/config.json`). For example, to point `barehand` at a local proxy or custom gateway with an extra HTTP header:

```json
{
  "provider": "anthropic",
  "model": "claude-sonnet-5-5",
  "api_base": "http://127.0.0.1:11434",
  "auth": "none",
  "cache_ttl": "1h",
  "extra_headers": {
    "x-project-id": "my-project"
  }
}
```

### Presets

A preset is a name for a provider, a model, and a reasoning effort. There are none built in; add your own to `$BAREHAND_HOME/config.json`:

```json
{
  "presets": {
    "sonnet": {
      "provider": "anthropic",
      "model": "claude-sonnet-5-5",
      "reasoning_effort": "medium"
    },
    "gpt": {
      "provider": "openai-responses",
      "model": "gpt-5.4",
      "reasoning_effort": "high"
    }
  }
}
```

Then start with `barehand -m sonnet` (`-m` is short for `--model`), or type `/model gpt` in a session. `provider` and `model` are required; without `reasoning_effort` the effort stays as it is.

- `--effort` replaces the preset's effort. A `--provider` other than the preset's is an error, and so is one in `/model <provider> <preset>`.
- A preset goes before a model with the same name. `model` in `config.json` is always a model, never a preset.
- With a preset for another provider than the one in `config.json`, `api_base`, `api_key_env`, `auth`, `request_extra`, `service_tier`, `max_output_tokens`, and `context_window` start with their defaults, so your key does not go to the wrong address. Pass `--api-base` and `--api-key-env` for a gateway. `extra_headers` go to every provider; `barehand` warns when a preset sends them to another one.
- A new session saves the provider, model, and effort, not the name, so changing a preset later does not change old sessions. (Not with `--session <dir>`, whose `config.json` is yours: pass the preset for every run.) A `/model` that stays with the same provider lasts for the current run only, also with a preset, and so does a preset given with `-c` or `--resume`.
- To use a preset for another provider in an existing session, open the session without it and type `/model <preset>`.

### MCP servers

The model can use the tools of MCP servers that you add to `$BAREHAND_HOME/config.json`, over stdio or streamable HTTP:

```json
{
  "mcp_servers": {
    "github": {
      "url": "https://api.githubcopilot.com/mcp/",
      "headers": { "Authorization": "Bearer ${GITHUB_TOKEN}" }
    },
    "files": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/srv/docs"],
      "env": { "LOG_LEVEL": "info" }
    }
  }
}
```

The first message of a new session names the servers, and the model runs `barehand mcp` through `bash` to use them. You can run it yourself too:

```sh
barehand mcp tools github
barehand mcp tools github get_issue
barehand mcp call files list_directory '{"path": "/srv/docs"}'
barehand mcp call files write_file - < arguments.json
```

- `${VAR}` in `headers` and `env`, but not in `url`, `command`, or `args`, stands for a variable of the environment. If the shell of the model does not have it, for example because of `shell_environment_policy`, store the value with `barehand mcp set-secret VAR`, which asks for it without showing it. One with several lines can be piped in. Spaces are kept.
- `barehand mcp` prints `${VAR}` in place of such a value, wherever the server sends it. That keeps it out of the transcript, but is not a security boundary: the model runs commands as you, so it can read `config.json`, `$BAREHAND_HOME/auth.json`, and, unless you set `shell_environment_policy`, the whole environment.
- A server that is a program is started for each call and ended after it, so it keeps nothing from one call to the next. It gets basic variables such as `PATH` and `HOME`, and otherwise only what is in its `env`.
- It is started in the current directory, and some programs run code that they find there: `npx` prefers a package in the project's `node_modules` to the one it would download. That code gets the `env` of the server. If you work in projects that you do not trust, install the server and use its absolute path as `command`.
- Images and audio are saved to files, whose paths are printed.
- A call may take 100 seconds. To change that, set `"timeout_s"` for the server; the model also has to allow the command that long.
- Servers that a project defines are ignored.

The details are in [docs/design-spec.md](docs/design-spec.md#9-optional-extensions-outside-the-core-loop).

### Headers and local servers

You can also pass custom headers per invocation with repeatable `-H "Name: Value"` flags. For the Anthropic provider, `barehand` also reads newline-separated `Name: Value` pairs from `ANTHROPIC_CUSTOM_HEADERS` below config and CLI headers.

Local Ollama servers (which expose `/v1/messages` and `/v1/responses`) work directly with `--api-base http://127.0.0.1:11434` (for `anthropic`) or `--api-base http://127.0.0.1:11434/v1` (for `openai-responses`) and `"auth": "none"` (or a dummy API key).

Reasoning effort with `openai-chat`:

- From GPT-5.4 on, OpenAI's Chat Completions accepts tools only without reasoning, so `barehand` sends `reasoning_effort: "none"` whatever effort is configured. Use `openai-responses` to keep reasoning.
- On compatible hosts it does not recognize, `barehand` sends an effort only for OpenAI and `gpt-oss` models, because some servers reject the field for models that cannot reason. Set it for other models with `"request_extra": {"reasoning_effort": "high"}`.

### Claude on Google Cloud (Vertex AI)

`barehand` can use Claude models on Google Cloud, with your Google sign-in in place of an API key. Set this in `$BAREHAND_HOME/config.json`:

```json
{
  "provider": "anthropic",
  "model": "claude-sonnet-5-5",
  "auth": "google_adc",
  "vertex": { "project": "my-project", "location": "global" }
}
```

Then sign in with `gcloud auth application-default login`, or set `GOOGLE_APPLICATION_CREDENTIALS` to the file with the key of a service account. Other kinds of credentials, such as workload identity federation, service account impersonation, or the service account of a cloud VM, are not supported. The account needs the role `roles/aiplatform.user`, and the model has to be enabled in the project's Model Garden.

- `location` is `global` (the default), `us` or `eu` for a multi-region, or a region such as `us-east5`. Regions only have Claude Sonnet 4.6 and older models.
- `model` is the ID on Vertex AI. From Claude 4.6 on it is the same as on the Claude API. Older ones have a date after an `@`: `claude-haiku-4-5@20251001`. Only Claude models work.
- `api_base` must not be set: an access token goes only to Vertex AI, and the credentials go only to Google's token endpoint, even if their file names another one. `barehand` keeps the token in memory and writes neither into the session, the call trace, or the logs. The model runs commands as you, though, so it can read the file.
- Prices are known for the global endpoint, where Google's are the same as Anthropic's. For the other locations, which cost more, for fast mode, and for models that are not in Google's list with every price (such as Claude Sonnet 4.5), the cost is unknown, and a run with `--max-cost` ends with an error after the first response. To avoid that, set `pricing_per_token`.
- `/model` cannot switch to Vertex AI from another provider unless the session has used it before. Start the session with it.

Some things differ from the Claude API:

| | On Vertex AI |
|---|---|
| Prompt cache | The same: 5 minutes and 1 hour, with the same `cache_ttl`. Each project has its own cache |
| Thinking and effort | The same |
| Images | The same limits. Only images that are sent with the request, as `barehand` does for a `path`. An image block with a URL or a file ID fails |
| `request_extra` | No `inference_geo`, `fallbacks`, code execution, web fetch, MCP connector, or Skills. Web search only as `web_search_20250305` |
| `extra_headers` | `anthropic-beta` works. `Authorization` must not be set |
| Request size | At most 30 MB |
| Claude Opus 5.6 | Fails with HTTP 403 until data sharing is turned on for the project |

This is from the documentation of [Anthropic](https://platform.claude.com/docs/en/build-with-claude/claude-models-on-google-cloud/google-managed) and [Google](https://cloud.google.com/model-garden/partner-models/pricing), checked on 2026-12-24.

## Reporting a bug

`barehand bug-report` prints a block to paste into an issue: the version and commit, OS and architecture, the configured provider, model, and API base, where `BAREHAND_HOME` is, whether an API key (or, for Vertex AI, Google credentials) was found, the latest session in the configured `workdir` (the current directory by default) and its status, and terminal details. Add `--session <id>` to include that session's provider, model, and counters (turns, tokens, cost, crashes).

It never prints API keys, `auth.json`, extra headers, prompts, or transcripts. The API base is cut to its scheme, host, and port, and a broken config file is reported by the kind and position of the error, without its values. The report does show paths, such as your home directory.

## Development

Run the workspace checks:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked
```

If you have `just`, `cargo-nextest`, `cargo-deny`, `kani`, and `cargo-mutants` installed, run `just check` for the fast loop (it leaves out the slowest crash tests, which `just test-all` includes) or `just verify` for the full verification suite.

### Versions and releases

`barehand --version` names the commit the binary was built from, and marks a build with uncommitted changes:

```text
barehand 0.1.0 (d68f734 2026-12-20)
barehand 0.1.0 (d68f734-dirty 2026-12-20)
```

A build from source without git metadata, such as a crates.io package, prints `barehand 0.1.0`. Its source is the tag `v0.1.0`, so tag every release. With the release commit checked out:

```sh
git tag -a v0.1.0 -m "barehand 0.1.0"
git push origin v0.1.0
```

## Documentation

These files are built into the binary: `barehand docs` lists them, and `barehand docs <name>` prints one (a prefix such as `design` is enough).

- [docs/design-spec.md](docs/design-spec.md): Architecture, wire contracts, caching invariants, and offline verification matrix.
- [docs/implementation-plan.md](docs/implementation-plan.md): Rust crate blueprint, core types, SSE state machines, phased milestones, and audit traceability checklist.
- [docs/verification-plan.md](docs/verification-plan.md): Formal verification plan covering TLA+ models (via `/statechart`), Kani bounded proofs, proptest suites, generated verify skills, and per-phase gates.
- [docs/benchmark-plan.md](docs/benchmark-plan.md): Three-tier empirical evaluation plan comparing `barehand` against FreeHand, Pi, and Claude Code on overhead, Harbor task suites, and interactive caching.
- [docs/cache-awareness.md](docs/cache-awareness.md): Design for prompt-cache timing: savepoints before expiry and fresh sessions when the cache is cold (partly built).
- [docs/rpc-and-frontends.md](docs/rpc-and-frontends.md): Why `--rpc` exists, and a design for frontends that manage many sessions (not built).

## License

Licensed under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party license notices.
