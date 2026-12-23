---
name: barehand
description: "Delegate a task to the barehand coding agent from the command line, answer questions about barehand from the docs and source of the installed version, or file a barehand bug report or feature request on GitHub. Use when the user mentions barehand, asks to run a subtask with another agent or a cheaper model, asks how barehand works, or wants to report a barehand problem."
---

# barehand

`barehand` is a coding agent with one `bash` tool. Its flags and contracts change, so check `barehand --help` and `barehand docs design-spec` rather than relying on this page or on memory. The design spec is large; print only the section you need, for example:

```sh
barehand docs design-spec | awk '/^#### Headless delegation/{f=1} /^### Cold/{f=0} f'
barehand docs design-spec | awk '/^#### Headless JSONL/{f=1} /^#### RPC/{f=0} f'
```

## 1. Delegate a task

Delegate a subtask that stands on its own: a search, a refactor in a separate worktree, a review, or a summary. It keeps the details out of your context and can run on a cheaper model. Don't delegate work that needs your conversation's context, or that you could do in a few commands.

If you run in barehand yourself (`$BAREHAND_SESSION` is set), delegate to it only when the user asks you to.

```sh
out=$(mktemp -d)
printf '%s' "$task" | barehand -p - --max-cost 1 --max-turns 50 \
  --provider anthropic --model claude-sonnet-5-5 --effort low >"$out/reply.txt" 2>"$out/status.txt"
echo "exit $?"
```

- **barehand runs the model's shell commands without a sandbox and without asking**, in any folder. Delegate only what you are allowed to do yourself, say in the task what it must not touch, and use a container or VM for untrusted code.

- **Always set `--max-cost`** (USD; a headless run has no cost limit by default) and usually `--max-turns` (default 1000). Choose `--model` and `--effort` for the subtask.
- **There is no time limit.** While the network is down a run retries forever; a warning on stderr (with `--json`, `retry` events) says when that starts. Set your own deadline and end the run with `SIGTERM` (for example `timeout -s TERM 30m barehand ...` where `timeout` exists), or set `retry_budget_s` in `$BAREHAND_HOME/config.json` before the session is created.
- Use `-p -` with a pipe for generated tasks. `-p "<text>"` rejects text that starts with `-`.
- `--no-tools` offers the model no tools, for review and summarization. Put everything it needs in the prompt, because it cannot read files.
- `--json` streams events as JSON lines on stdout instead of the final reply. The schema is in `barehand docs design-spec` under "Headless JSONL events" (extract it as above); don't guess it. A stream without a final `session_end` is incomplete.
- Plain `-p` runs in parallel each get their own session, but nothing coordinates their file changes: give runs that write separate worktrees. `--session <dir>` (container mode) reads `task.md`, `config.json`, and `prompt.md` from `<dir>`, for batch runs; pass the limits on every run or put them in its `config.json`.
- A headless run never asks for folder trust. In a folder without a trust decision, or a declined one, it leaves out `AGENTS.md`, `CLAUDE.md`, and project skills. Only for a new session in an undecided folder does a warning on stderr name what was left out. A `--session` run that takes its task from `task.md`, and a resumed session that started without them, leave them out silently. Put the instructions it needs in the task. `barehand trust [<dir>]` trusts a folder and every folder below it, except those with their own decision; run it only if the user asks you to.
- Follow up with `barehand --resume <id> -p "..."`, or add `--fork` to try another way and keep the original. The id is the last part of the `barehand: session <dir>` line on stderr, or `session_id` in the `--json` events. A `--session <dir>` run cannot be resumed by id: continue it with `--session <dir> -p "..."`.

**Write the task** as if for a colleague who has seen nothing: the goal, the relevant paths and facts, the constraints, what counts as done, and the format of the answer, for example "end with a list of changed files". Then **verify the result**: read the diff, run the tests. Exit `0` only means that the model stopped calling tools.

**Exit codes.** Check the exit code before you use stdout. The full table is under "Headless delegation" in `barehand docs design-spec`.

| Exit | Meaning | What to do |
|---|---|---|
| `0` | `done`: the final reply is on stdout | Verify it |
| `2` | Stopped cleanly: `--max-turns`, `--max-cost`, a full context, a refusal, or a reply cut off repeatedly | Read stderr. After a turn or cost limit, resume with a higher limit (`--max-cost` counts the whole session); otherwise change the task |
| `1` | Provider error, quota exhausted, bad arguments, missing key, or session locked | Read stderr and fix the cause. If stderr has a `barehand: session <dir>` line, the run may have done work: `--resume` it rather than starting over. If the session's cost became unknown, start a new session |
| `129`, `130`, `143`, or killed | Signal | The work may have finished: read `status` in `<session dir>/.state/meta.json` before you retry, because a retry may repeat finished work (`log/result.md` may be left from an earlier run). `done` finished, `interrupted` was cut short, and `running` means the process died partway or is still going |

## 2. Answer questions about barehand

Answer from the docs and source of the version the user runs, and link them. Don't answer from memory.

1. Run `barehand --version`, such as `barehand 0.1.0 (42eb5b8 2026-12-21)`. The hash in parentheses is the commit.
2. Read the docs with `barehand docs` (list) and `barehand docs <name>`. They are built into the binary, so they match it. Older builds lack the command.
3. For source, or docs that a build lacks, fetch files at that commit. The short hash works in both URLs below; with `gh` you can resolve the full SHA for a durable link: `gh api repos/fotoetienne/barehand/commits/<hash> --jq .sha`. Fetch `https://raw.githubusercontent.com/fotoetienne/barehand/<sha>/<path>`, and link `https://github.com/fotoetienne/barehand/blob/<sha>/<path>#L<n>`.
4. If the hash ends in `-dirty`, use that commit and say the build has local changes. If there is no hash, or the commit is not on GitHub, use the tag `v<version>`, or else `main`, and say that the answer may not match the build.

Where to look:

- `src/main.rs`: flags, modes, and startup. `src/cli.rs`: interactive mode, slash commands, folder trust prompt.
- `src/config.rs`: the configuration schema and the mapping from session status to exit code.
- `src/agent.rs`: the turn loop, `bash` calls, recovery.
- `src/transcript.rs`: the editable `transcript.json` and rollback.
- `src/session.rs`: session directories, the context block, skills, folder trust.
- `src/providers/`: Anthropic, OpenAI Responses, and Chat Completions clients, retries.
- `crates/barehand-core/`: pure types, cost accounting, cache breakpoints.

## 3. File an issue

**Never file without explicit confirmation.** Show the user the full title, body, and label, and wait for a yes.

1. **Security problems** go through the private report form (https://github.com/fotoetienne/barehand/security/advisories/new) described in the repo's `SECURITY.md`, never a public issue.
2. **Search for duplicates**: `gh issue list -R fotoetienne/barehand --search "<keywords>" --state all`. If one matches, offer to comment on it instead.
3. **Gather the environment** yourself: `barehand --version`, `uname -srm`, the provider and model, the mode (interactive, `-p`, `--session`, `--json`, `--rpc`), the exact command, the exit code, and for `--json` runs the final `session_end` event.
4. **Follow the template**: `bug_report.yml` or `feature_request.yml` in `.github/ISSUE_TEMPLATE/`. Fetch them from `main` (`https://raw.githubusercontent.com/fotoetienne/barehand/main/.github/ISSUE_TEMPLATE/bug_report.yml`), since older commits lack them. Use its field labels as `###` headings in the body. Link pinned source lines (section 2) for a suspected cause, and label it as a guess.
5. **Redact.** The issue is public, and the bug form's redaction checkbox is skipped by `gh`, so check it yourself. Session files (`transcript.json`, `.state/meta.json`, `log/`) hold prompts, private code, and command output. Quote only the few lines that show the problem, with secrets, keys, header values, and private code removed. Never attach `auth.json`, whole session files, or environment dumps.
6. **Label** with one of `bug`, `enhancement`, `documentation`, or `question`. **Never apply a `gru:*` label**: they start autonomous agents.

```sh
gh issue create -R fotoetienne/barehand --title "<title>" --label bug --body-file body.md
```

Without `gh`, give the user a link to open themselves, with every value URL-encoded and kept short. The query keys are the template's field ids: `version`, `platform`, `model`, `command`, `expected`, `actual`, and `reproduction` for `bug_report.yml`; `problem`, `proposal`, and `alternatives` for `feature_request.yml`:

```text
https://github.com/fotoetienne/barehand/issues/new?template=bug_report.yml&title=<title>&version=<version>&actual=<text>
```

Tell the user to choose the required `Provider` and `Mode` dropdowns, and tick the redaction box, before submitting.
