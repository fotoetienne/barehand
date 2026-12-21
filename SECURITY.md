# Security policy

## Report a vulnerability

Report vulnerabilities privately through GitHub: [open a draft security advisory](https://github.com/fotoetienne/barehand/security/advisories/new), or choose **Report a vulnerability** on the repository's **Security** tab. Do not put the details in a public issue, pull request, or discussion.

If GitHub does not offer you that form, open a bug report that says only that you have a security report and need a private channel. Choose "Not applicable" for the provider and "Other" for the mode, and enter "n/a" in the other required text fields.

In the private report, include:

- the output of `barehand --version`, and the commit SHA if you built from source
- your OS and architecture
- the provider, model, and mode (interactive, `-p`, `--session`, `--json`, or `--rpc`)
- steps to reproduce the problem
- what an attacker gains, and what they need to control first

Remove API keys and private code from logs and session files, even in a private report. Never attach `auth.json`. If a key has been exposed, revoke it with the provider first.

## Supported versions

Fixes go to the `main` branch. Check that the problem still occurs there before you report it.

## Scope

`barehand` runs the model's shell commands without a sandbox and without asking first. This is by design, so run it in a container or VM when you work with untrusted code. A model running a harmful command, including after a prompt injection, is not a vulnerability in `barehand` by itself.

Examples of problems to report privately:

- API keys from `auth.json` or the environment, or configured header values, written where `barehand` should not put them, such as terminal output or RPC state
- `AGENTS.md`, `CLAUDE.md`, or project skills loaded from a folder that you have not trusted
- opening an untrusted folder runs code from it before the model runs any command
- files that hold keys or prompts created with permissions that let other users read them
