# Test fixtures

## `responses_*.sse`

All of these are **synthetic**. They are written by hand from the documented
OpenAI Responses streaming event shapes, not recorded from the real API,
because recording needs an API key. Replace them with real recordings when one
is available (the replay tests in `tests/phase3_responses.rs` should keep
passing unchanged, apart from the exact ids, text, and token counts).

| File | Covers |
| --- | --- |
| `responses_text.sse` | Plain text deltas and `response.completed` |
| `responses_reasoning.sse` | A reasoning item with `encrypted_content` and a summary, then a message |
| `responses_function_calls.sse` | Two completed `function_call` items |
| `responses_incomplete.sse` | `response.incomplete`: one completed call, one call cut off before `output_item.done`, one done with `status: "incomplete"` |
| `responses_failed.sse` | `response.failed` with an `error` object |

## `anthropic_*.sse`

All of these are **synthetic**, written by hand from the documented Anthropic Messages
streaming event shapes (not recorded from the real API, which needs an API key). Replace them
with real recordings when one is available; the replay tests in `tests/phase5_providers.rs`
should keep passing unchanged, apart from ids, text, and token counts.

| File | Covers |
| --- | --- |
| `anthropic_text.sse` | A `ping`, text deltas, `end_turn` |
| `anthropic_thinking.sse` | A `thinking` block with `signature_delta`, then text; `usage.cache_creation` split by TTL |
| `anthropic_tool_use.sse` | Text and two `tool_use` blocks built from `input_json_delta` |
| `anthropic_max_tokens.sse` | `stop_reason: max_tokens`: one complete call, one with truncated JSON, one never stopped |
| `anthropic_refusal.sse` | `stop_reason: refusal` |
| `anthropic_error.sse` | An `error` event (`overloaded_error`) in mid-stream |

## `chat_*.sse`

All of these are **synthetic**, written by hand from the documented Chat Completions chunk
shapes of OpenAI, Gemini's compatible endpoint, and OpenRouter (not recorded from a live API,
which needs API keys). Replace them with real recordings when one is available; the replay
tests in `tests/phase5_providers.rs` should keep passing unchanged, apart from ids, text, and
token counts.

| File | Covers |
| --- | --- |
| `chat_text.sse` | Text deltas, `stop`, a trailing usage chunk with empty `choices`, `[DONE]` |
| `chat_tool_calls.sse` | Text and two interleaved `tool_calls`, one with Gemini `extra_content.google.thought_signature` |
| `chat_reasoning.sse` | OpenRouter: a comment keepalive, `reasoning` with indexed `reasoning_details` and a signature, a tool call, `usage.cost` |
| `chat_length.sse` | `finish_reason: length`: one complete call, one with truncated arguments |
| `chat_error.sse` | OpenRouter: an `error` object in mid-stream, after partial text |

## Other files

- `test_root.pem`: a throwaway root certificate for TLS client tests.

`throwaway_rsa_key.pem` is an RSA key that was made for the tests of Google service accounts. It
belongs to no account.

## `provider_errors.json`

Golden table for the recovery cascade (`tests/phase4_loop.rs`, `provider_error_table`).
Each entry has an error (`http` status and body, or a `stream` failure code and body), the
session `facts` around it (defaults in `facts_defaults`), and the `expected_step` (1 to 8,
`docs/design-spec.md` section 6) of the cascade that must handle it. Entries whose name
says "falls through" or "is not ..." pin a near miss.

The bodies are **reconstructed**: each follows the error shape in the provider documentation
named in `source` and the wording widely reported in public issues, but none was captured
from a live call (that needs API keys for four providers). Replace them with captures when
available; the table test should pass unchanged.
