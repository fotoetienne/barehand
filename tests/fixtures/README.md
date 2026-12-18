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

## Other files

- `test_root.pem`: a throwaway root certificate for TLS client tests.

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
