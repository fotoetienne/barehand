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
