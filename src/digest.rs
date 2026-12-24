//! A short view of a transcript for whoever picks up the work, printed by
//! `barehand transcript digest`. It is made when it is read and never stored.

use barehand_core::truncate::middle_truncate_utf8;
use serde_json::Value;

use crate::agent::calls_of;
use crate::extensions::compaction::SUMMARY_MARKER;
use crate::extensions::snapshots::UNDO_MARKER;

/// Characters kept of an assistant message, and of a tool error.
const MAX_CHARS: usize = 2_000;

/// The user prompts, assistant messages, commands, and tool errors in `items`, each after the
/// index of its item. Starts at item `from`.
///
/// Leaves out what the harness wrote (the `<context>` block, status lines, and notes, but not the
/// summary that compaction puts in place of older items, or the files that `/undo` restored), the
/// output of commands that succeeded, reasoning, and images.
pub fn digest(items: &[Value], from: usize) -> String {
    let mut out = String::new();
    for (index, item) in items.iter().enumerate().skip(from) {
        let mut add = |label: &str, text: &str| {
            out.push_str(&format!("[{index}] {label}{}\n", text.trim_end()));
        };
        let role = item["role"].as_str().unwrap_or_default();
        let texts = texts(item);
        for text in &texts {
            match role {
                "assistant" => add("assistant: ", &shorten(text)),
                "user" if index == 0 => {
                    if let Some(text) = without_context(text, texts.len() == 1)
                        && !text.starts_with("[harness] ")
                    {
                        add("user: ", text);
                    }
                }
                "user" if text.starts_with(SUMMARY_MARKER) => add("summary: ", text),
                "user" if text.starts_with(UNDO_MARKER) => add("undo: ", text),
                "user" if !text.starts_with("[harness] ") => add("user: ", text),
                _ => {}
            }
        }
        for (_, call) in calls_of(item) {
            match call.strip_prefix("bash: ") {
                Some(command) => add("$ ", command),
                None => add("tool call: ", &call),
            }
        }
        for output in tool_outputs(item) {
            if !succeeded(&output) {
                add("tool error: ", &shorten(&output));
            }
        }
    }
    out
}

/// The first prompt of the user among `items`, without what the harness wrote.
#[cfg(feature = "cli")]
pub(crate) fn first_prompt(items: &[Value]) -> Option<&str> {
    let mut items = items.iter().enumerate();
    items.find_map(|(index, item)| prompt_in(index, item))
}

/// The prompt in `item`, the one with this index, if it is a message of the user.
#[cfg(feature = "cli")]
fn prompt_in(index: usize, item: &Value) -> Option<&str> {
    if item["role"] != "user" {
        return None;
    }
    let texts = texts(item);
    let only = texts.len() == 1;
    texts
        .into_iter()
        .filter_map(|text| match index {
            0 => without_context(text, only),
            _ => Some(text),
        })
        .find(|text| !text.starts_with("[harness] "))
}

/// [`first_prompt`] of a `transcript.json`, which can be large: reads only as far as needed. What
/// comes after the prompt is not checked.
#[cfg(feature = "cli")]
pub(crate) fn read_first_prompt(transcript: impl std::io::Read) -> Option<String> {
    use serde::de::{DeserializeSeed, Deserializer, Error, IgnoredAny, MapAccess, SeqAccess};
    use std::fmt::{Formatter, Result as Written};

    /// Fails when it has found the prompt, which ends the reading.
    struct Search<'a> {
        found: &'a mut Option<String>,
        /// This is the list of items, and not the object around it.
        items: bool,
    }
    impl<'de> DeserializeSeed<'de> for Search<'_> {
        type Value = ();
        fn deserialize<D: Deserializer<'de>>(self, input: D) -> Result<(), D::Error> {
            input.deserialize_any(self)
        }
    }
    impl<'de> serde::de::Visitor<'de> for Search<'_> {
        type Value = ();
        fn expecting(&self, f: &mut Formatter<'_>) -> Written {
            f.write_str("a transcript")
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
            let mut index = 0;
            while let Some(item) = seq.next_element::<Value>()? {
                if let Some(prompt) = prompt_in(index, &item) {
                    *self.found = Some(prompt.to_string());
                    return Err(A::Error::custom("found"));
                }
                index += 1;
            }
            Ok(())
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
            if self.items {
                return Err(A::Error::custom("the items are not a list"));
            }
            while let Some(key) = map.next_key::<String>()? {
                if key == "items" {
                    map.next_value_seed(Search {
                        found: &mut *self.found,
                        items: true,
                    })?;
                } else {
                    map.next_value::<IgnoredAny>()?;
                }
            }
            Ok(())
        }
    }

    let mut found = None;
    let search = Search {
        found: &mut found,
        items: false,
    };
    let reader = std::io::BufReader::new(transcript);
    let _ = search.deserialize(&mut serde_json::Deserializer::from_reader(reader));
    found
}

fn shorten(text: &str) -> String {
    middle_truncate_utf8(text, MAX_CHARS, "\n…[truncated]…\n")
}

/// The text parts of a user or assistant message.
pub(crate) fn texts(item: &Value) -> Vec<&str> {
    parts(&item["content"])
        .into_iter()
        .filter(|text| !text.trim().is_empty())
        .collect()
}

/// `content` as text: a string, or the text parts of an array.
fn parts(content: &Value) -> Vec<&str> {
    match content {
        Value::String(text) => vec![text],
        Value::Array(parts) => parts
            .iter()
            .filter(|p| {
                matches!(
                    p["type"].as_str(),
                    Some("text" | "input_text" | "output_text")
                )
            })
            .filter_map(|p| p["text"].as_str())
            .collect(),
        _ => Vec::new(),
    }
}

/// A text part of the first message without the block the harness puts in front of the prompt.
/// `None` if nothing is left. The block is a part of its own, but converting a session to Chat
/// makes one text of both, which is then the `only` part.
pub(crate) fn without_context(text: &str, only: bool) -> Option<&str> {
    for (start, end) in [
        ("<context>\n", "\n</context>\n"),
        ("<environment>\n", "\n</environment>\n"),
    ] {
        if text.starts_with(start) {
            // A file quoted in the block could hold the end tag too. Then too much is shown
            // rather than too little.
            let (_, prompt) = text.split_once(end).filter(|_| only)?;
            return (!prompt.trim().is_empty()).then_some(prompt);
        }
    }
    Some(text)
}

/// The tool results an item holds: a Responses `function_call_output`, a Chat `tool` message, or
/// Anthropic `tool_result` blocks.
pub(crate) fn tool_outputs(item: &Value) -> Vec<String> {
    let text = |content: &Value| parts(content).join("\n");
    if item["type"] == "function_call_output" {
        return vec![text(&item["output"])];
    }
    if item["role"] == "tool" {
        return vec![text(&item["content"])];
    }
    item["content"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|block| block["type"] == "tool_result")
        .map(|block| text(&block["content"]))
        .collect()
}

/// Whether `output` ends with the line `bash` adds after a command that returned 0. Everything
/// else is a failed command, or says why none ran.
fn succeeded(output: &str) -> bool {
    output
        .trim_end()
        .lines()
        .last()
        .is_some_and(|line| line.starts_with("[exit 0, "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn every_format_gives_the_same_digest() {
        let expected = "[0] user: fix it\n[1] assistant: looking\n";
        let status = "[harness] turn 1 | context 5 tokens";
        let context = "<context>\n<environment>\n</environment>\n</context>";
        let (ok, bad) = ("fine\n[exit 0, 0.1s]", "no such file\n[exit 1, 0.1s]");
        let responses = json!([
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": context}, {"type": "input_text", "text": "fix it"}]},
            {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "looking"}]},
            {"type": "function_call", "call_id": "a", "name": "bash",
             "arguments": "{\"command\": \"ls\"}"},
            {"type": "function_call_output", "call_id": "a", "output": ok},
            {"type": "function_call", "call_id": "b", "name": "bash",
             "arguments": "{\"command\": \"cat x\"}"},
            {"type": "function_call_output", "call_id": "b", "output": bad},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": status}]},
        ]);
        assert_eq!(
            digest(responses.as_array().unwrap(), 0),
            format!(
                "{expected}[2] $ ls\n[4] $ cat x\n[5] tool error: no such file\n[exit 1, 0.1s]\n"
            )
        );
        let anthropic = json!([
            {"role": "user", "content": [
                {"type": "text", "text": context}, {"type": "text", "text": "fix it"}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hm", "signature": "s"},
                {"type": "text", "text": "looking"},
                {"type": "tool_use", "id": "a", "name": "bash", "input": {"command": "ls"}},
                {"type": "tool_use", "id": "b", "name": "bash", "input": {"command": "cat x"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": ok},
                {"type": "tool_result", "tool_use_id": "b",
                 "content": [{"type": "text", "text": bad}]}]},
            {"role": "user", "content": status},
        ]);
        let calls_in_message =
            "[1] $ ls\n[1] $ cat x\n[2] tool error: no such file\n[exit 1, 0.1s]\n";
        assert_eq!(
            digest(anthropic.as_array().unwrap(), 0),
            format!("{expected}{calls_in_message}")
        );
        let call = |id: &str, command: &str| {
            let arguments = json!({"command": command}).to_string();
            json!({"id": id, "type": "function", "function": {"name": "bash", "arguments": arguments}})
        };
        let chat = json!([
            {"role": "user", "content": "fix it"},
            {"role": "assistant", "content": "looking",
             "tool_calls": [call("a", "ls"), call("b", "cat x")]},
            {"role": "tool", "tool_call_id": "b", "content": bad},
            {"role": "tool", "tool_call_id": "a", "content": ok},
        ]);
        assert_eq!(
            digest(chat.as_array().unwrap(), 0),
            format!("{expected}{calls_in_message}")
        );
        assert_eq!(digest(chat.as_array().unwrap(), 2).lines().count(), 2);
        assert_eq!(digest(chat.as_array().unwrap(), 9), "");
    }

    /// Chat has the context block and the prompt in one text.
    #[test]
    fn a_session_converted_to_chat_keeps_its_first_prompt() {
        use crate::config::ProviderKind::{OpenaiChat, OpenaiResponses};
        use crate::providers::convert::convert;
        let context = "<context>\n<environment>\n</environment>\n</context>";
        let environment = "<environment>\ncwd: /\n</environment>";
        for block in [context, environment] {
            let items = [json!({"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": block},
                {"type": "input_text", "text": "fix it\nnow"}]})];
            let chat = convert(&items, OpenaiResponses, OpenaiChat);
            assert!(chat[0]["content"].is_string(), "{chat:?}");
            assert_eq!(digest(&chat, 0), "[0] user: fix it\nnow\n");
            assert_eq!(digest(&chat, 0), digest(&items, 0));
        }
        assert_eq!(
            digest(&[json!({"role": "user", "content": context})], 0),
            ""
        );
    }

    #[test]
    fn long_replies_are_cut_and_prompts_are_not() {
        let long = "ä".repeat(5_000);
        let items = [
            json!({"role": "user", "content": long}),
            json!({"role": "assistant", "content": long}),
        ];
        let text = digest(&items, 0);
        let count = |line: &str| line.matches('ä').count();
        let (user, assistant) = text.split_once("[1]").unwrap();
        assert_eq!(count(user), 5_000);
        assert!((1_900..=2_000).contains(&count(assistant)), "{assistant}");
    }
}
