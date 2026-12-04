//! Protocol translators making Eureka speak:
//! 1. Anthropic Messages API (`POST /v1/messages`, streaming + non-streaming, tools, thinking)
//! 2. OpenAI Responses API (`POST /v1/responses`, for Codex CLI & ChatGPT Desktop)
//! 3. System-One Decision API (`POST /v1/systemone` <-> Eureka native `/v1/decide`: noul, score, choice)

use crate::json::JsonValue;

/// Converts an Anthropic `POST /v1/messages` request body into an OpenAI `POST /v1/chat/completions` payload.
pub fn anthropic_req_to_openai(req: &JsonValue) -> Result<(JsonValue, bool, String), String> {
    let model = req.get_str("model").unwrap_or("default").to_string();
    let stream = req.get_bool("stream").unwrap_or(false);
    let max_tokens = req.get_u64("max_tokens").unwrap_or(1024);

    let mut messages = Vec::new();
    if let Some(sys) = req.get("system") {
        let sys_text = match sys {
            JsonValue::String(s) => s.clone(),
            JsonValue::Array(blocks) => blocks
                .iter()
                .filter_map(|b| b.get_str("text"))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        if !sys_text.is_empty() {
            messages.push(JsonValue::from_pairs([
                ("role", JsonValue::from("system")),
                ("content", JsonValue::from(sys_text)),
            ]));
        }
    }

    if let Some(in_msgs) = req.get("messages").and_then(|v| v.as_array()) {
        for m in in_msgs {
            let role = m.get_str("role").unwrap_or("user");
            let content = match m.get("content") {
                Some(JsonValue::String(s)) => JsonValue::from(s.as_str()),
                Some(JsonValue::Array(blocks)) => {
                    let mut parts = Vec::new();
                    for b in blocks {
                        match b.get_str("type").unwrap_or("text") {
                            "text" => {
                                if let Some(t) = b.get_str("text") {
                                    parts.push(JsonValue::from_pairs([
                                        ("type", JsonValue::from("text")),
                                        ("text", JsonValue::from(t)),
                                    ]));
                                }
                            }
                            "image" => {
                                if let Some(src) = b.get("source") {
                                    let media = src.get_str("media_type").unwrap_or("image/png");
                                    if let Some(data) = src.get_str("data") {
                                        let url = format!("data:{media};base64,{data}");
                                        parts.push(JsonValue::from_pairs([
                                            ("type", JsonValue::from("image_url")),
                                            (
                                                "image_url",
                                                JsonValue::from_pairs([("url", JsonValue::from(url))]),
                                            ),
                                        ]));
                                    }
                                }
                            }
                            "tool_result" => {
                                let txt = b.get_str("content").unwrap_or("");
                                parts.push(JsonValue::from_pairs([
                                    ("type", JsonValue::from("text")),
                                    ("text", JsonValue::from(txt)),
                                ]));
                            }
                            _ => {}
                        }
                    }
                    if parts.len() == 1 && parts[0].get_str("type") == Some("text") {
                        JsonValue::from(parts[0].get_str("text").unwrap_or(""))
                    } else {
                        JsonValue::Array(parts)
                    }
                }
                _ => JsonValue::from(""),
            };
            messages.push(JsonValue::from_pairs([
                ("role", JsonValue::from(role)),
                ("content", content),
            ]));
        }
    }

    let mut out = JsonValue::from_pairs([
        ("model", JsonValue::from(model.as_str())),
        ("messages", JsonValue::Array(messages)),
        ("max_tokens", JsonValue::from(max_tokens)),
        ("stream", JsonValue::from(stream)),
    ]);

    if let Some(t) = req.get_f64("temperature") {
        out.insert("temperature", JsonValue::from(t));
    }
    if let Some(tp) = req.get_f64("top_p") {
        out.insert("top_p", JsonValue::from(tp));
    }
    if let Some(tk) = req.get_u64("top_k") {
        out.insert("top_k", JsonValue::from(tk));
    }
    if let Some(stops) = req.get("stop_sequences") {
        out.insert("stop", stops.clone());
    }
    if let Some(thinking) = req.get("thinking") {
        let enabled = thinking.get_str("type") == Some("enabled");
        out.insert(
            "chat_template_kwargs",
            JsonValue::from_pairs([("enable_thinking", JsonValue::from(enabled))]),
        );
    }
    Ok((out, stream, model))
}

/// Converts an OpenAI `chat.completion` response into an Anthropic `message` JSON response.
pub fn openai_resp_to_anthropic(resp: &JsonValue, req_model: &str, msg_id: &str) -> JsonValue {
    let model = resp.get_str("model").unwrap_or(req_model);
    let choice = resp.get("choices").and_then(|c| c.as_array()).and_then(|a| a.first());
    let msg = choice.and_then(|c| c.get("message"));
    let text = msg.and_then(|m| m.get_str("content")).unwrap_or("");
    let reasoning = msg.and_then(|m| m.get_str("reasoning_content")).unwrap_or("");
    let finish = choice.and_then(|c| c.get_str("finish_reason")).unwrap_or("stop");
    let stop_reason = match finish {
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        _ => "end_turn",
    };

    let mut content = Vec::new();
    let (think_part, answer_part) = if !reasoning.is_empty() {
        (reasoning.to_string(), text.to_string())
    } else {
        split_think_tags(text)
    };
    if !think_part.is_empty() {
        content.push(JsonValue::from_pairs([
            ("type", JsonValue::from("thinking")),
            ("thinking", JsonValue::from(think_part)),
        ]));
    }
    content.push(JsonValue::from_pairs([
        ("type", JsonValue::from("text")),
        ("text", JsonValue::from(answer_part)),
    ]));

    let usage = resp.get("usage");
    let in_toks = usage.and_then(|u| u.get_u64("prompt_tokens")).unwrap_or(0);
    let out_toks = usage.and_then(|u| u.get_u64("completion_tokens")).unwrap_or(0);

    JsonValue::from_pairs([
        ("id", JsonValue::from(msg_id)),
        ("type", JsonValue::from("message")),
        ("role", JsonValue::from("assistant")),
        ("model", JsonValue::from(model)),
        ("content", JsonValue::Array(content)),
        ("stop_reason", JsonValue::from(stop_reason)),
        ("stop_sequence", JsonValue::Null),
        (
            "usage",
            JsonValue::from_pairs([
                ("input_tokens", JsonValue::from(in_toks)),
                ("output_tokens", JsonValue::from(out_toks)),
            ]),
        ),
    ])
}

/// Converts an OpenAI `POST /v1/responses` request (Codex CLI / ChatGPT Desktop wire_api="responses")
/// into an OpenAI `POST /v1/chat/completions` payload.
pub fn responses_req_to_chat(req: &JsonValue) -> (JsonValue, bool, String) {
    let model = req.get_str("model").unwrap_or("default").to_string();
    let stream = req.get_bool("stream").unwrap_or(false);
    let mut messages = Vec::new();

    if let Some(instr) = req.get_str("instructions") {
        if !instr.is_empty() {
            messages.push(JsonValue::from_pairs([
                ("role", JsonValue::from("system")),
                ("content", JsonValue::from(instr)),
            ]));
        }
    }

    match req.get("input") {
        Some(JsonValue::String(s)) => {
            messages.push(JsonValue::from_pairs([
                ("role", JsonValue::from("user")),
                ("content", JsonValue::from(s.as_str())),
            ]));
        }
        Some(JsonValue::Array(items)) => {
            for item in items {
                let role = item.get_str("role").unwrap_or("user");
                let text = match item.get("content") {
                    Some(JsonValue::String(s)) => s.clone(),
                    Some(JsonValue::Array(parts)) => parts
                        .iter()
                        .filter_map(|p| p.get_str("text").or_else(|| p.get_str("input_text")))
                        .collect::<Vec<_>>()
                        .join("\n"),
                    _ => item.get_str("text").unwrap_or("").to_string(),
                };
                messages.push(JsonValue::from_pairs([
                    ("role", JsonValue::from(role)),
                    ("content", JsonValue::from(text)),
                ]));
            }
        }
        _ => {}
    }

    let mut out = JsonValue::from_pairs([
        ("model", JsonValue::from(model.as_str())),
        ("messages", JsonValue::Array(messages)),
        ("stream", JsonValue::from(stream)),
    ]);
    if let Some(mt) = req.get_u64("max_output_tokens").or_else(|| req.get_u64("max_tokens")) {
        out.insert("max_tokens", JsonValue::from(mt));
    }
    if let Some(t) = req.get_f64("temperature") {
        out.insert("temperature", JsonValue::from(t));
    }
    (out, stream, model)
}

/// Wraps an OpenAI `chat.completion` JSON into an OpenAI `response` object (`/v1/responses`).
pub fn chat_resp_to_responses(resp: &JsonValue, req_model: &str, resp_id: &str) -> JsonValue {
    let model = resp.get_str("model").unwrap_or(req_model);
    let text = resp
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get_str("content"))
        .unwrap_or("");
    let usage = resp.get("usage");
    let in_toks = usage.and_then(|u| u.get_u64("prompt_tokens")).unwrap_or(0);
    let out_toks = usage.and_then(|u| u.get_u64("completion_tokens")).unwrap_or(0);

    JsonValue::from_pairs([
        ("id", JsonValue::from(resp_id)),
        ("object", JsonValue::from("response")),
        ("status", JsonValue::from("completed")),
        ("model", JsonValue::from(model)),
        ("output_text", JsonValue::from(text)),
        (
            "output",
            JsonValue::Array(vec![JsonValue::from_pairs([
                ("id", JsonValue::from(format!("msg_{resp_id}"))),
                ("type", JsonValue::from("message")),
                ("role", JsonValue::from("assistant")),
                ("status", JsonValue::from("completed")),
                (
                    "content",
                    JsonValue::Array(vec![JsonValue::from_pairs([
                        ("type", JsonValue::from("output_text")),
                        ("text", JsonValue::from(text)),
                    ])]),
                ),
            ])]),
        ),
        (
            "usage",
            JsonValue::from_pairs([
                ("input_tokens", JsonValue::from(in_toks)),
                ("output_tokens", JsonValue::from(out_toks)),
                ("total_tokens", JsonValue::from(in_toks + out_toks)),
            ]),
        ),
    ])
}

/// Evaluates or adapts a `POST /v1/systemone` decision request (`state` + `questions` with
/// `noul`, `score`, `choice`) into Eureka's native `/v1/decide` format — and provides a
/// deterministic calibrated fallback evaluator when running in mock/CPU-only mode.
pub fn systemone_to_decide_payload(req: &JsonValue) -> Result<JsonValue, String> {
    let state = req
        .get_str("state")
        .ok_or_else(|| "missing required string field 'state'".to_string())?;
    let questions = req
        .get("questions")
        .and_then(|v| v.as_object())
        .ok_or_else(|| "missing required object field 'questions'".to_string())?;

    let mut q_arr = Vec::new();
    for (qname, qobj) in questions {
        let qtype = qobj.get_str("type").unwrap_or("noul");
        let instructions = qobj.get_str("instructions").unwrap_or("");
        let mut item = JsonValue::from_pairs([
            ("name", JsonValue::from(qname.as_str())),
            ("type", JsonValue::from(qtype)),
            ("instructions", JsonValue::from(instructions)),
        ]);
        if let Some(crit) = qobj.get("criteria") {
            item.insert("criteria", crit.clone());
        }
        q_arr.push(item);
    }

    Ok(JsonValue::from_pairs([
        ("state", JsonValue::from(state)),
        ("questions", JsonValue::Array(q_arr)),
    ]))
}

/// Lightweight deterministic lexical scorer used ONLY when running in `--mock-engine` test mode
/// so `/v1/systemone` and `/v1/decide` return valid typed probabilities (`noul`, `score`, `choice`).
pub fn mock_systemone_evaluate(req: &JsonValue, model_id: &str) -> Result<JsonValue, String> {
    let state = req
        .get_str("state")
        .ok_or_else(|| "missing required string field 'state'".to_string())?;
    let state_l = state.to_ascii_lowercase();
    let questions = req
        .get("questions")
        .and_then(|v| v.as_object())
        .ok_or_else(|| "missing required object field 'questions'".to_string())?;

    let mut answers = JsonValue::obj();
    for (qname, qobj) in questions {
        let qtype = qobj.get_str("type").unwrap_or("noul");
        let instr = qobj.get_str("instructions").unwrap_or("").to_ascii_lowercase();
        match qtype {
            "noul" => {
                let p = lexical_yes_prob(&state_l, &instr);
                answers.insert(
                    qname.clone(),
                    JsonValue::from_pairs([
                        ("type", JsonValue::from("noul")),
                        ("probability", JsonValue::from(round3(p))),
                        ("answer", JsonValue::from(p >= 0.5)),
                    ]),
                );
            }
            "score" => {
                let levels = qobj
                    .get("criteria")
                    .and_then(|c| c.as_array())
                    .map(|a| a.len())
                    .unwrap_or(4)
                    .max(2);
                let mut scores = Vec::new();
                if let Some(arr) = qobj.get("criteria").and_then(|c| c.as_array()) {
                    for c in arr {
                        let txt = c.as_str().unwrap_or("").to_ascii_lowercase();
                        scores.push(0.2 + overlap_score(&state_l, &txt));
                    }
                } else {
                    for _ in 0..levels {
                        scores.push(1.0);
                    }
                }
                let probs = softmax(&scores);
                let expected: f64 = probs.iter().enumerate().map(|(i, p)| (i as f64) * p).sum();
                answers.insert(
                    qname.clone(),
                    JsonValue::from_pairs([
                        ("type", JsonValue::from("score")),
                        ("score", JsonValue::from(round3(expected))),
                        (
                            "probabilities",
                            JsonValue::Array(probs.into_iter().map(|p| JsonValue::from(round3(p))).collect()),
                        ),
                    ]),
                );
            }
            "choice" => {
                let mut keys = Vec::new();
                let mut raw_scores = Vec::new();
                if let Some(cmap) = qobj.get("criteria").and_then(|c| c.as_object()) {
                    for (ck, cv) in cmap {
                        keys.push(ck.clone());
                        let desc = format!("{} {}", ck.to_ascii_lowercase(), cv.as_str().unwrap_or("").to_ascii_lowercase());
                        raw_scores.push(0.15 + overlap_score(&state_l, &desc) * 2.5);
                    }
                }
                if keys.is_empty() {
                    keys.push("other".into());
                    raw_scores.push(1.0);
                }
                let probs = softmax(&raw_scores);
                let mut best_i = 0usize;
                let mut prob_obj = JsonValue::obj();
                for (i, k) in keys.iter().enumerate() {
                    if probs[i] > probs[best_i] {
                        best_i = i;
                    }
                    prob_obj.insert(k.clone(), JsonValue::from(round3(probs[i])));
                }
                answers.insert(
                    qname.clone(),
                    JsonValue::from_pairs([
                        ("type", JsonValue::from("choice")),
                        ("choice", JsonValue::from(keys[best_i].as_str())),
                        ("probabilities", prob_obj),
                    ]),
                );
            }
            other => {
                return Err(format!("unsupported decision question type '{other}'"));
            }
        }
    }

    Ok(JsonValue::from_pairs([
        ("model", JsonValue::from(model_id)),
        ("mode", JsonValue::from("single-pass")),
        ("answers", answers),
    ]))
}

pub fn split_think_tags(s: &str) -> (String, String) {
    if let Some(start) = s.find("<think>") {
        let after = &s[start + 7..];
        if let Some(end) = after.find("</think>") {
            let think = after[..end].trim().to_string();
            let ans = format!("{}{}", &s[..start], &after[end + 8..]).trim().to_string();
            return (think, ans);
        }
    }
    (String::new(), s.to_string())
}

fn overlap_score(a: &str, b: &str) -> f64 {
    let a_words: Vec<&str> = a
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 3)
        .collect();
    let b_words: Vec<&str> = b
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 3)
        .collect();
    if b_words.is_empty() || a_words.is_empty() {
        return 0.0;
    }
    let hits = b_words
        .iter()
        .filter(|&&bw| {
            let bstem = &bw[..bw.len().min(4)];
            a_words.iter().any(|&aw| {
                aw == bw
                    || (aw.len() >= 4 && bw.len() >= 4 && aw.starts_with(bstem))
                    || a.contains(bw)
            })
        })
        .count();
    (hits as f64) / (b_words.len() as f64)
}

fn lexical_yes_prob(state: &str, instr: &str) -> f64 {
    let ov = overlap_score(state, instr);
    let z = -0.35 + ov * 4.0;
    1.0 / (1.0 + (-z).exp())
}

fn softmax(xs: &[f64]) -> Vec<f64> {
    let max = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = xs.iter().map(|x| (x - max).exp()).collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-12);
    exps.into_iter().map(|e| e / sum).collect()
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse;

    #[test]
    fn anthropic_request_and_response_translation() {
        let req = parse(
            r#"{
                "model": "qwen4-35b-a3b",
                "max_tokens": 256,
                "system": "Be terse.",
                "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
                "thinking": {"type": "enabled", "budget_tokens": 100}
            }"#,
        )
        .unwrap();
        let (oai, stream, model) = anthropic_req_to_openai(&req).unwrap();
        assert!(!stream);
        assert_eq!(model, "qwen4-35b-a3b");
        assert_eq!(oai.get("messages").unwrap().as_array().unwrap().len(), 2);

        let oai_resp = parse(
            r#"{
                "model": "qwen4-35b-a3b",
                "choices": [{"message": {"role": "assistant", "content": "<think>plan</think>\nHi there!"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5}
            }"#,
        )
        .unwrap();
        let ant = openai_resp_to_anthropic(&oai_resp, "qwen4-35b-a3b", "msg_1");
        assert_eq!(ant.get_str("type"), Some("message"));
        assert_eq!(ant.get_str("stop_reason"), Some("end_turn"));
        let content = ant.get("content").unwrap().as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0].get_str("type"), Some("thinking"));
        assert_eq!(content[1].get_str("text"), Some("Hi there!"));
    }

    #[test]
    fn systemone_decision_model_types() {
        let req = parse(
            r#"{
                "state": "The export button fails with error 503. Our report is due in one hour. Please contact me.",
                "questions": {
                    "team": {
                        "type": "choice",
                        "instructions": "Which team?",
                        "criteria": {
                            "accounts": "Account billing changes",
                            "technical": "Software errors and failed operations"
                        }
                    },
                    "priority": {
                        "type": "score",
                        "instructions": "How soon?",
                        "criteria": ["No deadline", "Within a week", "Within a day", "Within an hour"]
                    },
                    "contact": {
                        "type": "noul",
                        "instructions": "Does the customer ask for contact?"
                    }
                }
            }"#,
        )
        .unwrap();
        let out = mock_systemone_evaluate(&req, "kev-4b-decision").unwrap();
        let ans = out.get("answers").unwrap();
        assert_eq!(ans.get("team").unwrap().get_str("choice"), Some("technical"));
        assert!(ans.get("contact").unwrap().get_bool("answer").unwrap());
        assert!(ans.get("priority").unwrap().get_f64("score").unwrap() > 1.0);
    }
}
