//! Chat templates: each model family's prompt format, detected from the file, applied to messages, with the markers
//! that end an answer.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Template {
    Chatml,
    Llama2,
    Llama2Sys,
    Llama2SysBos,
    Llama2SysStrip,
    MistralV1,
    MistralV3,
    MistralV3Tekken,
    MistralV7,
    MistralV7Tekken,
    Phi3,
    Phi4,
    Falcon3,
    Zephyr,
    Monarch,
    Gemma,
    Orion,
    Openchat,
    Vicuna,
    VicunaOrca,
    Deepseek,
    Deepseek2,
    Deepseek3,
    DeepseekOcr,
    CommandR,
    Llama3,
    Chatglm3,
    Chatglm4,
    Glmedge,
    Minicpm,
    Exaone3,
    Exaone4,
    ExaoneMoe,
    RwkvWorld,
    Granite3,
    Granite40,
    Granite41,
    Gigachat,
    Megrez,
    Yandex,
    Bailing,
    BailingThink,
    Bailing2,
    Llama4,
    Smolvlm,
    Dots1,
    HunyuanMoe,
    OpenaiMoe,
    HunyuanDense,
    HunyuanVl,
    KimiK2,
    SeedOss,
    Grok2,
    PanguEmbed,
    SolarOpen,
}

pub const NAMED: &[(&str, Template)] = &[
    ("chatml", Template::Chatml),
    ("llama2", Template::Llama2),
    ("llama2-sys", Template::Llama2Sys),
    ("llama2-sys-bos", Template::Llama2SysBos),
    ("llama2-sys-strip", Template::Llama2SysStrip),
    ("mistral-v1", Template::MistralV1),
    ("mistral-v3", Template::MistralV3),
    ("mistral-v3-tekken", Template::MistralV3Tekken),
    ("mistral-v7", Template::MistralV7),
    ("mistral-v7-tekken", Template::MistralV7Tekken),
    ("phi3", Template::Phi3),
    ("phi4", Template::Phi4),
    ("falcon3", Template::Falcon3),
    ("zephyr", Template::Zephyr),
    ("monarch", Template::Monarch),
    ("gemma", Template::Gemma),
    ("orion", Template::Orion),
    ("openchat", Template::Openchat),
    ("vicuna", Template::Vicuna),
    ("vicuna-orca", Template::VicunaOrca),
    ("deepseek", Template::Deepseek),
    ("deepseek2", Template::Deepseek2),
    ("deepseek3", Template::Deepseek3),
    ("deepseek-ocr", Template::DeepseekOcr),
    ("command-r", Template::CommandR),
    ("llama3", Template::Llama3),
    ("chatglm3", Template::Chatglm3),
    ("chatglm4", Template::Chatglm4),
    ("glmedge", Template::Glmedge),
    ("minicpm", Template::Minicpm),
    ("exaone3", Template::Exaone3),
    ("exaone4", Template::Exaone4),
    ("exaone-moe", Template::ExaoneMoe),
    ("rwkv-world", Template::RwkvWorld),
    ("granite", Template::Granite3),
    ("granite-4.0", Template::Granite40),
    ("granite-4.1", Template::Granite41),
    ("gigachat", Template::Gigachat),
    ("megrez", Template::Megrez),
    ("yandex", Template::Yandex),
    ("bailing", Template::Bailing),
    ("bailing-think", Template::BailingThink),
    ("bailing2", Template::Bailing2),
    ("llama4", Template::Llama4),
    ("smolvlm", Template::Smolvlm),
    ("hunyuan-moe", Template::HunyuanMoe),
    ("gpt-oss", Template::OpenaiMoe),
    ("hunyuan-dense", Template::HunyuanDense),
    ("hunyuan-vl", Template::HunyuanVl),
    ("kimi-k2", Template::KimiK2),
    ("seed_oss", Template::SeedOss),
    ("grok-2", Template::Grok2),
    ("pangu-embedded", Template::PanguEmbed),
    ("solar-open", Template::SolarOpen),
];

pub fn named(name: &str) -> Option<Template> {
    NAMED.iter().find(|(n, _)| *n == name).map(|(_, t)| *t)
}

pub fn detect(tmpl: &str) -> Option<Template> {
    use Template::*;
    if let Some(t) = named(tmpl) {
        return Some(t);
    }
    let has = |needle: &str| tmpl.contains(needle);
    Some(if has("<|im_start|>") {
        if has("<|im_sep|>") {
            Phi4
        } else if has("<end_of_utterance>") {
            Smolvlm
        } else {
            Chatml
        }
    } else if tmpl.starts_with("mistral") || has("[INST]") {
        if has("[SYSTEM_PROMPT]") {
            MistralV7
        } else if has("' [INST] ' + system_message") || has("[AVAILABLE_TOOLS]") {
            if has(" [INST]") {
                MistralV1
            } else if has("\"[INST]\"") {
                MistralV3Tekken
            } else {
                MistralV3
            }
        } else if has("content.strip()") {
            Llama2SysStrip
        } else if has("bos_token + '[INST]") {
            Llama2SysBos
        } else if has("<<SYS>>") {
            Llama2Sys
        } else {
            Llama2
        }
    } else if has("<|assistant|>") && has("<|end|>") {
        Phi3
    } else if has("[gMASK]<sop>") {
        Chatglm4
    } else if has("<|assistant|>") && has("<|user|>") {
        if has("<|tool_declare|>") {
            ExaoneMoe
        } else if has("</s>") {
            Falcon3
        } else {
            Glmedge
        }
    } else if has("<|{{ item['role'] }}|>") && has("<|begin_of_image|>") {
        Glmedge
    } else if has("<|user|>") && has("<|endoftext|>") {
        Zephyr
    } else if has("bos_token + message['role']") {
        Monarch
    } else if has("<start_of_turn>") {
        Gemma
    } else if has("'\\n\\nAssistant: ' + eos_token") {
        Orion
    } else if has("GPT4 Correct ") {
        Openchat
    } else if has("USER: ") && has("ASSISTANT: ") {
        if has("SYSTEM: ") { VicunaOrca } else { Vicuna }
    } else if has("### Instruction:") && has("<|EOT|>") {
        Deepseek
    } else if has("<|START_OF_TURN_TOKEN|>") && has("<|USER_TOKEN|>") {
        CommandR
    } else if has("<|start_header_id|>") && has("<|end_header_id|>") {
        Llama3
    } else if has("[gMASK]sop") {
        Chatglm3
    } else if has("<用户>") {
        Minicpm
    } else if has("'Assistant: ' + message['content'] + eos_token") {
        Deepseek2
    } else if has("<｜Assistant｜>") && has("<｜User｜>") && has("<｜end▁of▁sentence｜>") {
        Deepseek3
    } else if has("[|system|]") && has("[|assistant|]") && has("[|endofturn|]") {
        if has("[|tool|]") { Exaone4 } else { Exaone3 }
    } else if has("rwkv-world") || has("{{- 'User: ' + message['content']|trim + '\\n\\n' -}}") {
        RwkvWorld
    } else if has("<|start_of_role|>") {
        if has("<tool_call>") || has("<tools>") {
            if has("g4_default_system_message") { Granite40 } else { Granite41 }
        } else {
            Granite3
        }
    } else if has("message['role'] + additional_special_tokens[0] + message['content'] + additional_special_tokens[1]")
    {
        Gigachat
    } else if has("<|role_start|>") {
        Megrez
    } else if has(" Ассистент:") {
        Yandex
    } else if has("<role>ASSISTANT</role>") && has("'HUMAN'") {
        Bailing
    } else if has("<role>ASSISTANT</role>") && has("\"HUMAN\"") && has("<think>") {
        BailingThink
    } else if has("<role>ASSISTANT</role>") && has("<role>HUMAN</role>") && has("<|role_end|>") {
        Bailing2
    } else if has("<|header_start|>") && has("<|header_end|>") {
        Llama4
    } else if has("<|endofuserprompt|>") {
        Dots1
    } else if has("<|extra_0|>") && has("<|extra_4|>") {
        HunyuanMoe
    } else if has("<|start|>") && has("<|channel|>") {
        OpenaiMoe
    } else if has("<｜hy_Assistant｜>") && has("<｜hy_begin▁of▁sentence｜>") {
        HunyuanVl
    } else if has("<｜hy_Assistant｜>") && has("<｜hy_place▁holder▁no▁3｜>") {
        HunyuanDense
    } else if has("<|im_assistant|>assistant<|im_middle|>") {
        KimiK2
    } else if has("<seed:bos>") {
        SeedOss
    } else if has("'Assistant: '  + message['content'] + '<|separator|>") {
        Grok2
    } else if has("[unused9]系统：[unused10]") {
        PanguEmbed
    } else if has("<|begin|>") && has("<|end|>") && has("<|content|>") {
        SolarOpen
    } else {
        return None;
    })
}

pub struct Message<'a> {
    pub role: &'a str,
    pub content: &'a str,
}

fn upper_first(role: &str) -> String {
    let mut chars = role.chars();
    match chars.next() {
        Some(first) => first.to_ascii_uppercase().to_string() + chars.as_str(),
        None => String::new(),
    }
}

pub fn apply(tmpl: Template, chat: &[Message<'_>], add_ass: bool) -> String {
    use Template::*;
    let mut ss = String::new();
    match tmpl {
        Chatml => {
            for m in chat {
                ss += &format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content);
            }
            if add_ass {
                ss += "<|im_start|>assistant\n";
            }
        }
        MistralV7 | MistralV7Tekken => {
            let sp = if tmpl == MistralV7 { " " } else { "" };
            for m in chat {
                match m.role {
                    "system" => ss += &format!("[SYSTEM_PROMPT]{sp}{}[/SYSTEM_PROMPT]", m.content),
                    "user" => ss += &format!("[INST]{sp}{}[/INST]", m.content),
                    _ => ss += &format!("{sp}{}</s>", m.content),
                }
            }
        }
        MistralV1 | MistralV3 | MistralV3Tekken => {
            let leading = if tmpl == MistralV1 { " " } else { "" };
            let trailing = if tmpl == MistralV3Tekken { "" } else { " " };
            let trim_assistant = tmpl == MistralV3;
            let mut inside = false;
            for m in chat {
                if !inside {
                    ss += &format!("{leading}[INST]{trailing}");
                    inside = true;
                }
                match m.role {
                    "system" => ss += &format!("{}\n\n", m.content),
                    "user" => ss += &format!("{}{leading}[/INST]", m.content),
                    _ => {
                        ss += &format!("{trailing}{}</s>", if trim_assistant { m.content.trim() } else { m.content });
                        inside = false;
                    }
                }
            }
        }
        Llama2 | Llama2Sys | Llama2SysBos | Llama2SysStrip => {
            let system = tmpl != Llama2;
            let bos_inside = tmpl == Llama2SysBos;
            let strip = tmpl == Llama2SysStrip;
            let mut inside = true;
            ss += "[INST] ";
            for m in chat {
                let content = if strip { m.content.trim() } else { m.content };
                if !inside {
                    inside = true;
                    ss += if bos_inside { "<s>[INST] " } else { "[INST] " };
                }
                match m.role {
                    "system" if system => ss += &format!("<<SYS>>\n{content}\n<</SYS>>\n\n"),
                    "system" => ss += &format!("{content}\n"),
                    "user" => ss += &format!("{content} [/INST]"),
                    _ => {
                        ss += &format!("{content}</s>");
                        inside = false;
                    }
                }
            }
        }
        Phi3 => {
            for m in chat {
                ss += &format!("<|{}|>\n{}<|end|>\n", m.role, m.content);
            }
            if add_ass {
                ss += "<|assistant|>\n";
            }
        }
        Phi4 => {
            for m in chat {
                ss += &format!("<|im_start|>{}<|im_sep|>{}<|im_end|>", m.role, m.content);
            }
            if add_ass {
                ss += "<|im_start|>assistant<|im_sep|>";
            }
        }
        Falcon3 => {
            for m in chat {
                ss += &format!("<|{}|>\n{}\n", m.role, m.content);
            }
            if add_ass {
                ss += "<|assistant|>\n";
            }
        }
        Zephyr => {
            for m in chat {
                ss += &format!("<|{}|>\n{}<|endoftext|>\n", m.role, m.content);
            }
            if add_ass {
                ss += "<|assistant|>\n";
            }
        }
        Monarch => {
            for (i, m) in chat.iter().enumerate() {
                ss += &format!("{}{}\n{}</s>\n", if i == 0 { "" } else { "<s>" }, m.role, m.content);
            }
            if add_ass {
                ss += "<s>assistant\n";
            }
        }
        Gemma => {
            let mut system = String::new();
            for m in chat {
                if m.role == "system" {
                    system += m.content.trim();
                    continue;
                }
                let role = if m.role == "assistant" { "model" } else { m.role };
                ss += &format!("<start_of_turn>{role}\n");
                if !system.is_empty() && role != "model" {
                    ss += &format!("{system}\n\n");
                    system.clear();
                }
                ss += &format!("{}<end_of_turn>\n", m.content.trim());
            }
            if add_ass {
                ss += "<start_of_turn>model\n";
            }
        }
        Orion => {
            let mut system = String::new();
            for m in chat {
                match m.role {
                    "system" => system += m.content,
                    "user" => {
                        ss += "Human: ";
                        if !system.is_empty() {
                            ss += &format!("{system}\n\n");
                            system.clear();
                        }
                        ss += &format!("{}\n\nAssistant: </s>", m.content);
                    }
                    _ => ss += &format!("{}</s>", m.content),
                }
            }
        }
        Openchat => {
            for m in chat {
                if m.role == "system" {
                    ss += &format!("{}<|end_of_turn|>", m.content);
                } else {
                    ss += &format!("GPT4 Correct {}: {}<|end_of_turn|>", upper_first(m.role), m.content);
                }
            }
            if add_ass {
                ss += "GPT4 Correct Assistant:";
            }
        }
        Vicuna | VicunaOrca => {
            for m in chat {
                match m.role {
                    "system" if tmpl == VicunaOrca => ss += &format!("SYSTEM: {}\n", m.content),
                    "system" => ss += &format!("{}\n\n", m.content),
                    "user" => ss += &format!("USER: {}\n", m.content),
                    "assistant" => ss += &format!("ASSISTANT: {}</s>\n", m.content),
                    _ => {}
                }
            }
            if add_ass {
                ss += "ASSISTANT:";
            }
        }
        Deepseek => {
            for m in chat {
                match m.role {
                    "system" => ss += m.content,
                    "user" => ss += &format!("### Instruction:\n{}\n", m.content),
                    "assistant" => ss += &format!("### Response:\n{}\n<|EOT|>\n", m.content),
                    _ => {}
                }
            }
            if add_ass {
                ss += "### Response:\n";
            }
        }
        CommandR => {
            for m in chat {
                let token = match m.role {
                    "system" => "<|SYSTEM_TOKEN|>",
                    "user" => "<|USER_TOKEN|>",
                    "assistant" => "<|CHATBOT_TOKEN|>",
                    _ => continue,
                };
                ss += &format!("<|START_OF_TURN_TOKEN|>{token}{}<|END_OF_TURN_TOKEN|>", m.content.trim());
            }
            if add_ass {
                ss += "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>";
            }
        }
        Llama3 => {
            for m in chat {
                ss += &format!("<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>", m.role, m.content.trim());
            }
            if add_ass {
                ss += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            }
        }
        Chatglm3 => {
            ss += "[gMASK]sop";
            for m in chat {
                ss += &format!("<|{}|>\n {}", m.role, m.content);
            }
            if add_ass {
                ss += "<|assistant|>";
            }
        }
        Chatglm4 => {
            ss += "[gMASK]<sop>";
            for m in chat {
                ss += &format!("<|{}|>\n{}", m.role, m.content);
            }
            if add_ass {
                ss += "<|assistant|>\n";
            }
        }
        Glmedge => {
            for m in chat {
                ss += &format!("<|{}|>\n{}", m.role, m.content);
            }
            if add_ass {
                ss += "<|assistant|>";
            }
        }
        Minicpm => {
            for m in chat {
                if m.role == "user" {
                    ss += &format!("<用户>{}<AI>", m.content.trim());
                } else {
                    ss += m.content.trim();
                }
            }
        }
        Deepseek2 => {
            for m in chat {
                match m.role {
                    "system" => ss += &format!("{}\n\n", m.content),
                    "user" => ss += &format!("User: {}\n\n", m.content),
                    "assistant" => ss += &format!("Assistant: {}<｜end▁of▁sentence｜>", m.content),
                    _ => {}
                }
            }
            if add_ass {
                ss += "Assistant:";
            }
        }
        Deepseek3 => {
            for m in chat {
                match m.role {
                    "system" => ss += &format!("{}\n\n", m.content),
                    "user" => ss += &format!("<｜User｜>{}", m.content),
                    "assistant" => ss += &format!("<｜Assistant｜>{}<｜end▁of▁sentence｜>", m.content),
                    _ => {}
                }
            }
            if add_ass {
                ss += "<｜Assistant｜>";
            }
        }
        DeepseekOcr => {
            for m in chat {
                ss += m.content;
            }
        }
        Exaone3 | Exaone4 => {
            for m in chat {
                match m.role {
                    "system" => ss += &format!("[|system|]{}[|endofturn|]\n", m.content.trim()),
                    "user" => ss += &format!("[|user|]{}\n", m.content.trim()),
                    "assistant" => ss += &format!("[|assistant|]{}[|endofturn|]\n", m.content.trim()),
                    "tool" if tmpl == Exaone4 => ss += &format!("[|tool|]{}[|endofturn|]\n", m.content.trim()),
                    _ => {}
                }
            }
            if add_ass {
                ss += "[|assistant|]";
            }
        }
        ExaoneMoe => {
            for m in chat {
                if matches!(m.role, "system" | "user" | "assistant" | "tool") {
                    ss += &format!("<|{}|>\n{}<|endofturn|>\n", m.role, m.content.trim());
                }
            }
            if add_ass {
                ss += "<|assistant|>\n";
            }
        }
        RwkvWorld => {
            for (i, m) in chat.iter().enumerate() {
                match m.role {
                    "system" => ss += &format!("System: {}\n\n", m.content.trim()),
                    "user" => {
                        ss += &format!("User: {}\n\n", m.content.trim());
                        if i == chat.len() - 1 {
                            ss += "Assistant:";
                        }
                    }
                    "assistant" => ss += &format!("Assistant: {}\n\n", m.content.trim()),
                    _ => {}
                }
            }
        }
        Granite3 => {
            for m in chat {
                ss += &format!("<|start_of_role|>{}<|end_of_role|>", m.role);
                if m.role == "assistant_tool_call" {
                    ss += "<|tool_call|>";
                }
                ss += &format!("{}<|end_of_text|>\n", m.content);
            }
            if add_ass {
                ss += "<|start_of_role|>assistant<|end_of_role|>";
            }
        }
        Granite40 | Granite41 => {
            for m in chat {
                if m.role == "assistant_tool_call" {
                    ss += "<|start_of_role|>assistant<|end_of_role|><|tool_call|>";
                } else {
                    ss += &format!("<|start_of_role|>{}<|end_of_role|>", m.role);
                }
                ss += &format!("{}<|end_of_text|>\n", m.content);
            }
            if add_ass {
                ss += "<|start_of_role|>assistant<|end_of_role|>";
            }
        }
        Gigachat => {
            let system = chat.first().is_some_and(|m| m.role == "system");
            if system {
                ss += &format!("<s>{}<|message_sep|>", chat[0].content);
            } else {
                ss += "<s>";
            }
            for m in &chat[usize::from(system)..] {
                match m.role {
                    "user" => {
                        ss += &format!(
                            "user<|role_sep|>{}<|message_sep|>available functions<|role_sep|>[]<|message_sep|>",
                            m.content
                        )
                    }
                    "assistant" => ss += &format!("assistant<|role_sep|>{}<|message_sep|>", m.content),
                    _ => {}
                }
            }
            if add_ass {
                ss += "assistant<|role_sep|>";
            }
        }
        Megrez => {
            for m in chat {
                ss += &format!("<|role_start|>{}<|role_end|>{}<|turn_end|>", m.role, m.content);
            }
            if add_ass {
                ss += "<|role_start|>assistant<|role_end|>";
            }
        }
        Yandex => {
            for m in chat {
                match m.role {
                    "user" => ss += &format!(" Пользователь: {}\n\n", m.content),
                    "assistant" => ss += &format!(" Ассистент: {}\n\n", m.content),
                    _ => {}
                }
            }
            if add_ass {
                ss += " Ассистент:[SEP]";
            }
        }
        Bailing | BailingThink => {
            for m in chat {
                let role = if m.role == "user" { "HUMAN".to_string() } else { m.role.to_ascii_uppercase() };
                ss += &format!("<role>{role}</role>{}", m.content);
            }
            if add_ass {
                ss += "<role>ASSISTANT</role>";
                if tmpl == BailingThink {
                    ss += "<think>";
                }
            }
        }
        Bailing2 => {
            if !chat.first().is_some_and(|m| m.role == "system") {
                ss += "<role>SYSTEM</role>detailed thinking off<|role_end|>";
            }
            for m in chat {
                let role = if m.role == "user" { "HUMAN".to_string() } else { m.role.to_ascii_uppercase() };
                ss += &format!("<role>{role}</role>{}<|role_end|>", m.content);
            }
            if add_ass {
                ss += "<role>ASSISTANT</role>";
            }
        }
        Llama4 => {
            for m in chat {
                ss += &format!("<|header_start|>{}<|header_end|>\n\n{}<|eot|>", m.role, m.content.trim());
            }
            if add_ass {
                ss += "<|header_start|>assistant<|header_end|>\n\n";
            }
        }
        Smolvlm => {
            ss += "<|im_start|>";
            for m in chat {
                match m.role {
                    "system" => ss += &format!("{}\n\n", m.content),
                    "user" => ss += &format!("User: {}<end_of_utterance>\n", m.content),
                    _ => ss += &format!("Assistant: {}<end_of_utterance>\n", m.content),
                }
            }
            if add_ass {
                ss += "Assistant:";
            }
        }
        Dots1 => {
            for m in chat {
                match m.role {
                    "system" => ss += &format!("<|system|>{}<|endofsystem|>", m.content),
                    "user" => ss += &format!("<|userprompt|>{}<|endofuserprompt|>", m.content),
                    _ => ss += &format!("<|response|>{}<|endofresponse|>", m.content),
                }
            }
            if add_ass {
                ss += "<|response|>";
            }
        }
        HunyuanMoe => {
            for m in chat {
                match m.role {
                    "system" => ss += &format!("<|startoftext|>{}<|extra_4|>", m.content),
                    "assistant" => ss += &format!("{}<|eos|>", m.content),
                    _ => ss += &format!("<|startoftext|>{}<|extra_0|>", m.content),
                }
            }
        }
        OpenaiMoe => {
            for m in chat {
                ss += &format!(
                    "<|start|>{}<|message|>{}{}",
                    m.role,
                    m.content,
                    if m.role == "assistant" { "<|return|>" } else { "<|end|>" }
                );
            }
            if add_ass {
                ss += "<|start|>assistant";
            }
        }
        HunyuanDense => {
            for (i, m) in chat.iter().enumerate() {
                if i == 0 && m.role == "system" {
                    ss += &format!("{}<｜hy_place▁holder▁no▁3｜>", m.content);
                }
                match m.role {
                    "assistant" => ss += &format!("<｜hy_Assistant｜>{}<｜hy_place▁holder▁no▁2｜>", m.content),
                    "user" => ss += &format!("<｜hy_User｜>{}<｜hy_Assistant｜>", m.content),
                    _ => {}
                }
            }
        }
        HunyuanVl => {
            ss += "<｜hy_begin▁of▁sentence｜>";
            for (i, m) in chat.iter().enumerate() {
                if i == 0 && m.role == "system" {
                    ss += &format!("{}<｜hy_place▁holder▁no▁3｜>", m.content);
                    continue;
                }
                match m.role {
                    "user" => ss += &format!("{}<｜hy_User｜>", m.content),
                    "assistant" => ss += &format!("{}<｜hy_Assistant｜>", m.content),
                    _ => {}
                }
            }
        }
        KimiK2 => {
            for m in chat {
                ss += match m.role {
                    "system" => "<|im_system|>system<|im_middle|>",
                    "user" => "<|im_user|>user<|im_middle|>",
                    "assistant" => "<|im_assistant|>assistant<|im_middle|>",
                    "tool" => "<|im_system|>tool<|im_middle|>",
                    _ => "",
                };
                ss += &format!("{}<|im_end|>", m.content);
            }
            if add_ass {
                ss += "<|im_assistant|>assistant<|im_middle|>";
            }
        }
        SeedOss => {
            for m in chat {
                ss += &format!(
                    "<seed:bos>{}\n{}<seed:eos>",
                    m.role,
                    if m.role == "assistant" { m.content.trim() } else { m.content }
                );
            }
            if add_ass {
                ss += "<seed:bos>assistant\n";
            }
        }
        Grok2 => {
            for m in chat {
                match m.role {
                    "system" => ss += &format!("System: {}<|separator|>\n\n", m.content.trim()),
                    "user" => ss += &format!("Human: {}<|separator|>\n\n", m.content.trim()),
                    "assistant" => ss += &format!("Assistant: {}<|separator|>\n\n", m.content),
                    _ => {}
                }
            }
            if add_ass {
                ss += "Assistant:";
            }
        }
        PanguEmbed => {
            for (i, m) in chat.iter().enumerate() {
                if i == 0 && m.role != "system" {
                    ss += "[unused9]系统：[unused10]";
                }
                let label = match m.role {
                    "system" => "系统",
                    "user" => "用户",
                    "assistant" => "助手",
                    "tool" => "工具",
                    "function" => "方法",
                    _ => continue,
                };
                ss += &format!("[unused9]{label}：{}[unused10]", m.content);
            }
            if add_ass {
                ss += "[unused9]助手：";
            }
        }
        SolarOpen => {
            for m in chat {
                ss += &format!("<|begin|>{}<|content|>{}<|end|>", m.role, m.content);
            }
            if add_ass {
                ss += "<|begin|>assistant";
            }
        }
    }
    ss
}

pub const END_MARKERS: &[&str] = &[
    "<|eot_id|>",
    "<|im_end|>",
    "<|end_of_text|>",
    "<|endoftext|>",
    "<end_of_utterance>",
    "<end_of_turn>",
    "<turn|>",
    "<|tool_response>",
    "<|eot|>",
    "<|return|>",
    "<|call|>",
    "<|END_OF_TURN_TOKEN|>",
    "<|EOT|>",
    "<seed:eos>",
    "<|endofturn|>",
    "[|endofturn|]",
    "<|end_of_turn|>",
    "<|endofresponse|>",
    "<|turn_end|>",
    "<|role_end|>",
    "<|separator|>",
    "<|message_sep|>",
    "<｜end▁of▁sentence｜>",
    "<|eos|>",
    "<｜hy_place▁holder▁no▁2｜>",
];
