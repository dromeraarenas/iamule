//! Tool calling (OpenAI's function calling) for the local API.
//!
//! The tools a request offers, and the calls and results in its history, are
//! written in the format of each model family's official chat template
//! (`written`); the calls an answer makes are read back from its text
//! (`read`, and `Watch` while it streams). The rewrite gives plain messages of
//! the roles the chat templates already know, so a question travels to the
//! coordinators as it always did.

use std::fmt;

use serde::Deserialize;
use serde::de::{Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Value, json};

use crate::brake::Cleared;
use crate::client::Message;
use crate::models::ModelId;

/// JSON that keeps the order of an object's keys as the client wrote them:
/// the prompt lists the tools, and a call its arguments, in that order, as
/// the templates do.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Json {
    #[default]
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    /// `text` read as JSON, if it is.
    pub fn parse(text: &str) -> Option<Json> {
        serde_json::from_str(text).ok()
    }

    /// The value under `key` of an object.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(text) => Some(text),
            _ => None,
        }
    }

    /// The items of an array; none for anything else.
    pub fn items(&self) -> &[Json] {
        match self {
            Json::Array(items) => items,
            _ => &[],
        }
    }

    /// As the templates' `tojson` writes it (Python's `json.dumps`): `, ` and
    /// `: ` between items, other alphabets as they are.
    pub fn python(&self) -> String {
        let mut out = String::new();
        self.write(&mut out, ", ", ": ");
        out
    }

    /// Without spaces, as OpenAI sends a call's arguments.
    pub fn compact(&self) -> String {
        let mut out = String::new();
        self.write(&mut out, ",", ":");
        out
    }

    fn write(&self, out: &mut String, comma: &str, colon: &str) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Number(n) => out.push_str(&n.to_string()),
            Json::String(text) => write_string(out, text),
            Json::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(comma);
                    }
                    item.write(out, comma, colon);
                }
                out.push(']');
            }
            Json::Object(fields) => {
                out.push('{');
                for (i, (key, value)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(comma);
                    }
                    write_string(out, key);
                    out.push_str(colon);
                    value.write(out, comma, colon);
                }
                out.push('}');
            }
        }
    }
}

fn write_string(out: &mut String, text: &str) {
    out.push_str(&serde_json::to_string(text).expect("a string serializes"));
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(JsonVisitor)
    }
}

struct JsonVisitor;

impl<'de> Visitor<'de> for JsonVisitor {
    type Value = Json;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_bool<E>(self, b: bool) -> Result<Json, E> {
        Ok(Json::Bool(b))
    }

    fn visit_i64<E>(self, n: i64) -> Result<Json, E> {
        Ok(Json::Number(n.into()))
    }

    fn visit_u64<E>(self, n: u64) -> Result<Json, E> {
        Ok(Json::Number(n.into()))
    }

    fn visit_f64<E>(self, n: f64) -> Result<Json, E> {
        Ok(serde_json::Number::from_f64(n).map_or(Json::Null, Json::Number))
    }

    fn visit_str<E>(self, text: &str) -> Result<Json, E> {
        Ok(Json::String(text.to_string()))
    }

    fn visit_string<E>(self, text: String) -> Result<Json, E> {
        Ok(Json::String(text))
    }

    fn visit_unit<E>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }

    fn visit_none<E>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Json, D::Error> {
        Json::deserialize(deserializer)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element()? {
            items.push(item);
        }
        Ok(Json::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
        let mut fields = Vec::new();
        while let Some((key, value)) = map.next_entry::<String, Json>()? {
            fields.push((key, value));
        }
        Ok(Json::Object(fields))
    }
}

/// A call to a tool: its name and its arguments, a JSON object as text (as
/// OpenAI carries them).
#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub name: String,
    pub arguments: String,
}

impl Call {
    /// One of the `tool_calls` of an OpenAI assistant message.
    pub fn from_openai(call: &Json) -> Option<Call> {
        let function = call.get("function").unwrap_or(call);
        let name = function.get("name")?.as_str()?.to_string();
        let arguments = match function.get("arguments") {
            // No arguments at all are an empty object, as the templates need JSON.
            Some(Json::String(text)) if text.trim().is_empty() => "{}".into(),
            Some(Json::String(text)) => text.clone(),
            None | Some(Json::Null) => "{}".into(),
            Some(other) => other.compact(),
        };
        Some(Call { name, arguments })
    }

    /// The arguments, key by key; none if they are not a JSON object.
    fn fields(&self) -> Vec<(String, Json)> {
        match Json::parse(&self.arguments) {
            Some(Json::Object(fields)) => fields,
            _ => Vec::new(),
        }
    }
}

/// The calls of an answer as OpenAI's `tool_calls`, each with a new id.
pub fn openai(cleared: &Cleared<'_>) -> Value {
    cleared
        .calls()
        .iter()
        .enumerate()
        .map(|(index, call)| {
            json!({
                "index": index,
                "id": call_id(),
                "type": "function",
                "function": { "name": call.name, "arguments": call.arguments },
            })
        })
        .collect()
}

/// A random call id, as OpenAI's look.
fn call_id() -> String {
    let random = getrandom::u64().expect("the system's random source works");
    format!("call_{random:016x}")
}

/// How a model family writes tools, calls and results.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    /// Qwen3: JSON calls in `<tool_call>`, results in `<tool_response>` in a user turn.
    Hermes,
    /// Qwen3.5 and its kin: `<function=…>` calls with a `<parameter=…>` per
    /// argument; the tools before the system text.
    QwenXml,
    /// Nemotron 3.5 Lightning: the calls of `QwenXml`, its tools in XML after
    /// the system text.
    Lightning,
    /// Nemotron Cascade 3: as `Lightning`, with results in a `tool` turn.
    Cascade,
    /// Qwen4: the calls of `QwenXml`, a system turn of its own for the tools
    /// and a `tool` role for results.
    Qwen4,
    /// GLM-4.5 and GLM-4.7: `<tool_call>name<arg_key>…` calls, results after `<|observation|>`.
    Glm,
    /// GLM-5.3: as `Glm`, but it lists only each tool's function.
    Glm53,
    /// Muse Glimmer: `<atem:invoke>` calls, one per message addressed to the
    /// tool, and each result in a message of the tool's.
    Atem,
    /// MiniCPM5: `<function name="…">` calls with a `<param name="…">` per
    /// argument (CDATA around `<`, `&` or line breaks), the tools after the
    /// system text and the results in a user turn.
    MiniCpm,
}

/// The dialect of `model`; `None` for a model whose tool format IAMule does not write.
pub fn dialect(model: ModelId) -> Option<Dialect> {
    use ModelId::*;
    Some(match model {
        Qwen3_30bA3b | Qwen3_4b | Qwen3_14b | Qwen3_30bA3b2507 | Qwen3_4b2507 => Dialect::Hermes,
        Qwen35_35bA3b | Qwen36_35bA3b | Qwen35_0_8b | Qwen35_2b | Qwen35_4b | Qwen35_9b
        | Qwen38_27b | Qwen35_122bA10b | Qwen35_397bA17b | SenseNovaLoop9b | MaxwellV1Flash
        | Raon1Mini => Dialect::QwenXml,
        NemotronLightning30bA3b => Dialect::Lightning,
        NemotronCascade3_30bA3b => Dialect::Cascade,
        Qwen4_35bA3b => Dialect::Qwen4,
        Glm47Flash | Glm45Air => Dialect::Glm,
        Glm53Flash => Dialect::Glm53,
        MuseGlimmer15_30b => Dialect::Atem,
        MiniCpm5_15bA2_5b => Dialect::MiniCpm,
        Flint1_1 | Nanbeige43_33b | Gemma4_26bA4b | NemotronBoltE4b | NemotronBoltE2b
        | GptOss20b | Hy3 | Inkling2Mini => return None,
    })
}

/// Why a request that offers tools is refused for `model`.
pub fn unsupported(model: ModelId) -> String {
    format!(
        "this model ({model}) does not support tools (function calling); use a Qwen3, \
         Qwen3.5/3.6/3.8, Qwen4, GLM, Nemotron (Lightning, Cascade 3), SenseNova, Maxwell, \
         Raon, Muse Glimmer or MiniCPM5 model, or leave `tools` out"
    )
}

/// A message of a request, with the calls it made (an assistant's).
pub struct Said {
    pub message: Message,
    pub calls: Vec<Call>,
    /// The tool a result comes from, for the dialects that name it.
    pub tool: Option<String>,
}

/// `said` as `dialect` writes it, with the `tools` offered (none: no tools text).
pub fn written(dialect: Dialect, tools: &[Json], said: Vec<Said>) -> Vec<Message> {
    if dialect == Dialect::Atem {
        return atem_written(tools, said);
    }
    let mut out = Vec::with_capacity(said.len() + 1);
    let mut said = said.into_iter().peekable();
    if !tools.is_empty() {
        let listed = tools_text(dialect, tools);
        let first_is_system = said
            .peek()
            .is_some_and(|s| matches!(s.message.role.as_str(), "system" | "developer"));
        let content = match dialect {
            Dialect::Hermes
            | Dialect::QwenXml
            | Dialect::Lightning
            | Dialect::Cascade
            | Dialect::MiniCpm
                if first_is_system =>
            {
                let system = said.next().expect("peeked").message.content;
                beside_system(dialect, system.trim(), listed)
            }
            _ => listed,
        };
        out.push(message("system", content));
    }
    while let Some(Said {
        message: m, calls, ..
    }) = said.next()
    {
        if m.role == "assistant" && !calls.is_empty() {
            let content = with_calls(dialect, m.content.trim(), &calls);
            out.push(Message { content, ..m });
        } else if m.role == "tool" && dialect != Dialect::Qwen4 {
            // A run of results goes as one turn.
            let mut results = vec![m.content];
            while let Some(next) = said.next_if(|s| s.message.role == "tool") {
                results.push(next.message.content);
            }
            out.push(results_turn(dialect, &results));
        } else {
            out.push(m);
        }
    }
    out
}

fn message(role: &str, content: String) -> Message {
    Message {
        role: role.into(),
        content,
        reasoning_content: None,
        images: Vec::new(),
    }
}

/// The system text with the `listed` tools, where `dialect`'s template puts them.
fn beside_system(dialect: Dialect, system: &str, listed: String) -> String {
    if system.is_empty() {
        return listed;
    }
    match dialect {
        Dialect::QwenXml => format!("{listed}\n\n{system}"),
        // Its system text may say where the tools go.
        Dialect::MiniCpm if system.contains(TOOLS_PLACE) => system.replace(TOOLS_PLACE, &listed),
        _ => format!("{system}\n\n{listed}"),
    }
}

/// Qwen3.5's rules for a call, after its list of tools.
const QWEN_XML_RULES: &str = "\n\nIf you choose to call a function ONLY reply in the following \
format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\n\
value_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n\
that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n\
- Function calls MUST follow the specified format: an inner <function=...></function> block must be \
nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may \
provide optional reasoning for your function call in natural language BEFORE the function call, but \
NOT after\n- If there is no function call available, answer the question like normal with your \
current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// How Qwen3, Qwen4 and GLM open their list of tools.
const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user \
query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";

const GLM_FORMAT: &str = "</tools>\n\nFor each function call, output the function name and \
arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}\
</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>\
{arg-value-2}</arg_value>...</tool_call>";

/// Where a system text of MiniCPM5 takes the tools, instead of after it.
const TOOLS_PLACE: &str = "<tool_def_sep>";

/// How MiniCPM5 opens its list of tools.
const MINICPM_HEAD: &str = "# Tools\n\nYou are provided with function signatures within \
<tools></tools> XML tags:\n<tools>";

/// What it says after them.
const MINICPM_RULES: &str = "\n</tools>\n\nTool usage guidelines:\n- You may call zero or more \
functions. If no function calls are needed, just answer normally and do not include any \
<function ... </function>.\n- When calling a function, return an XML object within <function ... \
</function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value\
</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, \
wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";

/// The text that lists `tools` in `dialect`.
fn tools_text(dialect: Dialect, tools: &[Json]) -> String {
    let mut text = String::new();
    match dialect {
        Dialect::Hermes => {
            text.push_str(TOOLS_HEAD);
            for tool in tools {
                text.push('\n');
                text.push_str(&tool.python());
            }
            text.push_str(
                "\n</tools>\n\nFor each function call, return a json object with function name \
                 and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n\
                 {\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
            );
        }
        Dialect::QwenXml => {
            text.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
            for tool in tools {
                text.push('\n');
                text.push_str(&tool.python());
            }
            text.push_str("\n</tools>");
            text.push_str(QWEN_XML_RULES);
        }
        Dialect::Lightning | Dialect::Cascade => {
            text.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
            for tool in tools {
                lightning_tool(&mut text, tool.get("function").unwrap_or(tool));
            }
            text.push_str("\n</tools>");
            text.push_str(QWEN_XML_RULES);
        }
        Dialect::Qwen4 => {
            text.push_str(TOOLS_HEAD);
            text.push('\n');
            for tool in tools {
                text.push_str(&qwen4_tool(tool).python());
                text.push('\n');
            }
            text.push_str(
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
                 <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
                 {parameter-value}\n</parameter>\n</function>\n</tool_call>",
            );
        }
        Dialect::Glm | Dialect::Glm53 => {
            text.push_str(TOOLS_HEAD);
            text.push('\n');
            for tool in tools {
                let listed = if dialect == Dialect::Glm53 {
                    let function = tool.get("function").unwrap_or(tool);
                    if function.get("defer_loading") == Some(&Json::Bool(true)) {
                        continue;
                    }
                    without(function, &["defer_loading", "strict"])
                } else {
                    tool.clone()
                };
                text.push_str(&listed.python());
                text.push('\n');
            }
            text.push_str(GLM_FORMAT);
        }
        Dialect::Atem => atem_tools(&mut text, tools),
        Dialect::MiniCpm => {
            text.push_str(MINICPM_HEAD);
            for tool in tools {
                text.push('\n');
                text.push_str(&tool.python());
            }
            text.push_str(MINICPM_RULES);
        }
    }
    text
}

/// `object` without the fields named in `dropped`.
fn without(object: &Json, dropped: &[&str]) -> Json {
    match object {
        Json::Object(fields) => Json::Object(
            (fields.iter())
                .filter(|(k, _)| !dropped.contains(&k.as_str()))
                .cloned()
                .collect(),
        ),
        other => other.clone(),
    }
}

/// A tool as Qwen4's template lists it: always `{"type": "function", "function": …}`.
fn qwen4_tool(tool: &Json) -> Json {
    if tool.get("type").and_then(Json::as_str) == Some("function") && tool.get("function").is_some()
    {
        return tool.clone();
    }
    let function = tool.get("function").unwrap_or(tool).clone();
    Json::Object(vec![
        ("type".into(), Json::String("function".into())),
        ("function".into(), function),
    ])
}

/// A value as Jinja's `string` filter writes it (Python's `str`).
fn plain(value: &Json) -> String {
    match value {
        Json::String(text) => text.clone(),
        Json::Bool(true) => "True".into(),
        Json::Bool(false) => "False".into(),
        Json::Null => "None".into(),
        other => other.python(),
    }
}

/// The fields of `object` not in `handled`, each as `<key>value</key>` on a line.
fn extra_keys(text: &mut String, object: Option<&Json>, handled: &[&str]) {
    let Some(Json::Object(fields)) = object else {
        return;
    };
    for (key, value) in fields
        .iter()
        .filter(|(k, _)| !handled.contains(&k.as_str()))
    {
        let value = match value {
            Json::Object(_) | Json::Array(_) => value.python(),
            other => plain(other),
        };
        text.push_str(&format!("\n<{key}>{value}</{key}>"));
    }
}

/// One function as Nemotron 3.5 Lightning's template lists it.
fn lightning_tool(text: &mut String, function: &Json) {
    let name = function.get("name").map(plain).unwrap_or_default();
    text.push_str(&format!("\n<function>\n<name>{name}</name>"));
    if let Some(description) = function.get("description") {
        text.push_str(&format!(
            "\n<description>{}</description>",
            plain(description).trim()
        ));
    }
    text.push_str("\n<parameters>");
    let parameters = function.get("parameters");
    if let Some(Json::Object(properties)) = parameters.and_then(|p| p.get("properties")) {
        for (name, fields) in properties {
            text.push_str(&format!("\n<parameter>\n<name>{name}</name>"));
            if let Some(kind) = fields.get("type") {
                text.push_str(&format!("\n<type>{}</type>", plain(kind)));
            }
            if let Some(description) = fields.get("description") {
                text.push_str(&format!(
                    "\n<description>{}</description>",
                    plain(description).trim()
                ));
            }
            if let Some(choices) = fields.get("enum") {
                text.push_str(&format!("\n<enum>{}</enum>", choices.python()));
            }
            extra_keys(text, Some(fields), &["name", "type", "description", "enum"]);
            text.push_str("\n</parameter>");
        }
    }
    extra_keys(text, parameters, &["type", "properties", "required"]);
    if let Some(required) = parameters.and_then(|p| p.get("required")) {
        text.push_str(&format!("\n<required>{}</required>", required.python()));
    }
    text.push_str("\n</parameters>");
    extra_keys(
        text,
        Some(function),
        &["type", "name", "description", "parameters"],
    );
    text.push_str("\n</function>");
}

/// An argument's value as the templates write it in a call: a text as it
/// is, anything else as JSON.
fn argument(value: &Json) -> String {
    match value {
        Json::String(text) => text.clone(),
        other => other.python(),
    }
}

/// A call as `<function=…>` with a `<parameter=…>` per argument.
fn xml_call(call: &Call) -> String {
    let mut text = format!("<tool_call>\n<function={}>\n", call.name);
    for (key, value) in call.fields() {
        text.push_str(&format!(
            "<parameter={key}>\n{}\n</parameter>\n",
            argument(&value)
        ));
    }
    text.push_str("</function>\n</tool_call>");
    text
}

/// A call as MiniCPM5 writes it, on one line but for the values that are not.
fn minicpm_call(call: &Call) -> String {
    let mut text = format!("<function name=\"{}\">", call.name);
    for (key, value) in call.fields() {
        let value = argument(&value);
        if value.contains(['<', '&', '\n']) {
            text.push_str(&format!(
                "<param name=\"{key}\"><![CDATA[{value}]]></param>"
            ));
        } else {
            text.push_str(&format!("<param name=\"{key}\">{value}</param>"));
        }
    }
    text.push_str("</function>");
    text
}

/// An assistant's text followed by its calls, as `dialect` writes them.
fn with_calls(dialect: Dialect, content: &str, calls: &[Call]) -> String {
    let mut text = content.to_string();
    for (i, call) in calls.iter().enumerate() {
        let first = i == 0;
        match dialect {
            Dialect::Hermes => {
                if !first || !content.is_empty() {
                    text.push('\n');
                }
                text.push_str(&format!(
                    "<tool_call>\n{{\"name\": \"{}\", \"arguments\": {}}}\n</tool_call>",
                    call.name, call.arguments
                ));
            }
            Dialect::QwenXml => {
                if !first {
                    text.push('\n');
                } else if !content.is_empty() {
                    text.push_str("\n\n");
                }
                text.push_str(&xml_call(call));
            }
            Dialect::Lightning | Dialect::Cascade => {
                if first && !content.is_empty() {
                    text.push('\n');
                }
                text.push_str(&xml_call(call));
                text.push('\n');
            }
            Dialect::Qwen4 => text.push_str(&xml_call(call)),
            Dialect::Glm | Dialect::Glm53 => {
                text.push_str("<tool_call>");
                text.push_str(&call.name);
                for (key, value) in call.fields() {
                    text.push_str(&format!(
                        "<arg_key>{key}</arg_key><arg_value>{}</arg_value>",
                        argument(&value)
                    ));
                }
                text.push_str("</tool_call>");
            }
            Dialect::Atem => text.push_str(&atem_call(call)),
            Dialect::MiniCpm => {
                if !first || !content.is_empty() {
                    // After reasoning alone, a blank line, as it was generated.
                    let alone = first && content.ends_with(THINK_END);
                    text.push_str(if alone { "\n\n" } else { "\n" });
                }
                text.push_str(&minicpm_call(call));
            }
        }
    }
    text
}

/// A run of tool results as one turn: GLM's `tool` role (its template's
/// `<|observation|>`), Cascade's `tool` turn, a user turn for the others.
fn results_turn(dialect: Dialect, results: &[String]) -> Message {
    match dialect {
        Dialect::Glm | Dialect::Glm53 => {
            let content = (results.iter())
                .map(|r| format!("<tool_response>{r}</tool_response>"))
                .collect();
            message("tool", content)
        }
        _ => {
            let content = (results.iter())
                .map(|r| format!("<tool_response>\n{r}\n</tool_response>"))
                .collect::<Vec<_>>()
                .join("\n");
            let role = if dialect == Dialect::Cascade {
                "tool"
            } else {
                "user"
            };
            message(role, content)
        }
    }
}

/// The call a request forces (`tool_choice`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Forced {
    /// Any call (`"required"`).
    Any,
    /// A call to this function.
    Function(String),
}

/// What the assistant's turn starts with when `forced` is asked: the opening of
/// a call in `dialect`'s format, and the function's name if it is fixed. These
/// are the first bytes `with_calls` writes for a call, so the next turn reuses
/// the cache.
pub fn prefill(dialect: Dialect, forced: &Forced) -> String {
    let name = match forced {
        Forced::Any => None,
        Forced::Function(name) => Some(name),
    };
    match (dialect, name) {
        (Dialect::Hermes, None) => "<tool_call>\n".into(),
        (Dialect::Hermes, Some(name)) => format!(
            "<tool_call>\n{{\"name\": {}, \"arguments\": ",
            serde_json::to_string(name).unwrap_or_default()
        ),
        (Dialect::QwenXml | Dialect::Lightning | Dialect::Cascade | Dialect::Qwen4, None) => {
            "<tool_call>\n<function=".into()
        }
        (Dialect::QwenXml | Dialect::Lightning | Dialect::Cascade | Dialect::Qwen4, Some(name)) => {
            format!("<tool_call>\n<function={name}>\n")
        }
        (Dialect::Glm | Dialect::Glm53, name) => {
            format!("<tool_call>{}", name.map_or("", String::as_str))
        }
        // The message is addressed to the tool: "any call" cannot be forced.
        (Dialect::Atem, None) => String::new(),
        (Dialect::Atem, Some(name)) => format!(
            "{}<|message|><atem:function_calls>\n<atem:invoke name=\"{}\">\n",
            atem_header(name),
            atem_attribute(name)
        ),
        (Dialect::MiniCpm, None) => "<function name=\"".into(),
        (Dialect::MiniCpm, Some(name)) => format!("<function name=\"{name}\">"),
    }
}

/// What an answer says: its text, if any, and the calls it makes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Parsed {
    pub content: Option<String>,
    pub calls: Vec<Call>,
}

/// The texts that open a call in `dialect`. A Qwen4 or Raon tokenizer drops
/// `<tool_call>` as a special token: their calls may come as bare `<function=…>`.
fn openers(dialect: Dialect) -> &'static [&'static str] {
    match dialect {
        Dialect::Hermes | Dialect::Glm | Dialect::Glm53 => &["<tool_call>"],
        Dialect::QwenXml | Dialect::Lightning | Dialect::Cascade | Dialect::Qwen4 => {
            &["<tool_call>", "<function="]
        }
        Dialect::Atem => &["<atem:function_calls>"],
        // The second is how the publisher's parser says the model sometimes writes it.
        Dialect::MiniCpm => &["<function name=", "<functionname="],
    }
}

/// Where the first call of `text` opens.
fn opening(dialect: Dialect, text: &str) -> Option<usize> {
    (openers(dialect).iter())
        .filter_map(|opener| text.find(opener))
        .min()
}

const THINK_END: &str = "</think>";

/// Where MiniCPM5's reasoning ends in `text`: after the `</think>` that closes
/// it, or 0 without one. One inside the CDATA block of a `<param>` is a call's
/// argument; a block the reasoning only mentions is not.
pub(crate) fn reasoning_end(text: &str) -> usize {
    text.find(THINK_END)
        .filter(|&at| text[..at].rfind("><![CDATA[") <= text[..at].rfind("]]></param>"))
        .map_or(0, |at| at + THINK_END.len())
}

fn nonempty(text: &str) -> Option<String> {
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_string())
}

/// The calls in an answer's `text`, and its text outside them (before,
/// between and after the calls). Any call that does not read leaves the whole
/// text as text, with no calls. `tools` says which arguments are texts.
pub fn read<'a>(dialect: Dialect, tools: &[Json], text: &'a str) -> Parsed {
    let as_text = || Parsed {
        content: nonempty(text),
        calls: Vec::new(),
    };
    // MiniCPM5 reasons before it answers: a call it names meanwhile is not one.
    let reasoned = match dialect {
        Dialect::MiniCpm => reasoning_end(text),
        _ => 0,
    };
    let Some(start) = opening(dialect, &text[reasoned..]).map(|at| reasoned + at) else {
        return as_text();
    };
    let mut outside = vec![&text[..start]];
    let mut rest = &text[start..];
    let mut calls = Vec::new();
    loop {
        let one = |read: Option<(Call, &'a str)>| read.map(|(call, after)| (vec![call], after));
        let read = match dialect {
            Dialect::Hermes => one(hermes_call(rest)),
            Dialect::QwenXml | Dialect::Lightning | Dialect::Cascade | Dialect::Qwen4 => {
                one(xml_call_in(tools, rest))
            }
            Dialect::Glm | Dialect::Glm53 => one(glm_call(tools, rest)),
            Dialect::Atem => atem_block(tools, rest),
            Dialect::MiniCpm => one(minicpm_call_in(tools, rest)),
        };
        let Some((found, after)) = read else {
            return as_text();
        };
        calls.extend(found);
        let Some(next) = opening(dialect, after) else {
            outside.push(after);
            break;
        };
        outside.push(&after[..next]);
        rest = &after[next..];
    }
    let outside: Vec<&str> = (outside.into_iter())
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .collect();
    Parsed {
        content: (!outside.is_empty()).then(|| outside.join("\n\n")),
        calls,
    }
}

/// As `read`, for an answer that began after the `prefill` of `forced`. A
/// coordinator that did not prefill (an earlier version) leaves the answer
/// whole: if it does not read after the prefill, it is read as it is.
pub fn read_forced(
    dialect: Dialect,
    tools: &[Json],
    forced: Option<&Forced>,
    text: &str,
) -> Parsed {
    let Some(forced) = forced else {
        return read(dialect, tools, text);
    };
    // Atem's prefill starts with the header of its message, which is no text.
    let opening = prefill(dialect, forced);
    let opening = (opening.split_once("<|message|>")).map_or(opening.as_str(), |(_, body)| body);
    let prefilled = read(dialect, tools, &format!("{opening}{text}"));
    if prefilled.calls.is_empty() {
        read(dialect, tools, text)
    } else {
        prefilled
    }
}

/// A name in a message header of Muse Glimmer.
fn atem_header(name: &str) -> String {
    crate::client::glimmer_text(name).replace(['\r', '\n'], " ")
}

/// A name in an attribute of its calls and results, as its template escapes it.
fn atem_attribute(name: &str) -> String {
    atem_header(name)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// What Muse Glimmer's template says before the tools.
const ATEM_HEAD: &str = "In this environment you have access to a set of tools you can use to \
answer the user's question.\n\nYou can invoke a function by writing a \"<atem:function_calls>\" \
block like the following:\n<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n\
<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n\
</atem:function_calls>\n\nString and scalar parameters should be specified as is, while lists and \
objects should use JSON format. Note that spaces for string values are not stripped. The output is \
not expected to be valid XML and is parsed with regular expressions.\nHere are the functions \
available in JSONSchema format:\n// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n\
// Function schemas";

/// What it says after them.
const ATEM_RULES: &str = "\n\nHere are examples of how to call functions in the tool set. To make \
parallel tool calls, emit each call as its own message (one tool call per message) in consecutive \
messages, as shown below:\n(If the tool namespace is not specified, invoke the function directly as \
`example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n\
to=example_tool_name_1.example_function_name_1\n\n<atem:function_calls>\n\
<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n\
<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n\
</atem:function_calls>\n\nto=example_tool_name_2.example_function_name_2\n\n<atem:function_calls>\n\
<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n\
<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can \
span\n\"multiple\" lines\n</atem:parameter>\n\
<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n\
</atem:function_calls>\n\nTool Use Constraints:\nYou can only invoke one tool call in a single \
message. To invoke multiple tools in parallel, emit them across separate messages in the same \
assistant turn, one per message.";

/// The definitions of `tools` as Muse Glimmer's template lists functions (the
/// API has no namespaces).
fn atem_tools(text: &mut String, tools: &[Json]) {
    let json = |value: String| Json::String(value).python();
    let escape = crate::client::glimmer_text;
    text.push_str(ATEM_HEAD);
    for tool in tools {
        let function = tool.get("function").unwrap_or(tool);
        let name = function.get("name").map(plain).unwrap_or_default();
        let mut description = function
            .get("description")
            .and_then(Json::as_str)
            .unwrap_or_default()
            .to_string();
        let deferred = function.get("defer_loading") == Some(&Json::Bool(true));
        if deferred {
            description.push_str(" [deferred: use tool_search to load full schema]");
        }
        text.push_str(&format!(
            "\n{{\"name\": {}, \"description\": {}, ",
            escape(&json(name)),
            escape(&json(description))
        ));
        if deferred {
            text.push_str("\"defer_loading\": true}");
            continue;
        }
        let parameters = match function.get("parameters") {
            Some(Json::Object(fields)) if !fields.is_empty() => {
                let mut fields = fields.clone();
                if fields.iter().all(|(k, _)| k != "additionalProperties") {
                    fields.push(("additionalProperties".into(), Json::Bool(false)));
                }
                Json::Object(fields)
            }
            _ => Json::Object(vec![
                ("type".into(), Json::String("object".into())),
                ("properties".into(), Json::Object(Vec::new())),
                ("additionalProperties".into(), Json::Bool(false)),
            ]),
        };
        text.push_str(&format!(
            "\"parameters\": {}}}",
            escape(&parameters.python())
        ));
    }
    text.push_str(ATEM_RULES);
}

/// One call as the block of its message.
fn atem_call(call: &Call) -> String {
    let mut text = format!(
        "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
        atem_attribute(&call.name)
    );
    for (key, value) in call.fields() {
        text.push_str(&format!(
            "<atem:parameter name=\"{}\">{}</atem:parameter>\n",
            atem_attribute(&key),
            crate::client::glimmer_text(&argument(&value))
        ));
    }
    text.push_str("</atem:invoke>\n</atem:function_calls>");
    text
}

/// `said` as Muse Glimmer's template takes it: the system block with the tools,
/// a message per call addressed to its tool (the text before them in
/// `commentary`) and a message of the tool per result. The roles name the
/// recipient or the tool, which `client` writes in the header.
fn atem_written(tools: &[Json], said: Vec<Said>) -> Vec<Message> {
    let mut out = Vec::with_capacity(said.len() + 1);
    let mut said = said.into_iter().peekable();
    if let Some(first) = tools.first() {
        let instructions = said
            .next_if(|s| matches!(s.message.role.as_str(), "system" | "developer"))
            .map(|s| s.message.content)
            .unwrap_or_default();
        let first = (first.get("function").unwrap_or(first).get("name"))
            .map(plain)
            .unwrap_or_default();
        let definitions = tools_text(Dialect::Atem, tools);
        let system = crate::client::glimmer_system(&instructions, Some((&definitions, &first)));
        out.push(message(crate::client::GLIMMER_SYSTEM_ROLE, system));
    }
    for Said {
        message: m,
        calls,
        tool,
    } in said
    {
        if m.role == "assistant" && !calls.is_empty() {
            if !m.content.is_empty() {
                let text = crate::client::glimmer_text(&m.content);
                out.push(message("assistant to=commentary", text));
            }
            for call in &calls {
                let role = format!("assistant to={}", atem_header(&call.name));
                out.push(message(&role, atem_call(call)));
            }
        } else if m.role == "tool" {
            let name = tool.unwrap_or_else(|| "tool".into());
            let content = format!(
                "<tool_output name=\"{}\">\n{}\n</tool_output>",
                atem_attribute(&name),
                crate::client::glimmer_text(&m.content)
            );
            out.push(message(&format!("tool {}", atem_header(&name)), content));
        } else {
            out.push(m);
        }
    }
    out
}

/// `<atem:function_calls>` with its `<atem:invoke name="…">`, each with a
/// `<atem:parameter name="key">value</atem:parameter>` per argument.
fn atem_block<'a>(tools: &[Json], text: &'a str) -> Option<(Vec<Call>, &'a str)> {
    let mut rest = after(text, "<atem:function_calls>")?;
    let mut calls = Vec::new();
    while let Some(invoke) = after(rest, "<atem:invoke name=\"") {
        let (name, mut inside) = until(invoke, "\">")?;
        let mut fields = Vec::new();
        while let Some(parameter) = after(inside, "<atem:parameter name=\"") {
            let (key, parameter) = until(parameter, "\">")?;
            // Its template does not strip the value.
            let (raw, next) = until(parameter, "</atem:parameter>")?;
            fields.push((key.to_string(), value(tools, name, key, raw)));
            inside = next;
        }
        rest = after(inside, "</atem:invoke>")?;
        calls.push(Call {
            name: name.to_string(),
            arguments: Json::Object(fields).compact(),
        });
    }
    if calls.is_empty() {
        return None;
    }
    // A block cut before its closing tag reads all the same at the end.
    match after(rest, "</atem:function_calls>") {
        Some(next) => Some((calls, next)),
        None if rest.trim().is_empty() => Some((calls, "")),
        None => None,
    }
}

/// `text` after `prefix` and any space before it.
fn after<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    text.trim_start().strip_prefix(prefix)
}

/// `text` up to `end`, and what follows `end`.
fn until<'a>(text: &'a str, end: &str) -> Option<(&'a str, &'a str)> {
    let at = text.find(end)?;
    Some((&text[..at], &text[at + end.len()..]))
}

/// `<tool_call>{"name": …, "arguments": {…}}</tool_call>`.
fn hermes_call(text: &str) -> Option<(Call, &str)> {
    let body = after(text, "<tool_call>")?;
    // A call cut before its closing tag reads all the same if its JSON is whole.
    let (inside, rest) = until(body, "</tool_call>").unwrap_or((body, ""));
    let json = Json::parse(inside.trim())?;
    let name = json.get("name")?.as_str()?.to_string();
    let arguments = match json.get("arguments") {
        None | Some(Json::Null) => "{}".into(),
        Some(Json::String(text)) => text.clone(),
        Some(object @ Json::Object(_)) => object.compact(),
        Some(_) => return None,
    };
    Some((Call { name, arguments }, rest))
}

/// `[<tool_call>]<function=name><parameter=key>\nvalue\n</parameter>…</function>[</tool_call>]`.
fn xml_call_in<'a>(tools: &[Json], text: &'a str) -> Option<(Call, &'a str)> {
    let wrapped = after(text, "<tool_call>");
    let (name, mut rest) = until(after(wrapped.unwrap_or(text), "<function=")?, ">")?;
    let name = name.trim();
    let mut fields = Vec::new();
    loop {
        if let Some(inside) = after(rest, "</function>") {
            rest = inside;
            break;
        }
        let (key, inside) = until(after(rest, "<parameter=")?, ">")?;
        let (raw, next) = until(inside, "</parameter>")?;
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        let key = key.trim();
        fields.push((key.to_string(), value(tools, name, key, raw)));
        rest = next;
    }
    if wrapped.is_some() {
        rest = match after(rest, "</tool_call>") {
            Some(next) => next,
            // A call cut before its closing tag reads all the same at the end.
            None if rest.trim().is_empty() => rest,
            None => return None,
        };
    }
    let arguments = Json::Object(fields).compact();
    let name = name.to_string();
    Some((Call { name, arguments }, rest))
}

/// `<tool_call>name<arg_key>key</arg_key><arg_value>value</arg_value>…</tool_call>`.
fn glm_call<'a>(tools: &[Json], text: &'a str) -> Option<(Call, &'a str)> {
    let (inside, rest) = until(after(text, "<tool_call>")?, "</tool_call>")?;
    let (name, mut args) = until(inside, "<arg_key>")
        .map(|(name, args)| (name, Some(args)))
        .unwrap_or((inside, None));
    let name = name.trim();
    if name.is_empty() || name.contains('<') {
        return None;
    }
    let mut fields = Vec::new();
    while let Some(text) = args {
        let (key, text) = until(text, "</arg_key>")?;
        let (raw, text) = until(after(text, "<arg_value>")?, "</arg_value>")?;
        let key = key.trim();
        fields.push((key.to_string(), value(tools, name, key, raw)));
        args = match after(text, "<arg_key>") {
            Some(next) => Some(next),
            None if text.trim().is_empty() => None,
            None => return None,
        };
    }
    let arguments = Json::Object(fields).compact();
    Some((
        Call {
            name: name.to_string(),
            arguments,
        },
        rest,
    ))
}

/// `<function name="f"><param name="key">value</param>…</function>`. A call
/// with no `</function>` is not read, as the publisher's parsers do.
fn minicpm_call_in<'a>(tools: &[Json], text: &'a str) -> Option<(Call, &'a str)> {
    let (name, mut rest) = named(after(text, "<function")?)?;
    let mut fields = Vec::new();
    loop {
        if let Some(next) = after(rest, "</function>") {
            rest = next;
            break;
        }
        let (key, inside) = named(after(rest, "<param")?)?;
        let (raw, next) = minicpm_value(inside)?;
        fields.push((key.to_string(), value(tools, name, key, raw)));
        rest = next;
    }
    let arguments = Json::Object(fields).compact();
    let name = name.to_string();
    Some((Call { name, arguments }, rest))
}

/// The `name="…">` that follows `<function` or `<param`, and what comes after.
fn named(text: &str) -> Option<(&str, &str)> {
    let text = after(text, "name=")?;
    let quote = text.chars().next().filter(|c| matches!(c, '"' | '\''))?;
    let (name, rest) = text[1..].split_once(quote)?;
    let name = name.trim();
    (!name.is_empty()).then_some((name, after(rest, ">")?))
}

/// The value of a `<param>` and what follows its closing tag. A CDATA block is
/// taken as it is, and ends at the `]]>` that the tag follows: neither a
/// `</param>` nor a `]]>` inside it cuts it. Outside one, the space around the
/// value is left out, as the publisher's parsers do.
fn minicpm_value(text: &str) -> Option<(&str, &str)> {
    if let Some(block) = after(text, "<![CDATA[") {
        return (block.match_indices("]]>")).find_map(|(at, end)| {
            Some((&block[..at], after(&block[at + end.len()..], "</param>")?))
        });
    }
    let (raw, next) = until(text, "</param>")?;
    Some((raw.trim(), next))
}

/// The value of argument `key` of `function`, written `raw` in a call: a text
/// if its schema says so, else the JSON it reads as (a text if none).
fn value(tools: &[Json], function: &str, key: &str, raw: &str) -> Json {
    let text = || Json::String(raw.to_string());
    let kind = (tools.iter())
        .map(|tool| tool.get("function").unwrap_or(tool))
        .find(|f| f.get("name").and_then(Json::as_str) == Some(function))
        .and_then(|f| {
            f.get("parameters")?
                .get("properties")?
                .get(key)?
                .get("type")
        })
        .and_then(Json::as_str);
    if kind == Some("string") {
        return text();
    }
    Json::parse(raw.trim()).unwrap_or_else(text)
}

/// Watches an answer's text as it streams: passes on the text until a call
/// opens, and keeps the rest, to read its calls at the end. No markup of a
/// call ever goes out as text. With no dialect known it holds everything.
pub struct Watch {
    dialect: Option<Dialect>,
    /// Text held back: it may be the start of a call's opening.
    held: String,
    /// Everything from the opening of the first call.
    call: Option<String>,
    /// The call the request forces: the answer is all a call, read after its
    /// prefill, so none of it goes out as text.
    forced: Option<Forced>,
}

impl Watch {
    pub fn new(dialect: Option<Dialect>, forced: Option<Forced>) -> Self {
        Self {
            dialect,
            held: String::new(),
            call: None,
            forced,
        }
    }

    /// Goes on in `dialect`, that of the model answering now (the answer may
    /// have moved to another): what it holds is watched again in it. The part
    /// of that to pass on now.
    pub fn follow(&mut self, dialect: Option<Dialect>) -> String {
        if dialect == self.dialect {
            return String::new();
        }
        let mut pending = std::mem::take(&mut self.held);
        pending.push_str(&self.call.take().unwrap_or_default());
        self.dialect = dialect;
        self.text(&pending)
    }

    /// Whether the answer follows a forced call's prefill. A dialect with no
    /// prefill for it (Atem's "any call") leaves the answer to the model.
    fn forcing(&self) -> bool {
        self.forced.as_ref().is_some_and(|forced| {
            (self.dialect).is_none_or(|dialect| !prefill(dialect, forced).is_empty())
        })
    }

    /// The part of `text`, the answer's next piece, to pass on now.
    pub fn text(&mut self, text: &str) -> String {
        if self.forcing() {
            self.held.push_str(text);
            return String::new();
        }
        if let Some(call) = &mut self.call {
            call.push_str(text);
            return String::new();
        }
        self.held.push_str(text);
        let Some(dialect) = self.dialect else {
            return String::new();
        };
        if let Some(at) = opening(dialect, &self.held) {
            self.call = Some(self.held.split_off(at));
            return std::mem::take(&mut self.held);
        }
        let keep = (openers(dialect).iter())
            .filter_map(|opener| {
                (1..opener.len())
                    .rev()
                    .find(|&n| self.held.as_bytes().ends_with(&opener.as_bytes()[..n]))
            })
            .max()
            .unwrap_or(0);
        // The openers are ASCII: what they start with starts a character.
        let tail = self.held.split_off(self.held.len() - keep);
        std::mem::replace(&mut self.held, tail)
    }

    /// At the end of the answer: the text still to pass on, and its calls.
    pub fn end(self, tools: &[Json]) -> Parsed {
        if let (true, Some(dialect)) = (self.forcing(), self.dialect) {
            return read_forced(dialect, tools, self.forced.as_ref(), &self.held);
        }
        // A call opens only in a dialect.
        let (Some(call), Some(dialect)) = (self.call, self.dialect) else {
            return Parsed {
                content: (!self.held.is_empty()).then_some(self.held),
                calls: Vec::new(),
            };
        };
        let parsed = read(dialect, tools, &call);
        if parsed.calls.is_empty() {
            // Not a call after all: its text goes as it was.
            return Parsed {
                content: Some(call),
                calls: Vec::new(),
            };
        }
        parsed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(role: &str, content: &str) -> Said {
        Said {
            message: message(role, content.into()),
            calls: Vec::new(),
            tool: None,
        }
    }

    fn weather() -> Json {
        Json::parse(
            r#"{"type": "function", "function": {"name": "get_weather", "description": "The weather.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                "days": {"type": "integer"}}, "required": ["city"]}}}"#,
        )
        .unwrap()
    }

    fn call(name: &str, arguments: &str) -> Call {
        Call {
            name: name.into(),
            arguments: arguments.into(),
        }
    }

    /// A user question, a call, its result and the user's next turn.
    fn history() -> Vec<Said> {
        vec![
            said("system", "Be brief."),
            said("user", "Weather in Paris?"),
            Said {
                message: message("assistant", "Let me check.".into()),
                calls: vec![call("get_weather", r#"{"city":"Paris","days":2}"#)],
                tool: None,
            },
            said("tool", "sunny"),
            said("tool", "warm"),
        ]
    }

    fn contents(messages: &[Message]) -> Vec<(String, String)> {
        (messages.iter())
            .map(|m| (m.role.clone(), m.content.clone()))
            .collect()
    }

    #[test]
    fn json_keeps_the_order_of_keys_and_writes_as_python_does() {
        let json = Json::parse(r#"{"b": 1, "a": [true, null, "é\n"], "c": {"x": 1.5}}"#).unwrap();
        assert_eq!(
            json.python(),
            r#"{"b": 1, "a": [true, null, "é\n"], "c": {"x": 1.5}}"#
        );
        assert_eq!(
            json.compact(),
            r#"{"b":1,"a":[true,null,"é\n"],"c":{"x":1.5}}"#
        );
    }

    #[test]
    fn a_call_from_openai_takes_text_or_object_arguments() {
        let text = Json::parse(r#"{"id": "x", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}"#).unwrap();
        assert_eq!(Call::from_openai(&text), Some(call("f", r#"{"a": 1}"#)));
        let object = Json::parse(r#"{"function": {"name": "f", "arguments": {"a": 1}}}"#).unwrap();
        assert_eq!(Call::from_openai(&object), Some(call("f", r#"{"a":1}"#)));
        let empty = Json::parse(r#"{"function": {"name": "f", "arguments": ""}}"#).unwrap();
        assert_eq!(Call::from_openai(&empty), Some(call("f", "{}")));
        let none = Json::parse(r#"{"function": {"name": "f"}}"#).unwrap();
        assert_eq!(Call::from_openai(&none), Some(call("f", "{}")));
        assert_eq!(Call::from_openai(&Json::parse("{}").unwrap()), None);
    }

    const ATEM_CALL: &str = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
        <atem:parameter name=\"city\">Paris</atem:parameter>\n\
        <atem:parameter name=\"days\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

    #[test]
    fn atem_lists_the_tools_as_the_template() {
        let bare = Json::parse(r#"{"name": "f"}"#).unwrap();
        let later = Json::parse(
            r#"{"name": "later", "description": "A <|eot|> one.", "defer_loading": true}"#,
        )
        .unwrap();
        let text = tools_text(Dialect::Atem, &[weather(), bare, later]);
        assert!(text.starts_with("In this environment you have access"));
        let listed = "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas\n\
            {\"name\": \"get_weather\", \"description\": \"The weather.\", \"parameters\": \
            {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}, \"days\": \
            {\"type\": \"integer\"}}, \"required\": [\"city\"], \"additionalProperties\": false}}\n\
            {\"name\": \"f\", \"description\": \"\", \"parameters\": {\"type\": \"object\", \
            \"properties\": {}, \"additionalProperties\": false}}\n\
            {\"name\": \"later\", \"description\": \"A < |eot|> one. [deferred: use tool_search to \
            load full schema]\", \"defer_loading\": true}\n\nHere are examples";
        assert!(text.contains(listed), "{text}");
        assert!(text.ends_with("one per message."));
    }

    #[test]
    fn atem_writes_commentary_calls_and_results_as_messages() {
        let mut said = history();
        said[3].tool = Some("get_weather".into());
        said[4].tool = Some("get_weather".into());
        let written = written(Dialect::Atem, &[weather()], said);
        assert!(written[0].content.starts_with("You are an open source"));
        assert!(
            written[0]
                .content
                .contains("\n\nBe brief.\n\nIn this environment")
        );
        let output =
            |text: &str| format!("<tool_output name=\"get_weather\">\n{text}\n</tool_output>");
        assert_eq!(
            contents(&written[1..]),
            [
                ("user".into(), "Weather in Paris?".into()),
                ("assistant to=commentary".into(), "Let me check.".into()),
                ("assistant to=get_weather".into(), ATEM_CALL.into()),
                ("tool get_weather".into(), output("sunny")),
                ("tool get_weather".into(), output("warm")),
            ]
        );
    }

    #[test]
    fn atem_reads_one_call_and_types_its_arguments() {
        let text = format!("I will check.\n\n{ATEM_CALL}");
        let parsed = read(Dialect::Atem, &[weather()], &text);
        assert_eq!(parsed.content.as_deref(), Some("I will check."));
        assert_eq!(
            parsed.calls,
            [call("get_weather", r#"{"city":"Paris","days":2}"#)]
        );
        // One cut short stays text.
        let cut = &text[..text.len() - 40];
        assert!(read(Dialect::Atem, &[weather()], cut).calls.is_empty());
    }

    #[test]
    fn atem_reads_parallel_calls() {
        let text = format!("{ATEM_CALL}\n\n{ATEM_CALL}");
        let parsed = read(Dialect::Atem, &[weather()], &text);
        assert_eq!((parsed.calls.len(), parsed.content), (2, None));
        // Two invocations in one block read too.
        let both = "<atem:function_calls>\n<atem:invoke name=\"a\">\n</atem:invoke>\n\
                    <atem:invoke name=\"b\">\n</atem:invoke>\n</atem:function_calls>";
        assert_eq!(
            read(Dialect::Atem, &[], both).calls,
            [call("a", "{}"), call("b", "{}")]
        );
    }

    #[test]
    fn the_watch_holds_back_an_atem_call() {
        // "Any call" opens nothing for Atem: its answer streams as it comes.
        let mut any = Watch::new(Some(Dialect::Atem), Some(Forced::Any));
        assert_eq!(any.text("Sure. "), "Sure. ");
        let mut moved = Watch::new(Some(Dialect::Hermes), Some(Forced::Any));
        assert_eq!(moved.text("Sure. "), "");
        assert_eq!(moved.follow(Some(Dialect::Atem)), "Sure. ");
        let mut watch = Watch::new(Some(Dialect::Atem), None);
        let mut shown = String::new();
        let text = format!("Ok. <b>\n\n{ATEM_CALL}");
        for c in text.chars() {
            shown.push_str(&watch.text(&c.to_string()));
        }
        assert_eq!(shown, "Ok. <b>\n\n");
        assert_eq!(watch.end(&[weather()]).calls.len(), 1);
    }

    #[test]
    fn a_forced_atem_answer_is_read_after_its_prefill() {
        let forced = Forced::Function("get_weather".into());
        assert_eq!(
            prefill(Dialect::Atem, &forced),
            "get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
        );
        assert_eq!(prefill(Dialect::Atem, &Forced::Any), "");
        let answer = "<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n\
                      </atem:function_calls>";
        let parsed = read_forced(Dialect::Atem, &[weather()], Some(&forced), answer);
        assert_eq!(parsed.content, None);
        assert_eq!(parsed.calls, [call("get_weather", r#"{"city":"Paris"}"#)]);
    }

    #[test]
    fn every_catalogue_model_has_a_dialect_or_is_refused_by_name() {
        use clap::ValueEnum;
        for &model in ModelId::value_variants() {
            if dialect(model).is_none() {
                assert!(unsupported(model).contains(&model.to_string()));
            }
        }
        assert_eq!(dialect(ModelId::Qwen3_4b), Some(Dialect::Hermes));
        assert_eq!(dialect(ModelId::Qwen35_9b), Some(Dialect::QwenXml));
        assert_eq!(dialect(ModelId::MuseGlimmer15_30b), Some(Dialect::Atem));
        assert_eq!(dialect(ModelId::GptOss20b), None);
    }

    /// Qwen3's template: the tools after the system text, the calls as JSON
    /// and the results in one user turn.
    #[test]
    fn hermes_writes_tools_calls_and_results_as_qwen3s_template() {
        let written = written(Dialect::Hermes, &[weather()], history());
        let system = format!(
            "Be brief.\n\n{TOOLS_HEAD}\n{}\n</tools>\n\nFor each function call, return a json \
             object with function name and arguments within <tool_call></tool_call> XML tags:\n\
             <tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>",
            weather().python()
        );
        assert!(system.contains(r#"{"type": "function", "function": {"name": "get_weather""#));
        assert_eq!(
            contents(&written),
            [
                ("system".into(), system),
                ("user".into(), "Weather in Paris?".into()),
                (
                    "assistant".into(),
                    "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": \
                     {\"city\":\"Paris\",\"days\":2}}\n</tool_call>"
                        .into()
                ),
                (
                    "user".into(),
                    "<tool_response>\nsunny\n</tool_response>\n<tool_response>\nwarm\n</tool_response>"
                        .into()
                ),
            ]
        );
    }

    #[test]
    fn without_tools_or_a_system_message_nothing_is_added() {
        let plain = written(Dialect::Hermes, &[], vec![said("user", "Hi")]);
        assert_eq!(contents(&plain), [("user".into(), "Hi".into())]);
        let alone = written(Dialect::Hermes, &[weather()], vec![said("user", "Hi")]);
        assert_eq!(alone[0].role, "system");
        assert!(alone[0].content.starts_with("# Tools\n\n"));
        assert_eq!(alone.len(), 2);
    }

    /// Qwen3.5's template: the tools first, the system text after; a call as
    /// `<function=…>` after a blank line; arguments that are not texts as JSON.
    #[test]
    fn qwen_xml_writes_tools_calls_and_results_as_qwen35s_template() {
        let written = written(Dialect::QwenXml, &[weather()], history());
        assert_eq!(
            written[0].content,
            format!(
                "# Tools\n\nYou have access to the following functions:\n\n<tools>\n{}\n</tools>{QWEN_XML_RULES}\n\nBe brief.",
                weather().python()
            )
        );
        assert_eq!(
            written[2].content,
            "Let me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n\
             </parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>"
        );
        assert_eq!(written[3].role, "user");
        assert_eq!(
            written[3].content,
            "<tool_response>\nsunny\n</tool_response>\n<tool_response>\nwarm\n</tool_response>"
        );
    }

    #[test]
    fn two_xml_calls_go_one_per_line() {
        let calls = [call("a", "{}"), call("b", r#"{"x": [1, 2]}"#)];
        assert_eq!(
            with_calls(Dialect::QwenXml, "", &calls),
            "<tool_call>\n<function=a>\n</function>\n</tool_call>\n<tool_call>\n<function=b>\n\
             <parameter=x>\n[1, 2]\n</parameter>\n</function>\n</tool_call>"
        );
        assert_eq!(
            with_calls(Dialect::Qwen4, "Ok.", &calls[..1]),
            "Ok.<tool_call>\n<function=a>\n</function>\n</tool_call>"
        );
        assert_eq!(
            with_calls(Dialect::Lightning, "Ok.", &calls[..1]),
            "Ok.\n<tool_call>\n<function=a>\n</function>\n</tool_call>\n"
        );
    }

    /// Nemotron 3.5 Lightning's template lists each function in XML, after the system text.
    #[test]
    fn lightning_lists_the_tools_in_xml_after_the_system_text() {
        let written = written(Dialect::Lightning, &[weather()], history());
        assert_eq!(
            written[0].content,
            format!(
                "Be brief.\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n\
                 <function>\n<name>get_weather</name>\n<description>The weather.</description>\n\
                 <parameters>\n<parameter>\n<name>city</name>\n<type>string</type>\n</parameter>\n\
                 <parameter>\n<name>days</name>\n<type>integer</type>\n</parameter>\n\
                 <required>[\"city\"]</required>\n</parameters>\n</function>\n</tools>{QWEN_XML_RULES}"
            )
        );
    }

    /// Nemotron Cascade 3: Lightning's tools and calls, the results of a run
    /// together in one `tool` turn.
    #[test]
    fn cascade_writes_results_in_a_tool_turn() {
        let cascade = written(Dialect::Cascade, &[weather()], history());
        let lightning = written(Dialect::Lightning, &[weather()], history());
        assert_eq!(contents(&cascade[..3]), contents(&lightning[..3]));
        assert_eq!(
            contents(&cascade[3..]),
            [(
                "tool".into(),
                "<tool_response>\nsunny\n</tool_response>\n<tool_response>\nwarm\n</tool_response>"
                    .into()
            )]
        );
    }

    /// Qwen4's tools go in a system turn of their own, and each result in a `tool` turn.
    #[test]
    fn qwen4_lists_tools_apart_and_keeps_each_result_in_a_tool_turn() {
        let bare = Json::parse(r#"{"name": "f", "parameters": {}}"#).unwrap();
        let written = written(Dialect::Qwen4, &[bare], history());
        assert_eq!(
            written[0].content,
            format!(
                "{TOOLS_HEAD}\n{{\"type\": \"function\", \"function\": {{\"name\": \"f\", \
                 \"parameters\": {{}}}}}}\n</tools>\n\nIf you choose to call a function, use exactly \
                 this format:\n<tool_call>\n<function={{function-name}}>\n<parameter={{parameter-name}}>\n\
                 {{parameter-value}}\n</parameter>\n</function>\n</tool_call>"
            )
        );
        assert_eq!(written[1].content, "Be brief.");
        let roles: Vec<&str> = written.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(
            roles,
            ["system", "system", "user", "assistant", "tool", "tool"]
        );
    }

    /// GLM's template: the tools in a system turn of their own, one per line;
    /// calls with `<arg_key>`; the results after one `<|observation|>`.
    #[test]
    fn glm_writes_tools_calls_and_results_as_its_template() {
        let written = written(Dialect::Glm, &[weather()], history());
        assert_eq!(
            written[0].content,
            format!("{TOOLS_HEAD}\n{}\n{GLM_FORMAT}", weather().python())
        );
        assert_eq!(written[1].content, "Be brief.");
        assert_eq!(
            written[3].content,
            "Let me check.<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>\
             <arg_key>days</arg_key><arg_value>2</arg_value></tool_call>"
        );
        assert_eq!(
            contents(&written[4..]),
            [(
                "tool".into(),
                "<tool_response>sunny</tool_response><tool_response>warm</tool_response>".into()
            )]
        );
        // GLM-5.3 lists only the function, and leaves out what it defers.
        let deferred = Json::parse(
            r#"{"type": "function", "function": {"name": "later", "defer_loading": true}}"#,
        )
        .unwrap();
        let glm53 = written_tools(Dialect::Glm53, &[weather(), deferred]);
        assert!(glm53.contains("<tools>\n{\"name\": \"get_weather\", \"description\""));
        assert!(!glm53.contains("later"), "{glm53}");
    }

    fn written_tools(dialect: Dialect, tools: &[Json]) -> String {
        written(dialect, tools, vec![said("user", "Hi")])[0]
            .content
            .clone()
    }

    #[test]
    fn hermes_reads_one_call_and_the_text_before_it() {
        let text = "I will check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        assert_eq!(
            read(Dialect::Hermes, &[], text),
            Parsed {
                content: Some("I will check.".into()),
                calls: vec![call("get_weather", r#"{"city":"Paris"}"#)],
            }
        );
    }

    #[test]
    fn hermes_reads_several_calls() {
        let text = "<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>\n\
                    <tool_call>\n{\"name\": \"b\", \"arguments\": {\"x\": [1]}}\n</tool_call>";
        let parsed = read(Dialect::Hermes, &[], text);
        assert_eq!(parsed.content, None);
        assert_eq!(parsed.calls, [call("a", "{}"), call("b", r#"{"x":[1]}"#)]);
    }

    #[test]
    fn a_malformed_call_leaves_the_text_as_it_is() {
        for text in [
            "<tool_call>\n{\"name\": \"a\", \"arguments\": {\n</tool_call>",
            "<tool_call>\n{\"arguments\": {}}\n</tool_call>",
            "Sure <tool_call>\n{\"name\": \"a\", \"arguments\": {",
        ] {
            assert_eq!(
                read(Dialect::Hermes, &[], text),
                Parsed {
                    content: Some(text.trim().into()),
                    calls: Vec::new()
                },
                "{text}"
            );
        }
        assert_eq!(read(Dialect::Hermes, &[], "  "), Parsed::default());
    }

    #[test]
    fn xml_reads_calls_typing_arguments_by_their_schema() {
        let text = "Checking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n123\n</parameter>\n\
                    <parameter=days>\n2\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n\
                    <function=other>\n<parameter=note>\ntwo\nlines\n</parameter>\n</function>\n</tool_call>";
        for dialect in [Dialect::QwenXml, Dialect::Cascade] {
            let parsed = read(dialect, &[weather()], text);
            assert_eq!(parsed.content.as_deref(), Some("Checking."));
            assert_eq!(
                parsed.calls,
                [
                    call("get_weather", r#"{"city":"123","days":2}"#),
                    call("other", r#"{"note":"two\nlines"}"#),
                ]
            );
        }
    }

    /// Qwen4 and Raon drop `<tool_call>` when decoding: a bare `<function=…>` is a call.
    #[test]
    fn xml_reads_a_call_without_its_tool_call_tags() {
        let text = "\n<function=f>\n<parameter=a>\n[1, 2]\n</parameter>\n</function>\n";
        let parsed = read(Dialect::Qwen4, &[], text);
        assert_eq!(parsed.calls, [call("f", r#"{"a":[1,2]}"#)]);
        assert_eq!(parsed.content, None);
        let broken = "<function=f>\n<parameter=a>\n1\n</function>";
        assert!(read(Dialect::Qwen4, &[], broken).calls.is_empty());
    }

    #[test]
    fn glm_reads_calls_with_arg_keys() {
        let text = "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n\
                    <arg_key>days</arg_key><arg_value>3</arg_value>\n</tool_call><tool_call>now</tool_call>";
        let parsed = read(Dialect::Glm, &[weather()], text);
        assert_eq!(
            parsed.calls,
            [
                call("get_weather", r#"{"city":"Paris","days":3}"#),
                call("now", "{}")
            ]
        );
        let broken = "<tool_call>f<arg_key>a</arg_key>1</tool_call>";
        assert!(read(Dialect::Glm, &[], broken).calls.is_empty());
    }

    /// Fed in pieces that split the opening tag, the watch passes on the text
    /// before the call and never the call's markup.
    #[test]
    fn the_watch_holds_back_a_call_split_across_pieces() {
        let mut watch = Watch::new(Some(Dialect::Hermes), None);
        let pieces = [
            "Let me ",
            "check. <to",
            "ol",
            "_call>\n{\"name\": \"f\", ",
            "\"arguments\": {}}\n</tool_call>",
        ];
        let said: String = pieces.iter().map(|p| watch.text(p)).collect();
        assert_eq!(said, "Let me check. ");
        let end = watch.end(&[]);
        assert_eq!(end.calls, [call("f", "{}")]);
        assert_eq!(end.content, None);
    }

    #[test]
    fn the_watch_lets_out_text_that_only_looked_like_a_call() {
        let mut watch = Watch::new(Some(Dialect::Hermes), None);
        assert_eq!(watch.text("a <to"), "a ");
        assert_eq!(watch.text("y> b <"), "<toy> b ");
        let end = watch.end(&[]);
        assert_eq!(end.content.as_deref(), Some("<"));
        let mut broken = Watch::new(Some(Dialect::Hermes), None);
        assert_eq!(broken.text("x <tool_call>{oops"), "x ");
        assert_eq!(broken.end(&[]).content.as_deref(), Some("<tool_call>{oops"));
    }

    /// Calls with text between them: every call is read, and the text between
    /// them goes as text, without any call's markup.
    const APART: &str = "Busco el clima. <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {}}\n\
                         </tool_call>\nY las noticias: <tool_call>\n{\"name\": \"get_news\", \
                         \"arguments\": {}}\n</tool_call>";

    #[test]
    fn calls_with_text_between_them_are_all_read() {
        let parsed = read(Dialect::Hermes, &[], APART);
        assert_eq!(
            parsed.calls,
            [call("get_weather", "{}"), call("get_news", "{}")]
        );
        assert_eq!(
            parsed.content.as_deref(),
            Some("Busco el clima.\n\nY las noticias:")
        );
        // A malformed call after them still leaves the whole text as text.
        let broken = format!("{APART} Y <tool_call>{{oops</tool_call>");
        let parsed = read(Dialect::Hermes, &[], &broken);
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.content.as_deref(), Some(broken.as_str()));
    }

    #[test]
    fn the_watch_reads_calls_with_text_between_them() {
        let mut watch = Watch::new(Some(Dialect::Hermes), None);
        let said: String = (APART.as_bytes().chunks(7))
            .map(|piece| watch.text(std::str::from_utf8(piece).unwrap()))
            .collect();
        assert_eq!(said, "Busco el clima. ");
        let end = watch.end(&[]);
        assert_eq!(
            end.calls,
            [call("get_weather", "{}"), call("get_news", "{}")]
        );
        assert_eq!(end.content.as_deref(), Some("Y las noticias:"));
    }

    /// The answer moved to another family: what the watch held is watched in
    /// the new one; with none known yet it holds everything.
    #[test]
    fn the_watch_follows_the_model_answering() {
        let mut watch = Watch::new(None, None);
        assert_eq!(watch.text("Ok. <tool_call>\n{\"name\": \"f\", "), "");
        assert_eq!(watch.follow(Some(Dialect::Hermes)), "Ok. ");
        assert_eq!(watch.text("\"arguments\": {}}\n</tool_call>"), "");
        let end = watch.end(&[]);
        assert_eq!(end.calls, [call("f", "{}")]);
        assert_eq!(end.content, None);

        // From GLM to Qwen3.5: a held GLM-looking call is read as Qwen3.5's.
        let mut watch = Watch::new(Some(Dialect::Glm), None);
        assert_eq!(watch.text("Hi <function=f>\n"), "Hi <function=f>\n");
        let mut moved = Watch::new(Some(Dialect::Glm), None);
        assert_eq!(moved.text("Hi <tool_call>"), "Hi ");
        assert_eq!(moved.follow(Some(Dialect::QwenXml)), "");
        moved.text("\n<function=f>\n</function>\n</tool_call>");
        assert_eq!(moved.end(&[]).calls, [call("f", "{}")]);

        // To a family with no format: everything goes as text at the end.
        let mut lost = Watch::new(Some(Dialect::Hermes), None);
        assert_eq!(lost.text("a <tool_call>b"), "a ");
        assert_eq!(lost.follow(None), "");
        let end = lost.end(&[]);
        assert_eq!(end.content.as_deref(), Some("<tool_call>b"));
        assert!(end.calls.is_empty());
    }

    #[test]
    fn openai_calls_carry_an_index_an_id_and_the_function() {
        let written = [call("a", "{}"), call("b", r#"{"x":1}"#)];
        let calls = openai(&Cleared::unjudged(&written));
        assert_eq!(calls[1]["index"], 1);
        assert_eq!(calls[1]["type"], "function");
        assert_eq!(calls[1]["function"]["name"], "b");
        assert_eq!(calls[1]["function"]["arguments"], r#"{"x":1}"#);
        let id = calls[0]["id"].as_str().unwrap();
        assert!(id.starts_with("call_") && id.len() == 21, "{id}");
        assert_ne!(calls[0]["id"], calls[1]["id"]);
    }

    const DIALECTS: [Dialect; 8] = [
        Dialect::Hermes,
        Dialect::QwenXml,
        Dialect::Lightning,
        Dialect::Cascade,
        Dialect::Qwen4,
        Dialect::Glm,
        Dialect::Glm53,
        Dialect::MiniCpm,
    ];

    fn named() -> Forced {
        Forced::Function("get_weather".into())
    }

    #[test]
    fn the_prefill_opens_a_call_as_each_dialect_writes_it() {
        assert_eq!(prefill(Dialect::Hermes, &Forced::Any), "<tool_call>\n");
        assert_eq!(
            prefill(Dialect::Hermes, &named()),
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "
        );
        for xml in [
            Dialect::QwenXml,
            Dialect::Lightning,
            Dialect::Cascade,
            Dialect::Qwen4,
        ] {
            assert_eq!(prefill(xml, &Forced::Any), "<tool_call>\n<function=");
            assert_eq!(
                prefill(xml, &named()),
                "<tool_call>\n<function=get_weather>\n"
            );
        }
        for glm in [Dialect::Glm, Dialect::Glm53] {
            assert_eq!(prefill(glm, &Forced::Any), "<tool_call>");
            assert_eq!(prefill(glm, &named()), "<tool_call>get_weather");
        }
        assert_eq!(prefill(Dialect::MiniCpm, &Forced::Any), "<function name=\"");
        assert_eq!(
            prefill(Dialect::MiniCpm, &named()),
            "<function name=\"get_weather\">"
        );
        // The same bytes a call of the history starts with: the next turn reuses the cache.
        let past = [call("get_weather", r#"{"city":"Paris"}"#)];
        for dialect in DIALECTS {
            let written = with_calls(dialect, "", &past);
            for forced in [Forced::Any, named()] {
                assert!(
                    written.starts_with(&prefill(dialect, &forced)),
                    "{dialect:?} {forced:?}"
                );
            }
        }
    }

    /// What the model writes after each prefill reads as the call.
    #[test]
    fn a_forced_answer_is_read_after_its_prefill() {
        let paris = call("get_weather", r#"{"city":"Paris"}"#);
        let tools = [weather()];
        let cases: [(Dialect, Forced, &str); 9] = [
            (
                Dialect::MiniCpm,
                named(),
                "<param name=\"city\">Paris</param></function>",
            ),
            (
                Dialect::Hermes,
                Forced::Any,
                "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
            ),
            (
                Dialect::Hermes,
                named(),
                "{\"city\": \"Paris\"}}\n</tool_call>",
            ),
            (
                Dialect::QwenXml,
                Forced::Any,
                "get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
            ),
            (
                Dialect::Lightning,
                named(),
                "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
            ),
            (
                Dialect::Cascade,
                named(),
                "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
            ),
            // Qwen4's tokenizer drops the closing tag.
            (
                Dialect::Qwen4,
                named(),
                "<parameter=city>\nParis\n</parameter>\n</function>",
            ),
            (
                Dialect::Glm,
                Forced::Any,
                "get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
            ),
            (
                Dialect::Glm53,
                named(),
                "<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
            ),
        ];
        for (dialect, forced, text) in cases {
            let parsed = read_forced(dialect, &tools, Some(&forced), text);
            assert_eq!(
                parsed.calls,
                std::slice::from_ref(&paris),
                "{dialect:?} {forced:?}"
            );
            assert_eq!(parsed.content, None, "{dialect:?} {forced:?}");
        }
        // Not forced: as `read`.
        assert_eq!(
            read_forced(Dialect::Hermes, &tools, None, "Hi"),
            read(Dialect::Hermes, &tools, "Hi")
        );
    }

    #[test]
    fn a_forced_answer_with_a_second_call_gives_both() {
        let text = "{\"name\": \"get_weather\", \"arguments\": {}}\n</tool_call>\n<tool_call>\n\
                    {\"name\": \"get_news\", \"arguments\": {}}\n</tool_call>";
        let parsed = read_forced(Dialect::Hermes, &[], Some(&Forced::Any), text);
        assert_eq!(
            parsed.calls,
            [call("get_weather", "{}"), call("get_news", "{}")]
        );
    }

    /// A coordinator of an earlier version closes the prefilled turn: the model
    /// answers on its own, with its own opening or with plain text.
    #[test]
    fn an_answer_that_ignores_the_prefill_is_read_as_it_is() {
        let whole = "I will check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {}}\n</tool_call>";
        let parsed = read_forced(Dialect::Hermes, &[], Some(&Forced::Any), whole);
        assert_eq!(parsed.calls, [call("get_weather", "{}")]);
        assert_eq!(parsed.content.as_deref(), Some("I will check."));
        let plain = read_forced(Dialect::Hermes, &[], Some(&named()), "It is sunny.");
        assert!(plain.calls.is_empty());
        assert_eq!(plain.content.as_deref(), Some("It is sunny."));
    }

    #[test]
    fn a_hermes_call_cut_before_its_closing_tag_still_reads() {
        let parsed = read(
            Dialect::Hermes,
            &[],
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}",
        );
        assert_eq!(parsed.calls, [call("f", r#"{"a":1}"#)]);
        // Cut inside its JSON: still text.
        let cut = "<tool_call>\n{\"name\": \"f\", \"argu";
        assert!(read(Dialect::Hermes, &[], cut).calls.is_empty());
    }

    #[test]
    fn a_forced_watch_holds_everything_and_reads_it_after_the_prefill() {
        let mut watch = Watch::new(Some(Dialect::Hermes), Some(Forced::Any));
        assert_eq!(watch.text("{\"name\": \"get_weather\", "), "");
        assert_eq!(watch.text("\"arguments\": {}}\n</tool_call>"), "");
        let parsed = watch.end(&[]);
        assert_eq!(parsed.calls, [call("get_weather", "{}")]);

        // The model that answers changed family: read after that family's prefill.
        let mut watch = Watch::new(None, Some(named()));
        assert_eq!(watch.text("<arg_key>city</arg_key>"), "");
        assert_eq!(watch.follow(Some(Dialect::Glm)), "");
        assert_eq!(watch.text("<arg_value>Paris</arg_value></tool_call>"), "");
        assert_eq!(
            watch.end(&[weather()]).calls,
            [call("get_weather", r#"{"city":"Paris"}"#)]
        );

        // No call came after all: its text goes whole at the end.
        let mut watch = Watch::new(Some(Dialect::Hermes), Some(Forced::Any));
        assert_eq!(watch.text("It is sunny."), "");
        let parsed = watch.end(&[]);
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.content.as_deref(), Some("It is sunny."));
    }

    /// The two calls of `minicpm_writes_as_its_template`'s history.
    const MINICPM_CALL: &str = "<function name=\"get_weather\"><param name=\"city\">Paris</param>\
        <param name=\"days\">2</param></function>";

    /// Expected texts derived by hand from `chat_template.jinja` of
    /// huggingface.co/openbmb/MiniCPM5-15B-A2.5B.
    #[test]
    fn minicpm_writes_as_its_template() {
        let listed = format!(
            "# Tools\n\nYou are provided with function signatures within <tools></tools> XML \
             tags:\n<tools>\n{}\n</tools>\n\nTool usage guidelines:\n- You may call zero or more \
             functions. If no function calls are needed, just answer normally and do not include \
             any <function ... </function>.\n- When calling a function, return an XML object \
             within <function ... </function> using:\n<function name=\"function-name\"><param \
             name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. \
             If it contains <, & or newline characters, wrap it in a CDATA block: <param \
             name=\"param-name\"><![CDATA[...multi-line value...]]></param>",
            weather().python()
        );
        let written_history = written(Dialect::MiniCpm, &[weather()], history());
        assert_eq!(
            contents(&written_history),
            [
                ("system".into(), format!("Be brief.\n\n{listed}")),
                ("user".into(), "Weather in Paris?".into()),
                (
                    "assistant".into(),
                    format!("Let me check.\n{MINICPM_CALL}")
                ),
                (
                    "user".into(),
                    "<tool_response>\nsunny\n</tool_response>\n<tool_response>\nwarm\n</tool_response>"
                        .into()
                ),
            ]
        );
        let placed = written(
            Dialect::MiniCpm,
            &[weather()],
            vec![said("system", "A.\n<tool_def_sep>\nB."), said("user", "Hi")],
        );
        assert_eq!(placed[0].content, format!("A.\n{listed}\nB."));
        assert_eq!(written_tools(Dialect::MiniCpm, &[weather()]), listed);
    }

    #[test]
    fn minicpm_writes_several_calls_and_wraps_values_in_cdata() {
        let calls = [
            call("a", "{}"),
            call(
                "b",
                r#"{"q":"say \"hi\"","lines":"x\ny","html":"<b>","and":"a&b","gt":"a>b","n":1.5,"on":true,"no":null,"list":["<"]}"#,
            ),
        ];
        let written = "<function name=\"a\"></function>\n<function name=\"b\">\
            <param name=\"q\">say \"hi\"</param>\
            <param name=\"lines\"><![CDATA[x\ny]]></param>\
            <param name=\"html\"><![CDATA[<b>]]></param>\
            <param name=\"and\"><![CDATA[a&b]]></param>\
            <param name=\"gt\">a>b</param>\
            <param name=\"n\">1.5</param>\
            <param name=\"on\">true</param>\
            <param name=\"no\">null</param>\
            <param name=\"list\"><![CDATA[[\"<\"]]]></param></function>";
        assert_eq!(with_calls(Dialect::MiniCpm, "", &calls), written);
        assert_eq!(
            with_calls(Dialect::MiniCpm, "Why.\n</think>", &calls[..1]),
            "Why.\n</think>\n\n<function name=\"a\"></function>"
        );
        // What it writes, it reads back.
        assert_eq!(
            read(Dialect::MiniCpm, &[], written),
            Parsed {
                content: None,
                calls: calls.to_vec(),
            }
        );
    }

    #[test]
    fn minicpm_reads_calls_typing_arguments_by_their_schema() {
        let text = "Checking.\n<function name=\"get_weather\"><param name=\"city\">123</param>\n\
                    <param name=\"days\">2</param></function>\n<functionname='other'>\
                    <param name='note'><![CDATA[ </param> ]]> </function>\n</think>]]></param>\
                    </function>";
        let parsed = read(Dialect::MiniCpm, &[weather()], text);
        assert_eq!(parsed.content.as_deref(), Some("Checking."));
        assert_eq!(
            parsed.calls,
            [
                call("get_weather", r#"{"city":"123","days":2}"#),
                call("other", r#"{"note":" </param> ]]> </function>\n</think>"}"#),
            ]
        );
    }

    #[test]
    fn minicpm_leaves_a_cut_or_malformed_call_as_text() {
        for text in [
            "<function name=\"f\"><param name=\"a\">1</param>",
            "<function name=\"f\"><param name=\"a\">1",
            "<function name=\"f\"><param name=\"a\"><![CDATA[x</param></function>",
            "<function name=\"f\"><param>1</param></function>",
            "<function name=f></function>",
            "<function name=\"\"></function>",
        ] {
            assert_eq!(
                read(Dialect::MiniCpm, &[], text),
                Parsed {
                    content: Some(text.into()),
                    calls: Vec::new()
                },
                "{text}"
            );
        }
    }

    #[test]
    fn minicpm_reads_no_call_from_its_reasoning() {
        let thought = "I could use <function name=\"x\"></function> here.\n</think>";
        let alone = format!("{thought}\n\nNo need.");
        let parsed = read(Dialect::MiniCpm, &[], &alone);
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.content.as_deref(), Some(alone.as_str()));

        let text = format!("{thought}\n\n{MINICPM_CALL}");
        let mut watch = Watch::new(Some(Dialect::MiniCpm), None);
        let shown: String = (text.as_bytes().chunks(5))
            .map(|piece| watch.text(std::str::from_utf8(piece).unwrap()))
            .collect();
        assert_eq!(shown, "I could use ");
        let end = watch.end(&[weather()]);
        assert_eq!(
            end.content.as_deref(),
            Some("<function name=\"x\"></function> here.\n</think>")
        );
        assert_eq!(
            end.calls,
            [call("get_weather", r#"{"city":"Paris","days":2}"#)]
        );
    }

    #[test]
    fn the_watch_holds_back_a_minicpm_call() {
        let text = format!("Why.\n</think>\n\nOk. <b>\n{MINICPM_CALL}");
        let mut watch = Watch::new(Some(Dialect::MiniCpm), None);
        let shown: String = text.chars().map(|c| watch.text(&c.to_string())).collect();
        assert_eq!(shown, "Why.\n</think>\n\nOk. <b>\n");
        let end = watch.end(&[weather()]);
        assert_eq!((end.content, end.calls.len()), (None, 1));
    }
}
