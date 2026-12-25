//! Multi-provider AI coding agent support for the NUTSSTUDIO Script IDE.
//!
//! Network calls are synchronous so callers can run them on a background
//! thread. This module contains no editor/UI dependencies.

use std::{
    collections::HashMap,
    fs,
    path::{Component, Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::Sender,
        Arc,
    },
    time::Duration,
};

use glam::Vec3;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{
    AnimatorComponent, BodyType, CameraComponent, CharacterComponent, Collider, ColliderShape,
    EntityId, GameObjectInfo, LightComponent, LuaScript, MeshRenderer, Name, ParticleEmitter,
    PostProcessVolume, PrimitiveKind, ProjectionMode, RectTransform, RigidBody, Scene, SceneData,
    TerrainComponent, Transform, UiButton, UiCanvas, UiImage, UiLayoutElement, UiLayoutGroup,
    UiSlider, UiText, UiToggle,
};

/// AI provider supported by the Script IDE.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum AiProvider {
    OrcaRouter,
    DeepSeek,
    OpenAI,
    Anthropic,
    GoogleGemini,
    Kimi,
    OpenRouter,
    Groq,
    XaiGrok,
    Mistral,
    OllamaLocal,
}

impl AiProvider {
    pub const ALL: [Self; 11] = [
        Self::OrcaRouter,
        Self::DeepSeek,
        Self::OpenAI,
        Self::Anthropic,
        Self::GoogleGemini,
        Self::Kimi,
        Self::OpenRouter,
        Self::Groq,
        Self::XaiGrok,
        Self::Mistral,
        Self::OllamaLocal,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::OrcaRouter => "OrcaRouter",
            Self::DeepSeek => "DeepSeek",
            Self::OpenAI => "OpenAI",
            Self::Anthropic => "Anthropic",
            Self::GoogleGemini => "Google Gemini",
            Self::Kimi => "Kimi (Moonshot)",
            Self::OpenRouter => "OpenRouter",
            Self::Groq => "Groq",
            Self::XaiGrok => "xAI (Grok)",
            Self::Mistral => "Mistral",
            Self::OllamaLocal => "Ollama (Local)",
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::OrcaRouter => "orcarouter",
            Self::DeepSeek => "deepseek",
            Self::OpenAI => "openai",
            Self::Anthropic => "anthropic",
            Self::GoogleGemini => "google_gemini",
            Self::Kimi => "kimi",
            Self::OpenRouter => "openrouter",
            Self::Groq => "groq",
            Self::XaiGrok => "xai_grok",
            Self::Mistral => "mistral",
            Self::OllamaLocal => "ollama",
        }
    }

    pub fn base_url(self) -> &'static str {
        match self {
            Self::OrcaRouter => "https://api.orcarouter.ai/v1",
            Self::DeepSeek => "https://api.deepseek.com",
            Self::OpenAI => "https://api.openai.com/v1",
            Self::Anthropic => "https://api.anthropic.com/v1",
            Self::GoogleGemini => "https://generativelanguage.googleapis.com/v1beta",
            Self::Kimi => "https://api.moonshot.ai/v1",
            Self::OpenRouter => "https://openrouter.ai/api/v1",
            Self::Groq => "https://api.groq.com/openai/v1",
            Self::XaiGrok => "https://api.x.ai/v1",
            Self::Mistral => "https://api.mistral.ai/v1",
            Self::OllamaLocal => "http://localhost:11434/v1",
        }
    }

    pub fn kimi_china_fallback(self) -> Option<&'static str> {
        matches!(self, Self::Kimi).then_some("https://api.moonshot.cn/v1")
    }

    pub fn requires_api_key(self) -> bool {
        !matches!(self, Self::OllamaLocal)
    }

    pub fn is_openai_compatible(self) -> bool {
        !matches!(self, Self::Anthropic | Self::GoogleGemini)
    }

    pub fn context_window_label(self) -> &'static str {
        match self {
            Self::OrcaRouter => "routed models",
            Self::DeepSeek => "128K context",
            Self::OpenAI => "OpenAI API",
            Self::Anthropic => "200K context",
            Self::GoogleGemini => "1M context",
            Self::Kimi => "128K-256K context",
            Self::OpenRouter => "routed models",
            Self::Groq => "fast inference",
            Self::XaiGrok => "131K context",
            Self::Mistral => "Mistral API",
            Self::OllamaLocal => "local, no API key",
        }
    }
}

impl Default for AiProvider {
    fn default() -> Self {
        Self::DeepSeek
    }
}

/// One model returned by a provider, with USD pricing per one million tokens.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct AiModelInfo {
    pub id: String,
    pub display_name: String,
    pub input_usd_per_1m: f64,
    pub output_usd_per_1m: f64,
    pub cached_input_usd_per_1m: f64,
}

impl AiModelInfo {
    pub fn new(
        id: impl Into<String>,
        display_name: impl Into<String>,
        input_usd_per_1m: f64,
        output_usd_per_1m: f64,
        cached_input_usd_per_1m: f64,
    ) -> Self {
        Self {
            id: id.into(),
            display_name: display_name.into(),
            input_usd_per_1m,
            output_usd_per_1m,
            cached_input_usd_per_1m,
        }
    }

    pub fn price_label(&self) -> String {
        format!(
            "${:.3}/${:.3} per 1M",
            self.input_usd_per_1m, self.output_usd_per_1m
        )
    }
}

/// Token counts returned by a provider, or estimated when usage is omitted.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TokenUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
}

impl TokenUsage {
    pub fn total_tokens(self) -> u64 {
        self.prompt_tokens.saturating_add(self.completion_tokens)
    }

    pub fn estimated(prompt: &str, completion: &str) -> Self {
        Self {
            prompt_tokens: estimate_tokens(prompt),
            completion_tokens: estimate_tokens(completion),
            cached_tokens: 0,
        }
    }
}

/// Exact token/cost accumulator for one AI chat.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct ChatCostTracker {
    pub total_prompt_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_completion_tokens: u64,
    pub total_cost_usd: f64,
    pub last_turn_cost_usd: f64,
}

impl ChatCostTracker {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Record one API turn and return its exact USD cost.
    pub fn record_usage(&mut self, usage: TokenUsage, model: &AiModelInfo) -> f64 {
        let cached = usage.cached_tokens.min(usage.prompt_tokens);
        let uncached = usage.prompt_tokens.saturating_sub(cached);
        let cost = (uncached as f64 / 1_000_000.0) * model.input_usd_per_1m
            + (cached as f64 / 1_000_000.0) * model.cached_input_usd_per_1m
            + (usage.completion_tokens as f64 / 1_000_000.0) * model.output_usd_per_1m;
        self.total_prompt_tokens = self.total_prompt_tokens.saturating_add(usage.prompt_tokens);
        self.total_cached_tokens = self.total_cached_tokens.saturating_add(cached);
        self.total_completion_tokens = self
            .total_completion_tokens
            .saturating_add(usage.completion_tokens);
        self.total_cost_usd += cost;
        self.last_turn_cost_usd = cost;
        cost
    }
}

/// Rough token estimator used when a provider omits its usage block.
pub fn estimate_tokens(text: &str) -> u64 {
    ((text.chars().count() as u64).saturating_add(3) / 4).max(1)
}

fn matches_model(model_id: &str, needle: &str) -> bool {
    model_id.to_ascii_lowercase().contains(needle)
}

/// Fallback pricing for an arbitrary routed model ID.
///
/// Router providers such as OrcaRouter and OpenRouter can expose hundreds of
/// models whose `/models` payload may omit pricing. This maps the common model
/// families to the same rates used by the native provider tables.
pub fn lookup_model_pricing_by_id(model_id: &str) -> (f64, f64, f64) {
    let id = model_id.to_ascii_lowercase();
    if matches_model(&id, "reasoner") || matches_model(&id, "deepseek-r1") {
        return (0.55, 2.19, 0.14);
    }
    if matches_model(&id, "deepseek") {
        return (0.27, 1.10, 0.07);
    }
    if matches_model(&id, "claude") {
        return lookup_model_pricing(AiProvider::Anthropic, &id);
    }
    if matches_model(&id, "gemini") || matches_model(&id, "google/") {
        return lookup_model_pricing(AiProvider::GoogleGemini, &id);
    }
    if matches_model(&id, "kimi") || matches_model(&id, "moonshot") {
        return lookup_model_pricing(AiProvider::Kimi, &id);
    }
    if matches_model(&id, "grok") || matches_model(&id, "xai") {
        return lookup_model_pricing(AiProvider::XaiGrok, &id);
    }
    if matches_model(&id, "gpt")
        || matches_model(&id, "openai/")
        || matches_model(&id, "o1")
        || matches_model(&id, "o3")
        || matches_model(&id, "o4")
    {
        return lookup_model_pricing(AiProvider::OpenAI, &id);
    }
    if matches_model(&id, "mistral")
        || matches_model(&id, "codestral")
        || matches_model(&id, "nemo")
        || matches_model(&id, "pixtral")
    {
        return lookup_model_pricing(AiProvider::Mistral, &id);
    }
    if matches_model(&id, "llama")
        || matches_model(&id, "mixtral")
        || matches_model(&id, "gemma")
        || matches_model(&id, "qwen")
    {
        return lookup_model_pricing(AiProvider::Groq, &id);
    }
    (1.00, 3.00, 0.50)
}

/// Look up a model's `(input, output, cached-input)` USD rates per 1M tokens.
pub fn lookup_model_pricing(provider: AiProvider, model_id: &str) -> (f64, f64, f64) {
    let id = model_id.to_ascii_lowercase();
    if provider == AiProvider::OllamaLocal {
        return (0.0, 0.0, 0.0);
    }
    match provider {
        AiProvider::OrcaRouter => lookup_model_pricing_by_id(&id),
        AiProvider::DeepSeek => {
            if matches_model(&id, "reasoner") {
                (0.55, 2.19, 0.14)
            } else if matches_model(&id, "coder") {
                (0.27, 1.10, 0.07)
            } else {
                (0.27, 1.10, 0.07)
            }
        }
        AiProvider::OpenAI => {
            if matches_model(&id, "gpt-4.1-nano") {
                (0.10, 0.40, 0.05)
            } else if matches_model(&id, "gpt-4.1-mini") {
                (0.40, 1.60, 0.20)
            } else if matches_model(&id, "gpt-4.1") {
                (2.00, 8.00, 1.00)
            } else if matches_model(&id, "gpt-4o-mini") {
                (0.15, 0.60, 0.075)
            } else if matches_model(&id, "gpt-4o") {
                (2.50, 10.00, 1.25)
            } else if matches_model(&id, "o4-mini") || matches_model(&id, "o3-mini") {
                (1.10, 4.40, 0.55)
            } else if matches_model(&id, "o3") {
                (2.00, 8.00, 1.00)
            } else if matches_model(&id, "o1-mini") {
                (1.10, 4.40, 0.55)
            } else if matches_model(&id, "o1") {
                (15.00, 60.00, 7.50)
            } else {
                (1.00, 4.00, 0.50)
            }
        }
        AiProvider::Anthropic => {
            if matches_model(&id, "claude-opus-4")
                || matches_model(&id, "claude-3-opus")
                || matches_model(&id, "claude-opus")
            {
                (15.00, 75.00, 1.50)
            } else if matches_model(&id, "claude-sonnet-4")
                || matches_model(&id, "claude-3-7-sonnet")
                || matches_model(&id, "claude-3-5-sonnet")
                || matches_model(&id, "claude-sonnet")
            {
                (3.00, 15.00, 0.30)
            } else if matches_model(&id, "claude-3-5-haiku")
                || matches_model(&id, "claude-3-haiku")
                || matches_model(&id, "claude-haiku")
            {
                (0.80, 4.00, 0.08)
            } else {
                (3.00, 15.00, 0.30)
            }
        }
        AiProvider::GoogleGemini => {
            if matches_model(&id, "2.0-flash-lite") {
                (0.075, 0.30, 0.01875)
            } else if matches_model(&id, "2.5-flash") || matches_model(&id, "2.0-flash") {
                (0.15, 0.60, 0.0375)
            } else if matches_model(&id, "2.5-pro") || matches_model(&id, "1.5-pro") {
                (1.25, 10.00, 0.3125)
            } else {
                (0.15, 0.60, 0.0375)
            }
        }
        AiProvider::Kimi => {
            if matches_model(&id, "kimi-k2") {
                (0.60, 2.50, 0.06)
            } else if matches_model(&id, "128k") {
                (2.00, 5.00, 0.20)
            } else if matches_model(&id, "32k") {
                (1.00, 3.00, 0.10)
            } else if matches_model(&id, "8k") {
                (0.50, 1.50, 0.05)
            } else {
                (0.60, 2.50, 0.06)
            }
        }
        AiProvider::XaiGrok => {
            if matches_model(&id, "grok-3-mini") {
                (0.30, 0.50, 0.075)
            } else if matches_model(&id, "grok-3") {
                (3.00, 15.00, 0.75)
            } else {
                (3.00, 15.00, 0.75)
            }
        }
        AiProvider::Groq => {
            if matches_model(&id, "llama-3.1-8b") || matches_model(&id, "llama-3-8b") {
                (0.05, 0.08, 0.025)
            } else if matches_model(&id, "llama-3.3-70b") {
                (0.59, 0.79, 0.295)
            } else if matches_model(&id, "mixtral") {
                (0.24, 0.24, 0.12)
            } else if matches_model(&id, "gemma2") {
                (0.20, 0.20, 0.10)
            } else {
                (0.59, 0.79, 0.295)
            }
        }
        AiProvider::Mistral => {
            if matches_model(&id, "mistral-large") {
                (2.00, 6.00, 1.00)
            } else if matches_model(&id, "codestral") {
                (0.30, 0.90, 0.15)
            } else if matches_model(&id, "pixtral-large") {
                (2.00, 6.00, 1.00)
            } else if matches_model(&id, "ministral-8b") {
                (0.10, 0.10, 0.05)
            } else if matches_model(&id, "mistral-small") || matches_model(&id, "nemo") {
                (0.20, 0.60, 0.10)
            } else {
                (0.20, 0.60, 0.10)
            }
        }
        AiProvider::OpenRouter => lookup_model_pricing_by_id(&id),
        AiProvider::OllamaLocal => (0.0, 0.0, 0.0),
    }
}

fn model_info(provider: AiProvider, id: &str, display: Option<&str>) -> AiModelInfo {
    let (input, output, cached) = lookup_model_pricing(provider, id);
    AiModelInfo::new(id, display.unwrap_or(id), input, output, cached)
}

/// Immediate offline model choices so the model picker is useful before Fetch.
pub fn default_curated_models(provider: AiProvider) -> Vec<AiModelInfo> {
    let models: &[(&str, &str)] = match provider {
        AiProvider::OrcaRouter => &[
            (
                "deepseek/deepseek-v4.1-flash",
                "DeepSeek V4.1 Flash (OrcaRouter)",
            ),
            ("anthropic/claude-sonnet-4", "Claude Sonnet 4 (OrcaRouter)"),
            ("openai/gpt-4.1", "GPT-4.1 (OrcaRouter)"),
            ("google/gemini-2.5-pro", "Gemini 2.5 Pro (OrcaRouter)"),
            ("moonshotai/kimi-k2", "Kimi K2 (OrcaRouter)"),
        ],
        AiProvider::DeepSeek => &[
            ("deepseek-chat", "DeepSeek Chat"),
            ("deepseek-reasoner", "DeepSeek Reasoner"),
        ],
        AiProvider::OpenAI => &[
            ("gpt-4.1", "GPT-4.1"),
            ("gpt-4.1-mini", "GPT-4.1 Mini"),
            ("gpt-4.1-nano", "GPT-4.1 Nano"),
            ("gpt-4o", "GPT-4o"),
            ("gpt-4o-mini", "GPT-4o Mini"),
            ("o3", "o3"),
            ("o3-mini", "o3-mini"),
            ("o4-mini", "o4-mini"),
        ],
        AiProvider::Anthropic => &[
            ("claude-opus-4", "Claude Opus 4"),
            ("claude-sonnet-4", "Claude Sonnet 4"),
            ("claude-3-7-sonnet-latest", "Claude 3.7 Sonnet"),
            ("claude-3-5-sonnet-latest", "Claude 3.5 Sonnet"),
            ("claude-3-5-haiku-latest", "Claude 3.5 Haiku"),
        ],
        AiProvider::GoogleGemini => &[
            ("gemini-2.5-pro", "Gemini 2.5 Pro"),
            ("gemini-2.5-flash", "Gemini 2.5 Flash"),
            ("gemini-2.0-flash", "Gemini 2.0 Flash"),
            ("gemini-2.0-flash-lite", "Gemini 2.0 Flash Lite"),
        ],
        AiProvider::Kimi => &[
            ("kimi-k2-0711-preview", "Kimi K2"),
            ("moonshot-v1-128k", "Moonshot v1 128K"),
            ("moonshot-v1-32k", "Moonshot v1 32K"),
            ("moonshot-v1-8k", "Moonshot v1 8K"),
        ],
        AiProvider::OpenRouter => &[
            ("openai/gpt-4o", "OpenAI GPT-4o"),
            ("anthropic/claude-3.7-sonnet", "Claude 3.7 Sonnet"),
            ("deepseek/deepseek-chat", "DeepSeek Chat"),
            ("google/gemini-2.5-pro", "Gemini 2.5 Pro"),
            ("qwen/qwen-2.5-coder-32b-instruct", "Qwen 2.5 Coder"),
        ],
        AiProvider::Groq => &[
            ("llama-3.3-70b-versatile", "Llama 3.3 70B"),
            ("llama-3.1-8b-instant", "Llama 3.1 8B Instant"),
            ("mixtral-8x7b-32768", "Mixtral 8x7B"),
            ("gemma2-9b-it", "Gemma 2 9B"),
        ],
        AiProvider::XaiGrok => &[("grok-3", "Grok 3"), ("grok-3-mini", "Grok 3 Mini")],
        AiProvider::Mistral => &[
            ("mistral-large-latest", "Mistral Large"),
            ("mistral-small-latest", "Mistral Small"),
            ("codestral-latest", "Codestral"),
            ("open-mistral-nemo", "Mistral Nemo"),
        ],
        AiProvider::OllamaLocal => &[
            ("qwen2.5-coder:7b", "Qwen 2.5 Coder 7B"),
            ("deepseek-r1:7b", "DeepSeek R1 7B"),
            ("llama3.2", "Llama 3.2"),
            ("codellama", "Code Llama"),
        ],
    };
    models
        .iter()
        .map(|(id, display)| model_info(provider, id, Some(display)))
        .collect()
}

/// Parse a `/models` JSON payload for, and attach pricing to, a provider.
pub fn parse_models_json(provider: AiProvider, value: &Value) -> Result<Vec<AiModelInfo>, String> {
    let models = parse_models_value(value, Some(provider));
    if models.is_empty() {
        return Err("The provider returned no usable models".to_owned());
    }
    Ok(models)
}

/// Parse a model catalog without knowing the provider.
///
/// Routers and gateways commonly disagree about the JSON envelope and field
/// names. This parser deliberately walks [`Value`] instead of deserializing a
/// rigid struct so a single optional field can never silently hide the catalog.
pub fn parse_models_json_flexible(body: &str) -> Vec<AiModelInfo> {
    serde_json::from_str::<Value>(body)
        .map(|value| parse_models_value(&value, None))
        .unwrap_or_default()
}

fn parse_models_value(value: &Value, provider: Option<AiProvider>) -> Vec<AiModelInfo> {
    let mut entries: Vec<(Option<&str>, &Value)> = Vec::new();
    collect_model_entries(value, &mut entries);
    let mut models = Vec::new();
    for (key, entry) in entries {
        if let Some(model) = model_from_entry(provider, key, entry) {
            if !models
                .iter()
                .any(|existing: &AiModelInfo| existing.id.eq_ignore_ascii_case(&model.id))
            {
                models.push(model);
            }
        }
    }
    models.sort_by(|left, right| {
        is_auto_model_alias(&right.id)
            .cmp(&is_auto_model_alias(&left.id))
            .then_with(|| {
                left.id
                    .to_ascii_lowercase()
                    .cmp(&right.id.to_ascii_lowercase())
            })
            .then_with(|| left.id.cmp(&right.id))
    });
    models.dedup_by(|left, right| left.id.eq_ignore_ascii_case(&right.id));
    models
}

fn collect_model_entries<'a>(value: &'a Value, entries: &mut Vec<(Option<&'a str>, &'a Value)>) {
    match value {
        Value::Array(items) => {
            for item in items {
                entries.push((None, item));
            }
        }
        Value::Object(object) => {
            const ENVELOPES: [&str; 4] = ["data", "models", "items", "results"];
            let has_envelope = ENVELOPES.iter().any(|key| object.contains_key(*key));
            if has_envelope {
                for key in ENVELOPES {
                    if let Some(candidate) = object.get(key) {
                        collect_model_entries(candidate, entries);
                    }
                }
            } else if looks_like_model_entry(value) {
                entries.push((None, value));
            } else {
                for (key, item) in object {
                    entries.push((Some(key.as_str()), item));
                }
            }
        }
        _ => {}
    }
}

fn looks_like_model_entry(value: &Value) -> bool {
    value.as_object().is_some_and(|object| {
        [
            "id",
            "model",
            "model_id",
            "slug",
            "name",
            "display_name",
            "displayName",
            "title",
        ]
        .iter()
        .any(|key| object.get(*key).and_then(Value::as_str).is_some())
    })
}

fn model_from_entry(
    provider: Option<AiProvider>,
    map_key: Option<&str>,
    entry: &Value,
) -> Option<AiModelInfo> {
    let (raw_id, raw_display) = match entry {
        Value::String(text) => {
            let text = text.trim();
            match map_key.map(str::trim).filter(|key| !key.is_empty()) {
                Some(key) => (key, text),
                None => (text, text),
            }
        }
        Value::Object(object) => {
            let id = ["id", "model", "model_id", "slug"]
                .iter()
                .find_map(|key| object.get(*key).and_then(Value::as_str))
                .or(map_key)
                .or_else(|| object.get("name").and_then(Value::as_str))?;
            let display = ["display_name", "displayName", "name", "title"]
                .iter()
                .find_map(|key| object.get(*key).and_then(Value::as_str))
                .unwrap_or(id);
            (id, display)
        }
        _ => return None,
    };
    let mut id = raw_id.trim();
    if provider == Some(AiProvider::GoogleGemini) {
        id = id.strip_prefix("models/").unwrap_or(id);
    }
    if id.is_empty() {
        return None;
    }
    if provider == Some(AiProvider::GoogleGemini) {
        if let Some(methods) = entry
            .get("supportedGenerationMethods")
            .and_then(Value::as_array)
        {
            let supported = methods
                .iter()
                .filter_map(Value::as_str)
                .any(|method| method == "generateContent");
            if !supported {
                return None;
            }
        }
    }
    let display = raw_display.trim();
    let display = if display.is_empty() { id } else { display };
    let (fallback_input, fallback_output, fallback_cached) = match provider {
        Some(provider) => lookup_model_pricing(provider, id),
        None => lookup_model_pricing_by_id(id),
    };
    let input = entry_price(
        entry,
        &["pricing"],
        &["prompt", "input"],
        &["input_price", "price_per_million_input", "input"],
    )
    .filter(|price| *price > 0.0)
    .unwrap_or(fallback_input);
    let output = entry_price(
        entry,
        &["pricing"],
        &["completion", "output"],
        &["output_price", "price_per_million_output", "output"],
    )
    .filter(|price| *price > 0.0)
    .unwrap_or(fallback_output);
    let cached = entry_price(
        entry,
        &["pricing"],
        &[
            "input_cache_read",
            "cached_prompt",
            "input_cache_read_tokens",
        ],
        &["cached_input_price", "price_per_million_cached"],
    )
    .filter(|price| *price > 0.0)
    .unwrap_or(fallback_cached);
    Some(AiModelInfo::new(id, display, input, output, cached))
}

fn entry_price(
    entry: &Value,
    nested_key: &[&str],
    nested_names: &[&str],
    direct_names: &[&str],
) -> Option<f64> {
    for key in nested_key {
        if let Some(nested) = entry.get(*key) {
            for name in nested_names {
                if let Some(price) = nested.get(*name).and_then(json_price_per_1m) {
                    return Some(price);
                }
            }
        }
    }
    for name in direct_names {
        if let Some(price) = entry.get(*name).and_then(json_price_per_1m) {
            return Some(price);
        }
    }
    None
}

fn json_price_per_1m(value: &Value) -> Option<f64> {
    let price = match value {
        Value::String(text) => text.trim().parse::<f64>().ok()?,
        Value::Number(number) => number.as_f64()?,
        _ => return None,
    };
    if !price.is_finite() || price < 0.0 {
        return None;
    }
    // OpenRouter-style catalogs use USD per token. Values that are already in
    // USD per million tokens are always >= 0.001 in practice.
    Some(if price > 0.0 && price < 0.001 {
        price * 1_000_000.0
    } else {
        price
    })
}

fn is_auto_model_alias(id: &str) -> bool {
    let id = id.trim().to_ascii_lowercase();
    id == "auto" || id.contains("*auto*") || id.ends_with("/auto") || id.starts_with("auto/")
}

/// Parse a JSON string payload. Kept public for unit tests and diagnostics.
pub fn parse_models_response(provider: AiProvider, body: &str) -> Result<Vec<AiModelInfo>, String> {
    let value: Value =
        serde_json::from_str(body).map_err(|error| format!("Invalid model JSON: {error}"))?;
    parse_models_json(provider, &value)
}

/// Case-insensitive multi-token model search used by the searchable picker.
///
/// Every whitespace-separated token must appear somewhere in the combined
/// `id` and `display_name`. Models whose tokens match the start of a word are
/// ranked first so typing `deep flash` keeps `deepseek/...flash` at the top.
pub fn filter_models<'a>(models: &'a [AiModelInfo], query: &str) -> Vec<&'a AiModelInfo> {
    let tokens: Vec<String> = query
        .trim()
        .to_lowercase()
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    let mut matches: Vec<(usize, &AiModelInfo)> = models
        .iter()
        .enumerate()
        .filter(|(_, model)| {
            let haystack = format!(
                "{} {}",
                model.id.to_lowercase(),
                model.display_name.to_lowercase()
            );
            tokens.iter().all(|token| haystack.contains(token.as_str()))
        })
        .collect();
    if tokens.is_empty() {
        return matches.into_iter().map(|(_, model)| model).collect();
    }
    matches.sort_by(|(left_index, left), (right_index, right)| {
        let left_score = prefix_score(left, &tokens);
        let right_score = prefix_score(right, &tokens);
        right_score
            .cmp(&left_score)
            .then_with(|| left_index.cmp(right_index))
    });
    matches.into_iter().map(|(_, model)| model).collect()
}

fn prefix_score(model: &AiModelInfo, tokens: &[String]) -> usize {
    let id = model.id.to_lowercase();
    let name = model.display_name.to_lowercase();
    tokens
        .iter()
        .filter(|token| word_starts_with(&id, token) || word_starts_with(&name, token))
        .count()
}

fn word_starts_with(haystack: &str, token: &str) -> bool {
    haystack
        .split(|ch: char| !ch.is_alphanumeric())
        .any(|word| word.starts_with(token))
}

/// Resolve a provider base URL, honouring a non-empty custom override.
pub fn resolve_base_url(provider: AiProvider, custom_base_url: Option<&str>) -> String {
    custom_base_url
        .filter(|value| !value.trim().is_empty())
        .unwrap_or(provider.base_url())
        .trim_end_matches('/')
        .to_owned()
}

/// Build the `/models` URL for a provider (Gemini embeds the API key).
pub fn models_url(provider: AiProvider, api_key: &str, custom_base_url: Option<&str>) -> String {
    let base = resolve_base_url(provider, custom_base_url);
    match provider {
        AiProvider::GoogleGemini => format!(
            "{base}/models?key={}",
            url_encode_query_component(api_key.trim())
        ),
        _ => format!("{base}/models"),
    }
}

/// Build the chat completion URL for a provider.
pub fn chat_url(provider: AiProvider, custom_base_url: Option<&str>) -> String {
    let base = resolve_base_url(provider, custom_base_url);
    match provider {
        AiProvider::Anthropic => format!("{base}/messages"),
        AiProvider::GoogleGemini => format!("{base}/models/{{model}}:generateContent"),
        _ => format!("{base}/chat/completions"),
    }
}

/// Persisted Script IDE AI preferences (`.nuts_ai_settings.ron`).
///
/// Per-provider maps keep credentials and custom gateways intact when the user
/// switches providers. The legacy flat fields are retained so older settings
/// files keep loading.
#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(default)]
pub struct AiSettings {
    pub provider: AiProvider,
    /// Legacy flat API key map. Migrated into `provider_api_keys` on load.
    pub api_keys: HashMap<String, String>,
    #[serde(default)]
    pub provider_api_keys: HashMap<String, String>,
    #[serde(default)]
    pub provider_base_urls: HashMap<String, String>,
    #[serde(default)]
    pub provider_selected_models: HashMap<String, String>,
    pub model_id: String,
    /// Legacy single custom base URL. Migrated into `provider_base_urls`.
    pub custom_base_url: String,
    pub model_cache: HashMap<String, Vec<AiModelInfo>>,
    pub input_override: Option<f64>,
    pub output_override: Option<f64>,
    pub cached_override: Option<f64>,
}

pub const AI_SETTINGS_FILE: &str = ".nuts_ai_settings.ron";

impl Default for AiSettings {
    fn default() -> Self {
        let provider = AiProvider::DeepSeek;
        let models = default_curated_models(provider);
        let mut model_cache = HashMap::new();
        model_cache.insert(provider.id().to_owned(), models.clone());
        Self {
            provider,
            api_keys: HashMap::new(),
            provider_api_keys: HashMap::new(),
            provider_base_urls: HashMap::new(),
            provider_selected_models: HashMap::new(),
            model_id: models
                .first()
                .map(|model| model.id.clone())
                .unwrap_or_default(),
            custom_base_url: String::new(),
            model_cache,
            input_override: None,
            output_override: None,
            cached_override: None,
        }
    }
}

impl AiSettings {
    pub fn load(root: &Path) -> Self {
        let path = root.join(AI_SETTINGS_FILE);
        fs::read_to_string(path)
            .ok()
            .and_then(|text| ron::from_str::<Self>(&text).ok())
            .map(|mut settings| {
                settings.migrate_legacy_fields();
                settings.migrate_orcarouter_base_url();
                if settings.model_cache.is_empty() {
                    let models = default_curated_models(settings.provider);
                    settings
                        .model_cache
                        .insert(settings.provider.id().to_owned(), models);
                }
                settings
            })
            .unwrap_or_default()
    }

    fn migrate_legacy_fields(&mut self) {
        for (provider, key) in &self.api_keys {
            if key.trim().is_empty() {
                continue;
            }
            self.provider_api_keys
                .entry(provider.clone())
                .or_insert_with(|| key.clone());
        }
        if !self.custom_base_url.trim().is_empty() {
            let provider = self.provider.id().to_owned();
            self.provider_base_urls
                .entry(provider)
                .or_insert_with(|| self.custom_base_url.clone());
        }
        if !self.model_id.trim().is_empty() {
            let provider = self.provider.id().to_owned();
            self.provider_selected_models
                .entry(provider)
                .or_insert_with(|| self.model_id.clone());
        }
    }

    fn migrate_orcarouter_base_url(&mut self) {
        const LEGACY_HOST: &str = "api.orcarouter.com";
        let default_url = AiProvider::OrcaRouter.base_url();
        if let Some(url) = self.provider_base_urls.get_mut(AiProvider::OrcaRouter.id()) {
            if url.contains(LEGACY_HOST) {
                *url = default_url.to_owned();
            }
        }
        if self.provider == AiProvider::OrcaRouter && self.custom_base_url.contains(LEGACY_HOST) {
            self.custom_base_url = default_url.to_owned();
        }
    }

    pub fn save(&self, root: &Path) -> Result<(), String> {
        let path = root.join(AI_SETTINGS_FILE);
        let text = ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|error| format!("Could not serialize AI settings: {error}"))?;
        fs::write(&path, text)
            .map_err(|error| format!("Could not save '{}': {error}", path.display()))
    }

    pub fn api_key(&self, provider: AiProvider) -> &str {
        self.provider_api_keys
            .get(provider.id())
            .or_else(|| self.api_keys.get(provider.id()))
            .map(String::as_str)
            .unwrap_or("")
    }

    pub fn api_key_mut(&mut self, provider: AiProvider) -> &mut String {
        self.provider_api_keys
            .entry(provider.id().to_owned())
            .or_default()
    }

    /// Custom base URL for this provider, or an empty string for its default.
    pub fn base_url(&self, provider: AiProvider) -> &str {
        self.provider_base_urls
            .get(provider.id())
            .map(String::as_str)
            .unwrap_or("")
    }

    pub fn base_url_mut(&mut self, provider: AiProvider) -> &mut String {
        self.provider_base_urls
            .entry(provider.id().to_owned())
            .or_default()
    }

    pub fn selected_model_id(&self, provider: AiProvider) -> Option<&str> {
        self.provider_selected_models
            .get(provider.id())
            .map(String::as_str)
    }

    pub fn set_selected_model(&mut self, provider: AiProvider, model_id: impl Into<String>) {
        self.provider_selected_models
            .insert(provider.id().to_owned(), model_id.into());
    }

    pub fn models_for(&self, provider: AiProvider) -> Vec<AiModelInfo> {
        self.model_cache
            .get(provider.id())
            .cloned()
            .filter(|models| !models.is_empty())
            .unwrap_or_else(|| default_curated_models(provider))
    }
}

/// Fetch `/models` synchronously. The editor calls this on a worker thread.
pub fn fetch_available_models(
    provider: AiProvider,
    api_key: &str,
    custom_base_url: Option<&str>,
) -> Result<Vec<AiModelInfo>, String> {
    let base = custom_base_url
        .filter(|value| !value.trim().is_empty())
        .unwrap_or(provider.base_url())
        .trim_end_matches('/')
        .to_owned();
    match fetch_models_once(provider, api_key, &base) {
        Ok(models) => Ok(models),
        Err(first_error) => {
            if provider == AiProvider::Kimi && custom_base_url.is_none() {
                if let Some(fallback) = provider.kimi_china_fallback() {
                    if let Ok(models) = fetch_models_once(provider, api_key, fallback) {
                        return Ok(models);
                    }
                }
            }
            Err(first_error)
        }
    }
}

fn fetch_models_once(
    provider: AiProvider,
    api_key: &str,
    base: &str,
) -> Result<Vec<AiModelInfo>, String> {
    let key = api_key.trim();
    if provider.requires_api_key() && key.is_empty() {
        return Err(format!("{} requires an API key", provider.label()));
    }
    if provider == AiProvider::OrcaRouter {
        return fetch_orcarouter_models(key, base);
    }
    let url = models_url(provider, key, Some(base));
    let mut request = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(30))
        .build()
        .get(&url);
    request = match provider {
        AiProvider::Anthropic => request
            .set("x-api-key", key)
            .set("anthropic-version", "2023-06-01"),
        AiProvider::GoogleGemini => request,
        _ if key.is_empty() => request,
        _ => request.set("Authorization", &format!("Bearer {key}")),
    };
    let response = request
        .call()
        .map_err(|error| format!("{} model fetch failed: {error}", provider.label()))?;
    let body = response.into_string().map_err(|error| {
        format!(
            "{} model response could not be read: {error}",
            provider.label()
        )
    })?;
    parse_models_response(provider, &body)
}

fn fetch_orcarouter_models(api_key: &str, base: &str) -> Result<Vec<AiModelInfo>, String> {
    let base = base.trim_end_matches('/');
    let mut endpoints = vec![format!("{base}/models")];
    if let Some(origin) = base_origin(base) {
        endpoints.push(format!("{origin}/api/models"));
    }
    endpoints.push("https://www.orcarouter.ai/api/pricing".to_owned());
    endpoints.dedup();

    let mut diagnostics = Vec::new();
    for url in endpoints {
        match fetch_json_catalog(&url, api_key) {
            Ok((status, body)) => {
                let snippet = sanitize_http_body(&body, 250);
                let snippet = if snippet.is_empty() {
                    "<empty body>".to_owned()
                } else {
                    snippet
                };
                if (200..300).contains(&status) {
                    let models = parse_models_json_flexible(&body);
                    if !models.is_empty() {
                        return Ok(models);
                    }
                    diagnostics.push(format!(
                        "{url} -> HTTP {status} parsed 0 models; body: {snippet}"
                    ));
                } else {
                    diagnostics.push(format!("{url} -> HTTP {status}: {snippet}"));
                }
            }
            Err(error) => diagnostics.push(format!("{url} -> {error}")),
        }
    }
    Err(format!(
        "OrcaRouter model fetch failed on every catalog endpoint. {}",
        diagnostics.join(" | ")
    ))
}

fn base_origin(base: &str) -> Option<String> {
    let base = base.trim().trim_end_matches('/');
    let (scheme, rest) = base.split_once("://")?;
    let authority = rest.split('/').next()?.trim();
    if scheme.is_empty()
        || authority.is_empty()
        || authority.contains('?')
        || authority.contains('#')
    {
        return None;
    }
    Some(format!("{scheme}://{authority}"))
}

fn fetch_json_catalog(url: &str, api_key: &str) -> Result<(u16, String), String> {
    let mut request = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(30))
        .build()
        .get(url)
        .set("Accept", "application/json");
    if !api_key.trim().is_empty() {
        request = request.set("Authorization", &format!("Bearer {}", api_key.trim()));
    }
    match request.call() {
        Ok(response) => {
            let status = response.status();
            let body = response
                .into_string()
                .map_err(|error| format!("response body could not be read: {error}"))?;
            Ok((status, body))
        }
        Err(ureq::Error::Status(status, response)) => {
            let body = response.into_string().unwrap_or_default();
            Ok((status, body))
        }
        Err(error) => Err(error.to_string()),
    }
}

fn sanitize_http_body(body: &str, max_chars: usize) -> String {
    body.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(max_chars)
        .collect()
}

fn url_encode_query_component(value: &str) -> String {
    let mut encoded = String::new();
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                encoded.push(byte as char)
            }
            _ => encoded.push_str(&format!("%{byte:02X}")),
        }
    }
    encoded
}

const AGENT_TOOL_NAMES: [&str; 11] = [
    "list_directory",
    "read_file",
    "write_file",
    "edit_file",
    "search_files",
    "inspect_scene",
    "test_script_in_sandbox",
    "create_scene_entity",
    "configure_entity_component",
    "attach_script_to_entity",
    "read_console_errors",
];

/// OpenAI-style tool schemas used by compatible providers.
pub fn agent_tool_definitions() -> Value {
    let path = |description: &str| {
        json!({
            "type": "string",
            "description": description
        })
    };
    let tools = vec![
        (
            "list_directory",
            "List files and subdirectories at a path relative to the project root, including file sizes.",
            json!({
                "type": "object",
                "properties": { "path": path("Directory path relative to the project root. Use '.' for the root.") },
                "required": ["path"]
            }),
        ),
        (
            "read_file",
            "Read a UTF-8 text file from the project with 1-based line numbers.",
            json!({
                "type": "object",
                "properties": { "path": path("File path relative to the project root.") },
                "required": ["path"]
            }),
        ),
        (
            "write_file",
            "Create or replace a file under the project root. Missing parent directories are created. Lua files are syntax-checked.",
            json!({
                "type": "object",
                "properties": {
                    "path": path("File path relative to the project root."),
                    "content": { "type": "string", "description": "Complete new file content." }
                },
                "required": ["path", "content"]
            }),
        ),
        (
            "edit_file",
            "Replace the first occurrence of old_text with new_text in a project file.",
            json!({
                "type": "object",
                "properties": {
                    "path": path("File path relative to the project root."),
                    "old_text": { "type": "string", "description": "Exact text to replace." },
                    "new_text": { "type": "string", "description": "Replacement text." }
                },
                "required": ["path", "old_text", "new_text"]
            }),
        ),
        (
            "search_files",
            "Search UTF-8 files under the project root for a text query and return path:line: text matches.",
            json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Text to search for." },
                    "file_extension": { "type": "string", "description": "Optional extension like lua, rs or nutscene." }
                },
                "required": ["query"]
            }),
        ),
        (
            "inspect_scene",
            "Return the active scene summary: entity IDs, names, components and attached Lua scripts.",
            json!({
                "type": "object",
                "properties": {},
                "required": []
            }),
        ),
        (
            "test_script_in_sandbox",
            "Run a Lua script against a cloned scene for a finite number of frames. Returns the exact runtime error and line on failure.",
            json!({
                "type": "object",
                "properties": {
                    "script_path": path("Lua script path relative to the project root."),
                    "target_entity_id_or_name": { "type": "string", "description": "Optional entity ID or name to attach the script to." },
                    "frames": { "type": "integer", "description": "Number of frames to simulate. Defaults to 5." }
                },
                "required": ["script_path"]
            }),
        ),
        (
            "create_scene_entity",
            "Create an entity in the active scene with an optional primitive mesh, transform, tag and Lua script.",
            json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "Entity name." },
                    "primitive": { "type": "string", "description": "Cube, Sphere, Capsule, Plane or Cylinder." },
                    "position": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "scale": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "tag": { "type": "string" },
                    "script_path": { "type": "string" }
                },
                "required": ["name"]
            }),
        ),
        (
            "configure_entity_component",
            "Add or update a Rigidbody, Collider, Light, Camera, LuaScript or Transform component. settings_json is a JSON object.",
            json!({
                "type": "object",
                "properties": {
                    "entity_id_or_name": { "type": "string" },
                    "component": { "type": "string" },
                    "settings_json": { "type": "string", "description": "JSON object with component fields." }
                },
                "required": ["entity_id_or_name", "component", "settings_json"]
            }),
        ),
        (
            "attach_script_to_entity",
            "Attach a LuaScript component to an entity in the active scene.",
            json!({
                "type": "object",
                "properties": {
                    "entity_id_or_name": { "type": "string" },
                    "script_path": path("Lua script path relative to the project root.")
                },
                "required": ["entity_id_or_name", "script_path"]
            }),
        ),
        (
            "read_console_errors",
            "Return recent Console errors, warnings and logs for live bug diagnosis.",
            json!({
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "description": "Maximum entries. Defaults to 20." }
                },
                "required": []
            }),
        ),
    ];
    Value::Array(
        tools
            .into_iter()
            .map(|(name, description, parameters)| {
                json!({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": description,
                        "parameters": parameters
                    }
                })
            })
            .collect(),
    )
}

fn safe_project_path(root: &Path, relative: &str) -> Result<PathBuf, String> {
    let candidate = Path::new(relative);
    if candidate.is_absolute() {
        return Err(format!(
            "Path '{}' must be relative to the project root",
            relative
        ));
    }
    let mut normalized = PathBuf::new();
    for component in candidate.components() {
        match component {
            Component::Normal(part) => normalized.push(part),
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    return Err(format!(
                        "Path traversal is not allowed outside the project root: {relative}"
                    ));
                }
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(format!("Absolute paths are not allowed: {relative}"));
            }
        }
    }
    if normalized.as_os_str().is_empty() {
        normalized.push(".");
    }
    let root_canonical = fs::canonicalize(root)
        .map_err(|error| format!("Project root '{}' is unavailable: {error}", root.display()))?;
    let target = root_canonical.join(&normalized);
    if target.exists() {
        let canonical = fs::canonicalize(&target)
            .map_err(|error| format!("Could not resolve '{}': {error}", target.display()))?;
        if !canonical.starts_with(&root_canonical) {
            return Err(format!("Path escapes the project root: {relative}"));
        }
        return Ok(canonical);
    }
    let parent = target.parent().unwrap_or(&root_canonical);
    if parent.exists() {
        let canonical_parent = fs::canonicalize(parent)
            .map_err(|error| format!("Could not resolve '{}': {error}", parent.display()))?;
        if !canonical_parent.starts_with(&root_canonical) {
            return Err(format!("Path escapes the project root: {relative}"));
        }
    }
    Ok(target)
}

fn required_str<'a>(arguments: &'a Value, key: &str) -> Result<&'a str, String> {
    arguments
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("Missing string argument '{key}'"))
}

fn syntax_check_lua(source: &str) -> Result<(), String> {
    let lua = mlua::Lua::new();
    lua.load(source)
        .into_function()
        .map(|_| ())
        .map_err(|error| format!("{error}"))
}

fn with_lua_status(path: &Path, source: &str, message: String) -> String {
    if path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("lua"))
    {
        match syntax_check_lua(source) {
            Ok(()) => format!("{message}\nLua syntax: OK"),
            Err(error) => format!("{message}\nLua syntax: ERROR: {error}"),
        }
    } else {
        message
    }
}

fn walk_files(root: &Path, current: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 24 {
        return;
    }
    let Ok(entries) = fs::read_dir(current) else {
        return;
    };
    let mut entries: Vec<_> = entries.flatten().collect();
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if path.is_dir() {
            if matches!(name.as_ref(), ".git" | ".svn" | "target" | "node_modules") {
                continue;
            }
            walk_files(root, &path, depth + 1, out);
        } else if path.is_file() {
            let _ = root;
            out.push(path);
        }
    }
}

/// Execute one structured agent tool call. All file paths are sandboxed to
/// `project_root`; `scene_summary` is returned by `inspect_scene`.
pub fn execute_agent_tool(
    project_root: &Path,
    name: &str,
    arguments: &Value,
    scene_summary: Option<&str>,
) -> Result<String, String> {
    match name {
        "list_directory" => {
            let path = required_str(arguments, "path").unwrap_or(".");
            let target = safe_project_path(project_root, path)?;
            if !target.is_dir() {
                return Err(format!("'{}' is not a directory", target.display()));
            }
            let mut entries: Vec<_> = fs::read_dir(&target)
                .map_err(|error| format!("Could not list '{}': {error}", target.display()))?
                .flatten()
                .collect();
            entries.sort_by_key(|entry| entry.file_name());
            let mut lines = vec![format!("Directory: {path}")];
            for entry in entries {
                let metadata = entry.metadata().ok();
                let is_dir = metadata.as_ref().is_some_and(|meta| meta.is_dir());
                let size = metadata.as_ref().map(|meta| meta.len()).unwrap_or(0);
                let suffix = if is_dir {
                    "/".to_owned()
                } else {
                    format!("  ({size} bytes)")
                };
                lines.push(format!(
                    "{}{}{}",
                    if is_dir { "[dir] " } else { "[file] " },
                    entry.file_name().to_string_lossy(),
                    suffix
                ));
            }
            Ok(lines.join("\n"))
        }
        "read_file" => {
            let path = required_str(arguments, "path")?;
            let target = safe_project_path(project_root, path)?;
            let source = fs::read_to_string(&target)
                .map_err(|error| format!("Could not read '{path}': {error}"))?;
            let mut out = String::new();
            for (index, line) in source.lines().enumerate() {
                out.push_str(&format!("{:>5}: {line}\n", index + 1));
            }
            Ok(out)
        }
        "write_file" => {
            let path = required_str(arguments, "path")?;
            let content = required_str(arguments, "content")?;
            let target = safe_project_path(project_root, path)?;
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)
                    .map_err(|error| format!("Could not create '{}': {error}", parent.display()))?;
            }
            fs::write(&target, content)
                .map_err(|error| format!("Could not write '{path}': {error}"))?;
            Ok(with_lua_status(
                &target,
                content,
                format!("Wrote {path} ({} bytes)", content.len()),
            ))
        }
        "edit_file" => {
            let path = required_str(arguments, "path")?;
            let old_text = required_str(arguments, "old_text")?;
            let new_text = required_str(arguments, "new_text")?;
            let target = safe_project_path(project_root, path)?;
            let source = fs::read_to_string(&target)
                .map_err(|error| format!("Could not read '{path}': {error}"))?;
            if !source.contains(old_text) {
                return Err(format!("old_text was not found in {path}"));
            }
            let updated = source.replacen(old_text, new_text, 1);
            fs::write(&target, &updated)
                .map_err(|error| format!("Could not write '{path}': {error}"))?;
            Ok(with_lua_status(
                &target,
                &updated,
                format!("Edited {path} ({} bytes)", updated.len()),
            ))
        }
        "search_files" => {
            let query = required_str(arguments, "query")?;
            if query.is_empty() {
                return Err("search query must not be empty".to_owned());
            }
            let extension = arguments
                .get("file_extension")
                .and_then(Value::as_str)
                .map(|value| value.trim_start_matches('.').to_ascii_lowercase())
                .filter(|value| !value.is_empty());
            let root = fs::canonicalize(project_root)
                .map_err(|error| format!("Project root unavailable: {error}"))?;
            let mut files = Vec::new();
            walk_files(&root, &root, 0, &mut files);
            let mut matches = Vec::new();
            for file in files {
                if let Some(extension) = &extension {
                    let matches_extension = file
                        .extension()
                        .and_then(|value| value.to_str())
                        .is_some_and(|value| value.eq_ignore_ascii_case(extension));
                    if !matches_extension {
                        continue;
                    }
                }
                let Ok(source) = fs::read_to_string(&file) else {
                    continue;
                };
                for (line_index, line) in source.lines().enumerate() {
                    if line.contains(query) {
                        let relative = file.strip_prefix(&root).unwrap_or(&file);
                        let relative = relative.to_string_lossy().replace('\\', "/");
                        matches.push(format!("{}:{}: {}", relative, line_index + 1, line.trim()));
                        if matches.len() >= 200 {
                            break;
                        }
                    }
                }
                if matches.len() >= 200 {
                    break;
                }
            }
            if matches.is_empty() {
                Ok("No matches found.".to_owned())
            } else {
                Ok(matches.join("\n"))
            }
        }
        "inspect_scene" | "inspect_active_scene" => Ok(scene_summary
            .map(str::to_owned)
            .unwrap_or_else(|| "No active scene is available.".to_owned())),
        other => Err(format!(
            "Unknown tool '{other}'. Available tools: {}",
            AGENT_TOOL_NAMES.join(", ")
        )),
    }
}

/// Callback used by the AI Agent to execute a Lua dry run against a cloned
/// scene. The editor wires this to `nuts_scripting::run_script_sandbox`.
pub type AgentSandboxRunner =
    Arc<dyn Fn(&Scene, &str, Option<&str>, u32) -> Result<String, String> + Send + Sync>;

/// Mutable tool session used by the background agent worker.
///
/// The session owns a cloned scene, so ECS tools and Lua sandbox runs never
/// mutate the editor scene from the worker thread. The UI applies snapshots
/// emitted by the worker between tool rounds.
pub struct AgentToolSession {
    project_root: PathBuf,
    scene: Option<Scene>,
    scene_summary: Option<String>,
    console_errors: Vec<String>,
    sandbox_runner: Option<AgentSandboxRunner>,
    scene_changed: bool,
    changed_paths: Vec<String>,
    file_updates: Vec<(String, String)>,
}

impl AgentToolSession {
    pub fn new(
        project_root: PathBuf,
        scene: Option<Scene>,
        scene_summary: Option<String>,
        console_errors: Vec<String>,
        sandbox_runner: Option<AgentSandboxRunner>,
    ) -> Self {
        let scene_summary = scene.as_ref().map(summarize_scene).or(scene_summary);
        Self {
            project_root,
            scene,
            scene_summary,
            console_errors,
            sandbox_runner,
            scene_changed: false,
            changed_paths: Vec::new(),
            file_updates: Vec::new(),
        }
    }

    pub fn execute(&mut self, name: &str, arguments: &Value) -> Result<String, String> {
        match name {
            "write_file" => self.write_file(arguments),
            "edit_file" => self.edit_file(arguments),
            "test_script_in_sandbox" => self.test_script_in_sandbox(arguments),
            "create_scene_entity" => self.create_scene_entity(arguments),
            "configure_entity_component" => self.configure_entity_component(arguments),
            "attach_script_to_entity" => self.attach_script_to_entity(arguments),
            "read_console_errors" => {
                let limit = arguments
                    .get("limit")
                    .and_then(Value::as_u64)
                    .unwrap_or(20)
                    .clamp(1, 200) as usize;
                if self.console_errors.is_empty() {
                    Ok("No console errors or warnings are available.".to_owned())
                } else {
                    let start = self.console_errors.len().saturating_sub(limit);
                    Ok(self.console_errors[start..].join("\n"))
                }
            }
            _ => execute_agent_tool(
                &self.project_root,
                name,
                arguments,
                self.scene_summary.as_deref(),
            ),
        }
    }

    pub fn scene_summary(&self) -> Option<&str> {
        self.scene_summary.as_deref()
    }

    pub fn take_scene_snapshot(&mut self) -> Option<SceneData> {
        if !self.scene_changed {
            return None;
        }
        self.scene_changed = false;
        self.scene.as_ref().map(Scene::snapshot)
    }

    pub fn take_changed_paths(&mut self) -> Vec<String> {
        std::mem::take(&mut self.changed_paths)
    }

    pub fn take_file_updates(&mut self) -> Vec<(String, String)> {
        std::mem::take(&mut self.file_updates)
    }

    fn refresh_scene_summary(&mut self) {
        if let Some(scene) = self.scene.as_ref() {
            self.scene_summary = Some(summarize_scene(scene));
        }
    }

    fn scene(&self) -> Result<&Scene, String> {
        self.scene
            .as_ref()
            .ok_or_else(|| "No active scene is available for this tool.".to_owned())
    }

    fn scene_mut(&mut self) -> Result<&mut Scene, String> {
        self.scene
            .as_mut()
            .ok_or_else(|| "No active scene is available for this tool.".to_owned())
    }

    fn run_sandbox(
        &self,
        script_path: &str,
        target: Option<&str>,
        frames: u32,
    ) -> Result<String, String> {
        let runner = self
            .sandbox_runner
            .as_ref()
            .ok_or_else(|| "The headless Lua sandbox is not available.".to_owned())?;
        let scene = self.scene()?;
        let resolved = if Path::new(script_path).is_absolute() {
            PathBuf::from(script_path)
        } else {
            self.project_root.join(script_path)
        };
        runner(scene, &resolved.to_string_lossy(), target, frames)
    }

    fn write_file(&mut self, arguments: &Value) -> Result<String, String> {
        let path = required_str(arguments, "path")?;
        let content = required_str(arguments, "content")?;
        let target = safe_project_path(&self.project_root, path)?;
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| format!("Could not create '{}': {error}", parent.display()))?;
        }
        let previous = fs::read_to_string(&target).unwrap_or_default();
        fs::write(&target, content)
            .map_err(|error| format!("Could not write '{path}': {error}"))?;
        self.changed_paths.push(path.to_owned());
        if previous != content {
            self.file_updates.push((path.replace('\\', "/"), previous));
        }
        let mut message = with_lua_status(
            &target,
            content,
            format!("Wrote {path} ({} bytes)", content.len()),
        );
        if is_lua_path(&target) {
            match self.run_sandbox(path, None, 5) {
                Ok(report) => {
                    message.push('\n');
                    message.push_str(&report);
                }
                Err(error) => return Err(format!("{message}\n{error}")),
            }
        }
        Ok(message)
    }

    fn edit_file(&mut self, arguments: &Value) -> Result<String, String> {
        let path = required_str(arguments, "path")?;
        let old_text = required_str(arguments, "old_text")?;
        let new_text = required_str(arguments, "new_text")?;
        let target = safe_project_path(&self.project_root, path)?;
        let source = fs::read_to_string(&target)
            .map_err(|error| format!("Could not read '{path}': {error}"))?;
        if !source.contains(old_text) {
            return Err(format!("old_text was not found in {path}"));
        }
        let updated = source.replacen(old_text, new_text, 1);
        fs::write(&target, &updated)
            .map_err(|error| format!("Could not write '{path}': {error}"))?;
        self.changed_paths.push(path.to_owned());
        if source != updated {
            self.file_updates.push((path.replace('\\', "/"), source));
        }
        let mut message = with_lua_status(
            &target,
            &updated,
            format!("Edited {path} ({} bytes)", updated.len()),
        );
        if is_lua_path(&target) {
            match self.run_sandbox(path, None, 5) {
                Ok(report) => {
                    message.push('\n');
                    message.push_str(&report);
                }
                Err(error) => return Err(format!("{message}\n{error}")),
            }
        }
        Ok(message)
    }

    fn test_script_in_sandbox(&self, arguments: &Value) -> Result<String, String> {
        let script_path = required_str(arguments, "script_path")?;
        let target = arguments
            .get("target_entity_id_or_name")
            .and_then(Value::as_str);
        let frames = arguments
            .get("frames")
            .and_then(Value::as_u64)
            .unwrap_or(5)
            .clamp(1, 120) as u32;
        self.run_sandbox(script_path, target, frames)
    }

    fn create_scene_entity(&mut self, arguments: &Value) -> Result<String, String> {
        let name = required_str(arguments, "name")?.trim();
        if name.is_empty() {
            return Err("Entity name must not be empty.".to_owned());
        }
        let position = arguments
            .get("position")
            .and_then(parse_vec3_value)
            .unwrap_or(Vec3::ZERO);
        let scale = arguments
            .get("scale")
            .and_then(parse_vec3_value)
            .unwrap_or(Vec3::ONE);
        let primitive_name = arguments
            .get("primitive")
            .and_then(Value::as_str)
            .unwrap_or("Cube");
        let (primitive, approximated) = primitive_from_name(primitive_name);
        let tag = arguments
            .get("tag")
            .and_then(Value::as_str)
            .unwrap_or("Untagged");
        let script_path = arguments.get("script_path").and_then(Value::as_str);
        let scene = self.scene_mut()?;
        let id = scene.create_entity(
            name,
            Transform {
                position,
                scale,
                ..Transform::default()
            },
        );
        scene.insert_component(id, MeshRenderer::new(primitive, [0.68, 0.74, 0.86, 1.0]));
        let mut info = GameObjectInfo::default();
        info.tag = tag.to_owned();
        scene.insert_component(id, info);
        if let Some(path) = script_path {
            attach_script_internal(scene, id, path)?;
        }
        scene.update_world_transforms();
        self.scene_changed = true;
        self.refresh_scene_summary();
        let suffix = if approximated {
            format!(
                " ({primitive_name} approximated with {})",
                primitive.label()
            )
        } else {
            String::new()
        };
        Ok(format!(
            "Created entity #{id} \"{name}\" at ({:.2}, {:.2}, {:.2}) with MeshRenderer{suffix}",
            position.x, position.y, position.z
        ))
    }

    fn configure_entity_component(&mut self, arguments: &Value) -> Result<String, String> {
        let target_name = required_str(arguments, "entity_id_or_name")?;
        let component = required_str(arguments, "component")?
            .trim()
            .to_ascii_lowercase();
        let raw_settings = arguments
            .get("settings_json")
            .and_then(Value::as_str)
            .unwrap_or("{}");
        let settings: Value = serde_json::from_str(raw_settings)
            .map_err(|error| format!("settings_json is not valid JSON: {error}"))?;
        let scene = self.scene_mut()?;
        let id = resolve_entity(scene, target_name)
            .ok_or_else(|| format!("Entity '{target_name}' was not found."))?;
        match component.as_str() {
            "transform" => {
                let mut transform = read_transform(scene, id);
                apply_transform_settings(&mut transform, &settings);
                scene.insert_component(id, transform);
            }
            "rigidbody" | "rigid body" => {
                let mut body = read_component::<RigidBody>(scene, id).unwrap_or_default();
                if let Some(kind) = settings
                    .get("body_type")
                    .or_else(|| settings.get("type"))
                    .and_then(Value::as_str)
                {
                    body = RigidBody::new(body_type_from_name(kind));
                }
                if let Some(mass) = number_field(&settings, &["mass"]) {
                    body.mass = mass.max(0.0);
                }
                if let Some(value) = settings.get("use_gravity").and_then(Value::as_bool) {
                    body.use_gravity = value;
                }
                if let Some(value) = settings.get("is_kinematic").and_then(Value::as_bool) {
                    body.is_kinematic = value;
                    body.sync_body_type();
                }
                scene.insert_component(id, body);
            }
            "collider" => {
                let mut collider = read_component::<Collider>(scene, id).unwrap_or_default();
                if let Some(shape) = settings.get("shape").and_then(Value::as_str) {
                    let shape = shape.to_ascii_lowercase();
                    collider.shape = if shape.contains("sphere") {
                        ColliderShape::sphere_with(
                            number_field(&settings, &["radius"])
                                .unwrap_or(0.5)
                                .max(0.01),
                        )
                    } else if shape.contains("capsule") {
                        ColliderShape::capsule_with(
                            number_field(&settings, &["radius"])
                                .unwrap_or(0.5)
                                .max(0.01),
                            number_field(&settings, &["half_height"]).unwrap_or(0.5),
                        )
                    } else if shape.contains("mesh") {
                        ColliderShape::Mesh
                    } else {
                        ColliderShape::box_with(
                            settings
                                .get("half_extents")
                                .and_then(parse_vec3_value)
                                .unwrap_or(Vec3::splat(0.5)),
                        )
                    };
                }
                if let Some(value) = settings.get("is_trigger").and_then(Value::as_bool) {
                    collider.is_trigger = value;
                }
                scene.insert_component(id, collider);
            }
            "light" => {
                let mut light = read_component::<LightComponent>(scene, id).unwrap_or_default();
                match settings
                    .get("kind")
                    .or_else(|| settings.get("type"))
                    .and_then(Value::as_str)
                    .map(str::to_ascii_lowercase)
                    .as_deref()
                {
                    Some("point") => {
                        light = LightComponent::point(
                            number_field(&settings, &["range"]).unwrap_or(8.0),
                        )
                    }
                    Some("spot") => {
                        light = LightComponent::spot(
                            number_field(&settings, &["range"]).unwrap_or(10.0),
                            number_field(&settings, &["inner_angle", "inner_angle_deg"])
                                .unwrap_or(20.0),
                            number_field(&settings, &["outer_angle", "outer_angle_deg"])
                                .unwrap_or(35.0),
                        )
                    }
                    Some("directional") | Some("sun") => light = LightComponent::directional(),
                    _ => {}
                }
                if let Some(intensity) = number_field(&settings, &["intensity"]) {
                    light.intensity = intensity.max(0.0);
                }
                if let Some(color) = settings.get("color").and_then(parse_color_value) {
                    light.color = color;
                }
                scene.insert_component(id, light);
            }
            "camera" => {
                let mut camera = read_component::<CameraComponent>(scene, id).unwrap_or_default();
                let near = number_field(&settings, &["near"]).unwrap_or(0.1);
                let far = number_field(&settings, &["far"]).unwrap_or(20000.0);
                if let Some(fov) = number_field(&settings, &["fov", "fov_y", "fov_deg"]) {
                    camera.projection = ProjectionMode::Perspective {
                        fov_y: fov.clamp(1.0, 179.0).to_radians(),
                        near,
                        far,
                    };
                }
                let make_main = settings
                    .get("is_main")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                scene.insert_component(id, camera);
                if make_main {
                    scene.set_camera_main(id, true);
                }
            }
            "luascript" | "lua script" | "script" => {
                let script_path = settings
                    .get("script_path")
                    .or_else(|| settings.get("path"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| "LuaScript settings need script_path.".to_owned())?;
                attach_script_internal(scene, id, script_path)?;
                if let Some(enabled) = settings.get("enabled").and_then(Value::as_bool) {
                    let mut scripts = scene.scripts_of(id);
                    if let Some(script) = scripts.last_mut() {
                        script.enabled = enabled;
                    }
                    scene.set_entity_scripts(id, scripts);
                }
            }
            other => return Err(format!("Unsupported component '{other}'.")),
        }
        scene.update_world_transforms();
        self.scene_changed = true;
        self.refresh_scene_summary();
        Ok(format!("Configured {component} on entity #{id}"))
    }

    fn attach_script_to_entity(&mut self, arguments: &Value) -> Result<String, String> {
        let target_name = required_str(arguments, "entity_id_or_name")?;
        let script_path = required_str(arguments, "script_path")?;
        let scene = self.scene_mut()?;
        let id = resolve_entity(scene, target_name)
            .ok_or_else(|| format!("Entity '{target_name}' was not found."))?;
        attach_script_internal(scene, id, script_path)?;
        scene.update_world_transforms();
        self.scene_changed = true;
        self.refresh_scene_summary();
        Ok(format!("Attached {script_path} to entity #{id}"))
    }
}

/// Execute one tool against an existing mutable scene.
///
/// Used by editor-side tests and integrations that already own the active
/// scene. The scene is moved into the session and restored afterwards.
pub fn execute_agent_tool_with_scene(
    project_root: &Path,
    name: &str,
    arguments: &Value,
    scene: &mut Scene,
    console_errors: &[String],
    sandbox_runner: Option<AgentSandboxRunner>,
) -> Result<String, String> {
    let owned = std::mem::take(scene);
    let mut session = AgentToolSession::new(
        project_root.to_owned(),
        Some(owned),
        None,
        console_errors.to_vec(),
        sandbox_runner,
    );
    let result = session.execute(name, arguments);
    if let Some(restored) = session.scene.take() {
        *scene = restored;
    }
    result
}

fn is_lua_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("lua"))
}

fn resolve_entity(scene: &Scene, value: &str) -> Option<EntityId> {
    value
        .parse::<u64>()
        .ok()
        .map(EntityId)
        .filter(|id| scene.find_by_id(*id).is_some())
        .or_else(|| scene.find_by_name(value))
}

fn attach_script_internal(
    scene: &mut Scene,
    id: EntityId,
    script_path: &str,
) -> Result<(), String> {
    if script_path.trim().is_empty() {
        return Err("script_path must not be empty.".to_owned());
    }
    let mut scripts = scene.scripts_of(id);
    scripts.push(LuaScript {
        script_path: script_path.to_owned(),
        enabled: true,
        ..LuaScript::default()
    });
    if scene.set_entity_scripts(id, scripts) {
        Ok(())
    } else {
        Err(format!("Entity #{id} was not found."))
    }
}

fn parse_vec3_value(value: &Value) -> Option<Vec3> {
    if let Some(array) = value.as_array() {
        if array.len() >= 3 {
            return Some(Vec3::new(
                array[0].as_f64()? as f32,
                array[1].as_f64()? as f32,
                array[2].as_f64()? as f32,
            ));
        }
    }
    if let Some(object) = value.as_object() {
        return Some(Vec3::new(
            object.get("x")?.as_f64()? as f32,
            object.get("y")?.as_f64()? as f32,
            object.get("z")?.as_f64()? as f32,
        ));
    }
    None
}

fn parse_color_value(value: &Value) -> Option<[f32; 3]> {
    let array = value.as_array()?;
    if array.len() < 3 {
        return None;
    }
    Some([
        array[0].as_f64()? as f32,
        array[1].as_f64()? as f32,
        array[2].as_f64()? as f32,
    ])
}

fn number_field(value: &Value, names: &[&str]) -> Option<f32> {
    names
        .iter()
        .find_map(|name| value.get(*name).and_then(Value::as_f64))
        .map(|number| number as f32)
}

fn primitive_from_name(name: &str) -> (PrimitiveKind, bool) {
    match name.trim().to_ascii_lowercase().as_str() {
        "cube" | "box" => (PrimitiveKind::Cube, false),
        "plane" | "quad" => (PrimitiveKind::Plane, false),
        "sprite" | "spritequad" => (PrimitiveKind::SpriteQuad, false),
        "sphere" | "capsule" | "cylinder" => (PrimitiveKind::Cube, true),
        _ => (PrimitiveKind::Cube, true),
    }
}

fn body_type_from_name(name: &str) -> BodyType {
    match name.trim().to_ascii_lowercase().as_str() {
        "static" | "fixed" => BodyType::Static,
        "kinematic" => BodyType::Kinematic,
        _ => BodyType::Dynamic,
    }
}

fn read_component<T: Clone + Send + Sync + 'static>(scene: &Scene, id: EntityId) -> Option<T> {
    let entity = scene.find_by_id(id)?;
    scene
        .world()
        .get::<&T>(entity)
        .ok()
        .map(|value| (*value).clone())
}

fn read_transform(scene: &Scene, id: EntityId) -> Transform {
    read_component::<Transform>(scene, id).unwrap_or_default()
}

fn apply_transform_settings(transform: &mut Transform, settings: &Value) {
    if let Some(position) = settings
        .get("position")
        .or_else(|| settings.get("local_position"))
        .and_then(parse_vec3_value)
    {
        transform.position = position;
    }
    if let Some(rotation) = settings
        .get("rotation")
        .or_else(|| settings.get("euler"))
        .and_then(parse_vec3_value)
    {
        transform.rotation_euler_deg = rotation;
    }
    if let Some(scale) = settings
        .get("scale")
        .or_else(|| settings.get("local_scale"))
        .and_then(parse_vec3_value)
    {
        transform.scale = scale;
    }
}

/// Build a compact project + active-scene symbol map for the agent system prompt.
pub fn build_project_symbol_map(project_root: &Path, scene: &Scene) -> String {
    let mut out = String::from("PROJECT SYMBOL MAP\nScripts:\n");
    let scripts_root = project_root.join("assets/scripts");
    let mut files = Vec::new();
    if scripts_root.is_dir() {
        walk_files(&scripts_root, &scripts_root, 0, &mut files);
    }
    for file in files {
        if !is_lua_path(&file) {
            continue;
        }
        let Ok(source) = fs::read_to_string(&file) else {
            continue;
        };
        let mut functions = Vec::new();
        let mut signals = Vec::new();
        for line in source.lines() {
            let trimmed = line.trim();
            let function = trimmed
                .strip_prefix("local function ")
                .or_else(|| trimmed.strip_prefix("function "));
            if let Some(rest) = function {
                if let Some(name) = rest.split('(').next().map(str::trim) {
                    if !name.is_empty() && !functions.iter().any(|item| item == name) {
                        functions.push(name.to_owned());
                    }
                }
            }
            for marker in ["Events.on", "Events.emit", "Events.Once"] {
                if let Some(signal) = quoted_after(trimmed, marker) {
                    if !signals.iter().any(|item| item == &signal) {
                        signals.push(signal);
                    }
                }
            }
        }
        let relative = file.strip_prefix(project_root).unwrap_or(&file);
        out.push_str(&format!(
            "- {}: functions=[{}] signals=[{}]\n",
            relative.to_string_lossy().replace('\\', "/"),
            functions.join(", "),
            signals.join(", ")
        ));
    }
    out.push_str("Scene entities:\n");
    for id in scene.entity_ids() {
        let Some(entity) = scene.find_by_id(id) else {
            continue;
        };
        let name = scene.name_of(id).unwrap_or_else(|| format!("Entity #{id}"));
        let tag = scene
            .game_object_info(id)
            .map(|info| info.tag)
            .unwrap_or_else(|| "Untagged".to_owned());
        let mut components = Vec::new();
        let world = scene.world();
        for (component, label) in [
            (world.get::<&Transform>(entity).is_ok(), "Transform"),
            (world.get::<&MeshRenderer>(entity).is_ok(), "MeshRenderer"),
            (world.get::<&CameraComponent>(entity).is_ok(), "Camera"),
            (world.get::<&LightComponent>(entity).is_ok(), "Light"),
            (world.get::<&RigidBody>(entity).is_ok(), "Rigidbody"),
            (world.get::<&Collider>(entity).is_ok(), "Collider"),
            (
                world.get::<&CharacterComponent>(entity).is_ok(),
                "Character",
            ),
            (world.get::<&AnimatorComponent>(entity).is_ok(), "Animator"),
            (
                world.get::<&ParticleEmitter>(entity).is_ok(),
                "ParticleEmitter",
            ),
            (world.get::<&TerrainComponent>(entity).is_ok(), "Terrain"),
            (world.get::<&crate::WaterComponent>(entity).is_ok(), "Water"),
        ] {
            if component {
                components.push(label);
            }
        }
        let scripts = scene
            .scripts_of(id)
            .into_iter()
            .map(|script| script.script_path)
            .collect::<Vec<_>>();
        if !scripts.is_empty() {
            components.push("LuaScript");
        }
        out.push_str(&format!(
            "- #{id} \"{name}\" tag={tag} components=[{}] scripts=[{}]\n",
            components.join(", "),
            scripts.join(", ")
        ));
    }
    if out.chars().count() > 6_000 {
        out = out.chars().take(6_000).collect();
        out.push_str("\n...[symbol map truncated]");
    }
    out
}

fn quoted_after(source: &str, marker: &str) -> Option<String> {
    let start = source.find(marker)? + marker.len();
    let rest = &source[start..];
    let quote = rest.find(|character| character == '"' || character == '\'')?;
    let quote_char = rest[quote..].chars().next()?;
    let after = &rest[quote + 1..];
    let end = after.find(quote_char)?;
    Some(after[..end].to_owned())
}

/// Compact, model-readable summary of the active scene.
pub fn summarize_scene(scene: &Scene) -> String {
    let world = scene.world();
    let mut out = format!("Active scene: {} entities\n", scene.entity_count());
    for id in scene.entity_ids() {
        let Some(entity) = scene.find_by_id(id) else {
            continue;
        };
        let name = world
            .get::<&Name>(entity)
            .map(|name| name.0.clone())
            .unwrap_or_else(|_| format!("Entity #{id}"));
        let mut components = Vec::new();
        if world.get::<&Transform>(entity).is_ok() {
            components.push("Transform");
        }
        if world.get::<&MeshRenderer>(entity).is_ok() {
            components.push("MeshRenderer");
        }
        if let Ok(camera) = world.get::<&CameraComponent>(entity) {
            components.push(if camera.is_main {
                "CameraComponent(main)"
            } else {
                "CameraComponent"
            });
        }
        if world.get::<&LightComponent>(entity).is_ok() {
            components.push("LightComponent");
        }
        if world.get::<&RigidBody>(entity).is_ok() {
            components.push("RigidBody");
        }
        if world.get::<&Collider>(entity).is_ok() {
            components.push("Collider");
        }
        if world.get::<&CharacterComponent>(entity).is_ok() {
            components.push("CharacterComponent");
        }
        if world.get::<&ParticleEmitter>(entity).is_ok() {
            components.push("ParticleEmitter");
        }
        if world.get::<&TerrainComponent>(entity).is_ok() {
            components.push("TerrainComponent");
        }
        if world.get::<&crate::WaterComponent>(entity).is_ok() {
            components.push("WaterComponent");
        }
        if world.get::<&RectTransform>(entity).is_ok() {
            components.push("RectTransform");
        }
        if world.get::<&UiCanvas>(entity).is_ok() {
            components.push("UiCanvas");
        }
        if world.get::<&UiImage>(entity).is_ok() {
            components.push("UiImage");
        }
        if world.get::<&UiText>(entity).is_ok() {
            components.push("UiText");
        }
        if world.get::<&UiButton>(entity).is_ok() {
            components.push("UiButton");
        }
        if world.get::<&UiSlider>(entity).is_ok() {
            components.push("UiSlider");
        }
        if world.get::<&UiToggle>(entity).is_ok() {
            components.push("UiToggle");
        }
        if world.get::<&UiLayoutGroup>(entity).is_ok() {
            components.push("UiLayoutGroup");
        }
        if world.get::<&UiLayoutElement>(entity).is_ok() {
            components.push("UiLayoutElement");
        }
        if world.get::<&PostProcessVolume>(entity).is_ok() {
            components.push("PostProcessVolume");
        }
        let scripts = scene.scripts_of(id);
        if !scripts.is_empty() {
            components.push("LuaScript");
        }
        let position = world
            .get::<&Transform>(entity)
            .map(|transform| {
                let p = transform.position;
                format!(" pos=({:.2},{:.2},{:.2})", p.x, p.y, p.z)
            })
            .unwrap_or_default();
        out.push_str(&format!(
            "- #{id} \"{name}\"{}: {}\n",
            position,
            if components.is_empty() {
                "no components".to_owned()
            } else {
                components.join(", ")
            }
        ));
        for script in scripts {
            out.push_str(&format!(
                "    script: {} (enabled={})\n",
                script.script_path, script.enabled
            ));
        }
    }
    out
}

/// One provider-agnostic chat message.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_owned(),
            content: content.into(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_owned(),
            content: content.into(),
        }
    }
}

/// A tool invocation found in a native tool-call payload or XML block.
#[derive(Clone, Debug, PartialEq)]
pub struct AgentToolInvocation {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// One LLM API response after normalization.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatCompletion {
    pub content: String,
    pub tool_calls: Vec<AgentToolInvocation>,
    pub usage: TokenUsage,
    /// True when the provider leaked tool-call syntax into normal content but
    /// no invocation could be parsed from it.
    pub malformed_tool_syntax: bool,
    /// Model ID echoed by the provider. This is tracked silently for pricing
    /// and diagnostics; it is never appended to assistant chat messages.
    pub last_verified_model: Option<String>,
}

/// Extract the resolved model ID from a non-streaming chat response or SSE body.
pub fn parse_chat_completion_model(body: &str) -> Option<String> {
    if let Ok(value) = serde_json::from_str::<Value>(body) {
        if let Some(model) = verified_model_from_value(&value) {
            return Some(model);
        }
    }
    for line in body.lines() {
        let Some(data) = line.trim().strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<Value>(data) {
            if let Some(model) = verified_model_from_value(&value) {
                return Some(model);
            }
        }
    }
    None
}

fn verified_model_from_value(value: &Value) -> Option<String> {
    value
        .get("model")
        .or_else(|| value.get("modelVersion"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .map(str::to_owned)
}

/// Request one completion. This is synchronous; call it on a worker thread.
#[allow(clippy::too_many_arguments)]
pub fn chat_completion(
    provider: AiProvider,
    api_key: &str,
    custom_base_url: Option<&str>,
    model: &AiModelInfo,
    system_prompt: &str,
    messages: &[ChatMessage],
    include_tools: bool,
) -> Result<ChatCompletion, String> {
    if provider.requires_api_key() && api_key.trim().is_empty() {
        return Err(format!("{} requires an API key", provider.label()));
    }
    let base = custom_base_url
        .filter(|value| !value.trim().is_empty())
        .unwrap_or(provider.base_url())
        .trim_end_matches('/')
        .to_owned();
    match provider {
        AiProvider::Anthropic => chat_anthropic(
            &base,
            api_key,
            model,
            system_prompt,
            messages,
            include_tools,
        ),
        AiProvider::GoogleGemini => chat_gemini(
            &base,
            api_key,
            model,
            system_prompt,
            messages,
            include_tools,
        ),
        _ => {
            let result = chat_openai_compatible(
                provider,
                &base,
                api_key,
                model,
                system_prompt,
                messages,
                include_tools,
            );
            if result.is_err() && custom_base_url.is_none() {
                if let Some(fallback) = provider.kimi_china_fallback() {
                    return chat_openai_compatible(
                        provider,
                        fallback,
                        api_key,
                        model,
                        system_prompt,
                        messages,
                        include_tools,
                    );
                }
            }
            result
        }
    }
}

fn http_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(20))
        .timeout_read(Duration::from_secs(180))
        .timeout_write(Duration::from_secs(30))
        .build()
}

fn provider_http_error(context: &str, error: ureq::Error) -> String {
    match error {
        ureq::Error::Status(status, response) => {
            let body = response.into_string().unwrap_or_default();
            let body = truncate_agent_text(body.trim(), 800);
            if body.is_empty() {
                format!("{context} failed (HTTP {status})")
            } else {
                format!("{context} failed (HTTP {status}): {body}")
            }
        }
        other => format!("{context} failed: {other}"),
    }
}

fn tool_names_in_system() -> String {
    AGENT_TOOL_NAMES.join(", ")
}

fn usage_from_json(provider: AiProvider, usage: Option<&Value>) -> Option<TokenUsage> {
    let usage = usage?;
    let number = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or(0);
    let (prompt, cached) = match provider {
        AiProvider::Anthropic => {
            let read = number("cache_read_input_tokens");
            let created = number("cache_creation_input_tokens");
            (number("input_tokens") + read + created, read)
        }
        AiProvider::GoogleGemini => (
            number("promptTokenCount"),
            number("cachedContentTokenCount"),
        ),
        _ => (
            number("prompt_tokens"),
            usage
                .get("cached_tokens")
                .and_then(Value::as_u64)
                .or_else(|| usage.get("prompt_cache_hit_tokens").and_then(Value::as_u64))
                .or_else(|| {
                    usage
                        .get("prompt_tokens_details")
                        .and_then(|details| details.get("cached_tokens"))
                        .and_then(Value::as_u64)
                })
                .unwrap_or(0),
        ),
    };
    let completion = match provider {
        AiProvider::Anthropic => number("output_tokens"),
        AiProvider::GoogleGemini => number("candidatesTokenCount"),
        _ => number("completion_tokens"),
    };
    (prompt > 0 || completion > 0).then_some(TokenUsage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        cached_tokens: cached,
    })
}

fn estimated_usage(prompt_text: &str, completion_text: &str) -> TokenUsage {
    TokenUsage::estimated(prompt_text, completion_text)
}

fn openai_tools() -> Value {
    agent_tool_definitions()
}

fn chat_openai_compatible(
    provider: AiProvider,
    base: &str,
    api_key: &str,
    model: &AiModelInfo,
    system_prompt: &str,
    messages: &[ChatMessage],
    include_tools: bool,
) -> Result<ChatCompletion, String> {
    let mut request_messages = Vec::with_capacity(messages.len() + 1);
    request_messages.push(json!({ "role": "system", "content": system_prompt }));
    for message in messages {
        request_messages.push(json!({
            "role": message.role,
            "content": message.content
        }));
    }
    let native_tools = include_tools && supports_native_tools(provider, &model.id);
    let reasoning_model = {
        let id = model.id.to_ascii_lowercase();
        id.contains("reasoner")
            || id.starts_with("o1")
            || id.starts_with("o3")
            || id.starts_with("o4")
    };
    let mut payload = json!({
        "model": model.id,
        "messages": request_messages,
        "stream": false
    });
    if !reasoning_model {
        payload["temperature"] = json!(0.2);
    }
    if native_tools {
        payload["tools"] = openai_tools();
        payload["tool_choice"] = Value::String("auto".to_owned());
    }
    let tools_estimate = if native_tools {
        serde_json::to_string(&openai_tools()).unwrap_or_default()
    } else {
        String::new()
    };
    let prompt_estimate =
        serde_json::to_string(messages).unwrap_or_default() + system_prompt + &tools_estimate;
    let url = format!("{}/chat/completions", base.trim_end_matches('/'));
    let mut request = http_agent().post(&url);
    if !api_key.trim().is_empty() {
        request = request.set("Authorization", &format!("Bearer {}", api_key.trim()));
    }
    if provider == AiProvider::OpenRouter {
        request = request
            .set("HTTP-Referer", "https://nutsstudio.local")
            .set("X-Title", "NUTSSTUDIO Script IDE");
    }
    let response = request.send_json(payload).map_err(|error| {
        provider_http_error(&format!("{} chat request", provider.label()), error)
    })?;
    let value: Value = response.into_json().map_err(|error| {
        format!(
            "{} chat JSON could not be decoded: {error}",
            provider.label()
        )
    })?;
    if let Some(error) = value.get("error") {
        return Err(format!("{} API error: {error}", provider.label()));
    }
    let message = value
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("message"))
        .ok_or_else(|| {
            format!(
                "{} response is missing choices[0].message",
                provider.label()
            )
        })?;
    let mut content = message
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if content.trim().is_empty() {
        if let Some(reasoning) = message.get("reasoning_content").and_then(Value::as_str) {
            content = reasoning.to_owned();
        }
    }
    let mut calls = Vec::new();
    if let Some(tool_calls) = message.get("tool_calls").and_then(Value::as_array) {
        for (index, call) in tool_calls.iter().enumerate() {
            let function = call.get("function").unwrap_or(&Value::Null);
            let Some(name) = function.get("name").and_then(Value::as_str) else {
                continue;
            };
            let arguments = parse_arguments_value(function.get("arguments"));
            let id = call
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| format!("tool_{index}"));
            calls.push(AgentToolInvocation {
                id,
                name: name.to_owned(),
                arguments,
            });
        }
    }
    let raw_content = content.clone();
    let (content, xml_calls) = strip_xml_tool_calls(&content);
    let had_special_syntax = has_tool_syntax_marker(&raw_content);
    if calls.is_empty() {
        calls = xml_calls;
    }
    let malformed_tool_syntax = calls.is_empty() && had_special_syntax;
    let usage = usage_from_json(provider, value.get("usage"))
        .unwrap_or_else(|| estimated_usage(&prompt_estimate, &content));
    let last_verified_model = verified_model_from_value(&value);
    Ok(ChatCompletion {
        content,
        tool_calls: calls,
        usage,
        malformed_tool_syntax,
        last_verified_model,
    })
}

fn supports_native_tools(provider: AiProvider, model: &str) -> bool {
    if provider == AiProvider::OllamaLocal {
        return true;
    }
    let id = model.to_ascii_lowercase();
    !(id.contains("reasoner") || id.starts_with("o1"))
}

fn parse_arguments_value(value: Option<&Value>) -> Value {
    match value {
        Some(Value::String(text)) => {
            serde_json::from_str(text).unwrap_or_else(|_| json!({ "input": text }))
        }
        Some(value) => value.clone(),
        None => json!({}),
    }
}

/// Detect tool-call syntax that a provider leaked into normal text.
fn has_tool_syntax_marker(content: &str) -> bool {
    [
        "<tool_call>",
        "</tool_call>",
        "<|tool_calls|>",
        "<|/tool_calls|>",
        "<|tool_call|>",
        "<|/tool_call|>",
        "</|tool_calls|>",
        "</|tool_call|>",
        "<|DSML|",
    ]
    .iter()
    .any(|marker| content.contains(marker))
}

fn tool_invocation_from_value(
    value: &Value,
    prefix: &str,
    index: usize,
) -> Option<AgentToolInvocation> {
    let name = value
        .get("name")
        .or_else(|| value.get("tool"))
        .and_then(Value::as_str)?;
    Some(AgentToolInvocation {
        id: format!("{prefix}_{index}"),
        name: name.to_owned(),
        arguments: parse_arguments_value(
            value
                .get("arguments")
                .or_else(|| value.get("parameters"))
                .or_else(|| value.get("args")),
        ),
    })
}

fn parse_json_stream(body: &str) -> Vec<Value> {
    let mut values = Vec::new();
    let stream = serde_json::Deserializer::from_str(body).into_iter::<Value>();
    for value in stream {
        match value {
            Ok(Value::Array(items)) => values.extend(items),
            Ok(value) => values.push(value),
            Err(_) => break,
        }
    }
    values
}

fn extract_special_tool_calls(remaining: &mut String) -> Vec<AgentToolInvocation> {
    let mut calls = Vec::new();
    for (open, close) in [
        ("<|tool_calls|>", "<|/tool_calls|>"),
        ("<|tool_calls|>", "</|tool_calls|>"),
        ("<|tool_call|>", "<|/tool_call|>"),
        ("<|tool_call|>", "</|tool_call|>"),
        ("<|DSML|tool_calls|>", "<|/DSML|tool_calls|>"),
        ("<|DSML|tool_calls|>", "</|DSML|tool_calls|>"),
    ] {
        let mut search_from = 0;
        while let Some(relative_start) = remaining[search_from..].find(open) {
            let start = search_from + relative_start;
            let body_start = start + open.len();
            let end = remaining[body_start..]
                .find(close)
                .map(|offset| body_start + offset)
                .unwrap_or(remaining.len());
            let body = remaining[body_start..end].trim();
            for value in parse_json_stream(body) {
                if let Some(call) = tool_invocation_from_value(&value, "special", calls.len()) {
                    calls.push(call);
                }
            }
            let remove_end = (end + close.len()).min(remaining.len());
            remaining.replace_range(start..remove_end, "");
            search_from = start;
        }
    }
    calls
}

fn strip_xml_tool_calls(content: &str) -> (String, Vec<AgentToolInvocation>) {
    let mut remaining = content.to_owned();
    let mut calls = Vec::new();
    let open = "<tool_call>";
    let close = "</tool_call>";
    let mut index = 0;
    while let Some(start) = remaining[index..].find(open) {
        let start = index + start;
        let Some(relative_end) = remaining[start + open.len()..].find(close) else {
            break;
        };
        let end = start + open.len() + relative_end;
        let body = remaining[start + open.len()..end].trim();
        if let Ok(value) = serde_json::from_str::<Value>(body) {
            if let Some(name) = value.get("name").and_then(Value::as_str) {
                calls.push(AgentToolInvocation {
                    id: format!("xml_{}", calls.len()),
                    name: name.to_owned(),
                    arguments: parse_arguments_value(value.get("arguments")),
                });
            }
        }
        remaining.replace_range(start..end + close.len(), "");
        index = start;
    }
    let special_calls = extract_special_tool_calls(&mut remaining);
    if calls.is_empty() {
        calls = special_calls;
    }
    (
        strip_model_tool_artifacts(remaining.trim())
            .trim()
            .to_owned(),
        calls,
    )
}

/// Remove special-token tool syntax that some providers leak into text.
///
/// DeepSeek/Qwen-style models sometimes emit `<|tool_calls|>...` even though
/// the provider should have normalized it. Those bytes must never be rendered
/// as a normal assistant message; if the block is unclosed, drop the tail.
fn strip_model_tool_artifacts(content: &str) -> String {
    let mut remaining = content.to_owned();
    for (open, close) in [
        ("<|tool_calls|>", "<|/tool_calls|>"),
        ("<|tool_calls|>", "</|tool_calls|>"),
        ("<|tool_call|>", "<|/tool_call|>"),
        ("<|tool_call|>", "</|tool_call|>"),
        ("<|DSML|tool_calls|>", "<|/DSML|tool_calls|>"),
        ("<|DSML|tool_calls|>", "</|DSML|tool_calls|>"),
    ] {
        while let Some(start) = remaining.find(open) {
            if let Some(relative_end) = remaining[start + open.len()..].find(close) {
                let end = start + open.len() + relative_end + close.len();
                remaining.replace_range(start..end, "");
            } else {
                remaining.truncate(start);
                break;
            }
        }
    }
    for tag in [
        "<tool_call>",
        "</tool_call>",
        "<|tool_calls|>",
        "<|/tool_calls|>",
        "<|tool_call|>",
        "<|/tool_call|>",
        "<|DSML|tool_calls|>",
        "<|/DSML|tool_calls|>",
        "</|tool_calls|>",
        "</|tool_call|>",
        "</|DSML|tool_calls|>",
    ] {
        remaining = remaining.replace(tag, "");
    }
    remaining
}

fn chat_anthropic(
    base: &str,
    api_key: &str,
    model: &AiModelInfo,
    system_prompt: &str,
    messages: &[ChatMessage],
    include_tools: bool,
) -> Result<ChatCompletion, String> {
    let mut payload_messages = Vec::new();
    for message in messages {
        let role = if message.role == "assistant" {
            "assistant"
        } else {
            "user"
        };
        payload_messages.push(json!({ "role": role, "content": message.content }));
    }
    let native_tools = include_tools;
    let mut payload = json!({
        "model": model.id,
        "max_tokens": 8192,
        "system": system_prompt,
        "messages": payload_messages,
        "temperature": 0.2
    });
    if native_tools {
        let tools: Vec<Value> = agent_tool_definitions()
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|tool| {
                let function = tool.get("function")?;
                Some(json!({
                    "name": function.get("name")?.clone(),
                    "description": function.get("description")?.clone(),
                    "input_schema": function.get("parameters")?.clone()
                }))
            })
            .collect();
        payload["tools"] = Value::Array(tools);
    }
    let prompt_estimate = serde_json::to_string(messages).unwrap_or_default() + system_prompt;
    let url = format!("{}/messages", base.trim_end_matches('/'));
    let response = http_agent()
        .post(&url)
        .set("x-api-key", api_key.trim())
        .set("anthropic-version", "2023-06-01")
        .set("content-type", "application/json")
        .send_json(payload)
        .map_err(|error| provider_http_error("Anthropic chat request", error))?;
    let value: Value = response
        .into_json()
        .map_err(|error| format!("Anthropic chat JSON could not be decoded: {error}"))?;
    if let Some(error) = value.get("error") {
        return Err(format!("Anthropic API error: {error}"));
    }
    let mut content = String::new();
    let mut calls = Vec::new();
    if let Some(blocks) = value.get("content").and_then(Value::as_array) {
        for (index, block) in blocks.iter().enumerate() {
            match block.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(text) = block.get("text").and_then(Value::as_str) {
                        content.push_str(text);
                    }
                }
                Some("tool_use") => {
                    let Some(name) = block.get("name").and_then(Value::as_str) else {
                        continue;
                    };
                    calls.push(AgentToolInvocation {
                        id: block
                            .get("id")
                            .and_then(Value::as_str)
                            .map(str::to_owned)
                            .unwrap_or_else(|| format!("anthropic_tool_{index}")),
                        name: name.to_owned(),
                        arguments: block.get("input").cloned().unwrap_or_else(|| json!({})),
                    });
                }
                _ => {}
            }
        }
    }
    let raw_content = content.clone();
    let (content, xml_calls) = strip_xml_tool_calls(&content);
    let had_special_syntax = has_tool_syntax_marker(&raw_content);
    if calls.is_empty() {
        calls = xml_calls;
    }
    let malformed_tool_syntax = calls.is_empty() && had_special_syntax;
    let usage = usage_from_json(AiProvider::Anthropic, value.get("usage"))
        .unwrap_or_else(|| estimated_usage(&prompt_estimate, &content));
    let last_verified_model = verified_model_from_value(&value);
    Ok(ChatCompletion {
        content,
        tool_calls: calls,
        usage,
        malformed_tool_syntax,
        last_verified_model,
    })
}

fn gemini_schema(value: &Value) -> Value {
    match value {
        Value::Object(object) => {
            let mut result = serde_json::Map::new();
            for (key, value) in object {
                if key == "type" {
                    let kind = value
                        .as_str()
                        .map(|kind| kind.to_ascii_uppercase())
                        .unwrap_or_default();
                    result.insert(key.clone(), Value::String(kind));
                } else {
                    result.insert(key.clone(), gemini_schema(value));
                }
            }
            Value::Object(result)
        }
        Value::Array(values) => Value::Array(values.iter().map(gemini_schema).collect()),
        other => other.clone(),
    }
}

fn chat_gemini(
    base: &str,
    api_key: &str,
    model: &AiModelInfo,
    system_prompt: &str,
    messages: &[ChatMessage],
    include_tools: bool,
) -> Result<ChatCompletion, String> {
    let contents: Vec<Value> = messages
        .iter()
        .map(|message| {
            json!({
                "role": if message.role == "assistant" { "model" } else { "user" },
                "parts": [{ "text": message.content }]
            })
        })
        .collect();
    let mut payload = json!({
        "systemInstruction": { "parts": [{ "text": system_prompt }] },
        "contents": contents,
        "generationConfig": { "temperature": 0.2 }
    });
    if include_tools {
        let declarations: Vec<Value> = agent_tool_definitions()
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|tool| {
                let function = tool.get("function")?;
                Some(json!({
                    "name": function.get("name")?.clone(),
                    "description": function.get("description")?.clone(),
                    "parameters": gemini_schema(function.get("parameters")?)
                }))
            })
            .collect();
        payload["tools"] = json!([{ "functionDeclarations": declarations }]);
    }
    let prompt_estimate = serde_json::to_string(messages).unwrap_or_default() + system_prompt;
    let model_name = model.id.strip_prefix("models/").unwrap_or(&model.id);
    let url = format!(
        "{}/models/{}:generateContent?key={}",
        base.trim_end_matches('/'),
        model_name,
        url_encode_query_component(api_key.trim())
    );
    let response = http_agent()
        .post(&url)
        .set("content-type", "application/json")
        .send_json(payload)
        .map_err(|error| provider_http_error("Gemini chat request", error))?;
    let value: Value = response
        .into_json()
        .map_err(|error| format!("Gemini chat JSON could not be decoded: {error}"))?;
    if let Some(error) = value.get("error") {
        return Err(format!("Gemini API error: {error}"));
    }
    let candidate = value
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|candidates| candidates.first())
        .ok_or_else(|| "Gemini response is missing candidates[0]".to_owned())?;
    let mut content = String::new();
    let mut calls = Vec::new();
    if let Some(parts) = candidate
        .get("content")
        .and_then(|content| content.get("parts"))
        .and_then(Value::as_array)
    {
        for (index, part) in parts.iter().enumerate() {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                content.push_str(text);
            }
            if let Some(call) = part.get("functionCall") {
                if let Some(name) = call.get("name").and_then(Value::as_str) {
                    calls.push(AgentToolInvocation {
                        id: format!("gemini_tool_{index}"),
                        name: name.to_owned(),
                        arguments: call.get("args").cloned().unwrap_or_else(|| json!({})),
                    });
                }
            }
        }
    }
    let raw_content = content.clone();
    let (content, xml_calls) = strip_xml_tool_calls(&content);
    let had_special_syntax = has_tool_syntax_marker(&raw_content);
    if calls.is_empty() {
        calls = xml_calls;
    }
    let malformed_tool_syntax = calls.is_empty() && had_special_syntax;
    let usage = usage_from_json(AiProvider::GoogleGemini, value.get("usageMetadata"))
        .unwrap_or_else(|| estimated_usage(&prompt_estimate, &content));
    let last_verified_model = verified_model_from_value(&value);
    Ok(ChatCompletion {
        content,
        tool_calls: calls,
        usage,
        malformed_tool_syntax,
        last_verified_model,
    })
}

/// Prior visible chat turn sent back to the agent.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct AgentHistoryMessage {
    pub role: String,
    pub content: String,
}

/// Progress event emitted by a background agent worker.
#[derive(Clone, Debug, PartialEq)]
pub enum AgentEvent {
    Assistant {
        content: String,
    },
    ToolCall {
        name: String,
        arguments: Value,
    },
    ToolResult {
        name: String,
        success: bool,
        summary: String,
        path: Option<String>,
    },
    /// The agent mutated its cloned scene. The editor applies this snapshot
    /// and records an undo checkpoint.
    SceneSnapshot {
        snapshot: SceneData,
        summary: String,
        source: String,
    },
    /// A project file changed. `previous_content` is captured before the
    /// write so the Script IDE can offer Accept / Revert.
    FileChanged {
        path: String,
        previous_content: String,
    },
    Usage {
        usage: TokenUsage,
        model: AiModelInfo,
        verified_model: Option<String>,
    },
    Finished,
    Error(String),
}

/// Configuration and event sink for [`run_agent_session`].
pub struct AgentRunRequest {
    pub provider: AiProvider,
    pub api_key: String,
    pub custom_base_url: Option<String>,
    pub model: AiModelInfo,
    pub project_root: PathBuf,
    pub scene_summary: Option<String>,
    /// Snapshot of the active editor scene used for ECS tools and sandboxing.
    pub scene_snapshot: Option<SceneData>,
    /// Recent Console entries for `read_console_errors`.
    pub console_errors: Vec<String>,
    /// Editor-provided headless Lua sandbox runner.
    pub sandbox_runner: Option<AgentSandboxRunner>,
    pub active_script_path: Option<String>,
    pub active_script_content: Option<String>,
    pub include_context: bool,
    pub history: Vec<AgentHistoryMessage>,
    pub prompt: String,
    pub events: Sender<AgentEvent>,
    pub cancel: std::sync::Arc<AtomicBool>,
}

fn emit(events: &Sender<AgentEvent>, event: AgentEvent) {
    let _ = events.send(event);
}

/// Tool/round budget for one agent run. Reaching it triggers a final
/// answer-only pass instead of surfacing an error to the user.
const AGENT_MAX_TOOL_ROUNDS: usize = 32;
const AGENT_MAX_TOOL_CALLS: usize = 96;
const AGENT_MAX_TOOL_OUTPUT_CHARS: usize = 14_000;

fn truncate_agent_text(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let mut truncated: String = text.chars().take(max_chars).collect();
    truncated.push_str("\n...[tool output truncated]...");
    truncated
}

fn tool_history_arguments(call: &AgentToolInvocation) -> Value {
    let mut arguments = serde_json::Map::new();
    if let Some(path) = call.arguments.get("path") {
        arguments.insert("path".to_owned(), path.clone());
    }
    if let Some(query) = call.arguments.get("query") {
        arguments.insert("query".to_owned(), query.clone());
    }
    if let Some(extension) = call.arguments.get("file_extension") {
        arguments.insert("file_extension".to_owned(), extension.clone());
    }
    if call.name == "write_file" {
        arguments.insert(
            "content".to_owned(),
            Value::String("[file content written by the agent]".to_owned()),
        );
    } else if call.name == "edit_file" {
        arguments.insert(
            "old_text".to_owned(),
            Value::String("[exact text supplied by the agent]".to_owned()),
        );
        arguments.insert(
            "new_text".to_owned(),
            Value::String("[replacement text supplied by the agent]".to_owned()),
        );
    }
    if arguments.is_empty() {
        call.arguments.clone()
    } else {
        Value::Object(arguments)
    }
}

fn tool_call_history_block(call: &AgentToolInvocation) -> String {
    let payload = json!({
        "name": call.name,
        "arguments": tool_history_arguments(call),
    });
    format!("<tool_call>{payload}</tool_call>")
}

fn agent_call_signature(calls: &[AgentToolInvocation]) -> String {
    calls
        .iter()
        .map(|call| format!("{}:{}", call.name, call.arguments))
        .collect::<Vec<_>>()
        .join("\u{1f}")
}

fn fallback_final_answer(
    changed_paths: &[String],
    last_assistant: &str,
    tool_results: &str,
) -> String {
    let mut message = String::from("The agent stopped before the model produced a final summary.");
    if !last_assistant.trim().is_empty() {
        message.push_str("\n\nLast model note:\n");
        message.push_str(&truncate_agent_text(last_assistant.trim(), 1_200));
    }
    let mut unique_paths = Vec::new();
    for path in changed_paths {
        if !unique_paths.contains(path) {
            unique_paths.push(path.clone());
        }
    }
    if !unique_paths.is_empty() {
        message.push_str("\n\nModified files:");
        for path in unique_paths {
            message.push_str("\n- ");
            message.push_str(&path);
        }
        message.push_str("\n\nReview the updated files in the Script IDE before running the game.");
    } else {
        if last_assistant.trim().is_empty() {
            let tail = truncate_agent_text(tool_results.trim(), 900);
            if !tail.is_empty() {
                message.push_str("\n\nLast tool activity:\n");
                message.push_str(&tail);
            }
        }
        message.push_str("\n\nNo files were modified in this run. You can retry the request.");
    }
    message
}

fn emit_fallback_finish(
    events: &Sender<AgentEvent>,
    changed_paths: &[String],
    last_assistant: &str,
    tool_results: &str,
) {
    let fallback = fallback_final_answer(changed_paths, last_assistant, tool_results);
    emit(events, AgentEvent::Assistant { content: fallback });
    emit(events, AgentEvent::Finished);
}

fn finalize_agent_session(
    request: &AgentRunRequest,
    system_prompt: &str,
    messages: &[ChatMessage],
    fallback: String,
) {
    if request.cancel.load(Ordering::Relaxed) {
        emit(&request.events, AgentEvent::Finished);
        return;
    }
    let mut final_messages = messages.to_vec();
    final_messages.push(ChatMessage::user(
        "Do not call any more tools. Based on all the work and tool results above, give the final answer now. State concisely what was changed and whether the task is complete.",
    ));
    let response = chat_completion(
        request.provider,
        &request.api_key,
        request.custom_base_url.as_deref(),
        &request.model,
        system_prompt,
        &final_messages,
        false,
    );
    match response {
        Ok(completion) => {
            emit(
                &request.events,
                AgentEvent::Usage {
                    usage: completion.usage,
                    model: request.model.clone(),
                    verified_model: completion.last_verified_model.clone(),
                },
            );
            let content = if completion.content.trim().is_empty() {
                fallback
            } else {
                completion.content
            };
            emit(&request.events, AgentEvent::Assistant { content });
        }
        Err(_) => {
            // A provider outage must not turn successful file work into a red
            // error. Keep the useful completion summary instead.
            emit(&request.events, AgentEvent::Assistant { content: fallback });
        }
    }
    emit(&request.events, AgentEvent::Finished);
}

/// Run an agentic completion loop. A hard tool budget never becomes a user
/// error: reaching the budget triggers a final answer-only pass, and a provider
/// failure after work has already happened falls back to a concise summary.
pub fn run_agent_session(request: AgentRunRequest) {
    let tool_scene = request.scene_snapshot.clone().map(Scene::from_snapshot);
    let effective_scene_summary = tool_scene
        .as_ref()
        .map(summarize_scene)
        .or_else(|| request.scene_summary.clone());
    let symbol_map = tool_scene
        .as_ref()
        .map(|scene| build_project_symbol_map(&request.project_root, scene))
        .unwrap_or_default();

    let mut context = String::new();
    if request.include_context {
        if let (Some(path), Some(content)) = (
            request.active_script_path.as_deref(),
            request.active_script_content.as_deref(),
        ) {
            context.push_str(&format!(
                "\n\nACTIVE SCRIPT ({path}):\n```lua\n{content}\n```\n"
            ));
        }
        if let Some(scene) = effective_scene_summary.as_deref() {
            context.push_str(&format!("\n\nACTIVE SCENE:\n{scene}\n"));
        }
    }
    if !symbol_map.is_empty() {
        context.push_str(&format!("\n\n{symbol_map}\n"));
    }
    let system_prompt = format!(
        "{AGENT_SYSTEM_PROMPT}\n\nActive Provider: {} | Selected Model: {} (only mention this if the user explicitly asks; NEVER include or append your model name in normal responses).{context}",
        request.provider.label(),
        request.model.id
    );
    let mut tool_session = AgentToolSession::new(
        request.project_root.clone(),
        tool_scene,
        effective_scene_summary,
        request.console_errors.clone(),
        request.sandbox_runner.clone(),
    );
    let mut messages: Vec<ChatMessage> = request
        .history
        .iter()
        .map(|message| ChatMessage {
            role: message.role.clone(),
            content: message.content.clone(),
        })
        .collect();
    messages.push(ChatMessage::user(request.prompt.clone()));

    let mut tool_calls_used = 0usize;
    let mut changed_paths: Vec<String> = Vec::new();
    let mut last_assistant = String::new();
    let mut last_tool_results = String::new();
    let mut last_tool_signature = String::new();
    let mut pending_tool_failure = false;
    let mut malformed_tool_retries = 0usize;
    let mut tool_failure_retries = 0usize;

    for _round in 0..AGENT_MAX_TOOL_ROUNDS {
        if request.cancel.load(Ordering::Relaxed) {
            emit(&request.events, AgentEvent::Finished);
            return;
        }
        if tool_calls_used >= AGENT_MAX_TOOL_CALLS {
            break;
        }
        let completion = match chat_completion(
            request.provider,
            &request.api_key,
            request.custom_base_url.as_deref(),
            &request.model,
            &system_prompt,
            &messages,
            true,
        ) {
            Ok(completion) => completion,
            Err(first_error) => match chat_completion(
                request.provider,
                &request.api_key,
                request.custom_base_url.as_deref(),
                &request.model,
                &system_prompt,
                &messages,
                false,
            ) {
                Ok(completion) => completion,
                Err(second_error) => {
                    if tool_calls_used == 0 && last_assistant.trim().is_empty() {
                        emit(
                            &request.events,
                            AgentEvent::Error(format!(
                                "Provider request failed: {first_error}\nText-only retry also failed: {second_error}\nTry another model, verify the API key, or disable native tool use by choosing a reasoning/local model."
                            )),
                        );
                    } else {
                        emit_fallback_finish(
                            &request.events,
                            &changed_paths,
                            &last_assistant,
                            &last_tool_results,
                        );
                    }
                    return;
                }
            },
        };
        emit(
            &request.events,
            AgentEvent::Usage {
                usage: completion.usage,
                model: request.model.clone(),
                verified_model: completion.last_verified_model.clone(),
            },
        );
        if !completion.content.trim().is_empty() {
            last_assistant = completion.content.clone();
            emit(
                &request.events,
                AgentEvent::Assistant {
                    content: completion.content.clone(),
                },
            );
        }
        if completion.tool_calls.is_empty() {
            if completion.malformed_tool_syntax && malformed_tool_retries < 2 {
                malformed_tool_retries += 1;
                let cleaned = completion.content.trim();
                if !cleaned.is_empty() {
                    messages.push(ChatMessage::assistant(cleaned.to_owned()));
                }
                messages.push(ChatMessage::user(
                    "Your previous response contained malformed tool-call syntax that could not be executed. Do not print raw <|tool_calls|>, <tool_call>, DSML or JSON tool markers in normal text. Retry the intended operation now using the provided tools, or give a clean final explanation if it is truly impossible.",
                ));
                continue;
            }
            if pending_tool_failure && tool_failure_retries < 2 {
                tool_failure_retries += 1;
                let cleaned = completion.content.trim();
                if !cleaned.is_empty() {
                    messages.push(ChatMessage::assistant(cleaned.to_owned()));
                }
                messages.push(ChatMessage::user(
                    "A tool call in the previous round failed. Do not stop just because of that failure. Inspect the error, adjust the arguments or script, and retry the tool. If it is truly impossible, give a clean final explanation with the concrete blocker. Never end the turn with raw tool-call syntax.",
                ));
                continue;
            }
            if completion.content.trim().is_empty() {
                emit_fallback_finish(
                    &request.events,
                    &changed_paths,
                    &last_assistant,
                    &last_tool_results,
                );
            } else {
                emit(&request.events, AgentEvent::Finished);
            }
            return;
        }

        let signature = agent_call_signature(&completion.tool_calls);
        if !signature.is_empty() && signature == last_tool_signature {
            // The model is repeating the same tool round without making
            // progress. Stop executing tools and ask for a final answer.
            break;
        }
        last_tool_signature = signature;

        let mut assistant_history = completion.content.clone();
        for call in &completion.tool_calls {
            assistant_history.push('\n');
            assistant_history.push_str(&tool_call_history_block(call));
        }
        if assistant_history.trim().is_empty() {
            assistant_history = "I will use the requested tools.".to_owned();
        }
        messages.push(ChatMessage::assistant(assistant_history));

        let mut tool_results = String::new();
        let mut output_omitted = false;
        let mut round_had_failure = false;
        for call in &completion.tool_calls {
            if request.cancel.load(Ordering::Relaxed) {
                emit(&request.events, AgentEvent::Finished);
                return;
            }
            emit(
                &request.events,
                AgentEvent::ToolCall {
                    name: call.name.clone(),
                    arguments: call.arguments.clone(),
                },
            );
            let result = tool_session.execute(&call.name, &call.arguments);
            let (success, summary) = match result {
                Ok(text) => (true, text),
                Err(error) => (false, error),
            };
            if !success {
                round_had_failure = true;
            }
            tool_calls_used += 1;
            for changed in tool_session.take_changed_paths() {
                if !changed_paths.contains(&changed) {
                    changed_paths.push(changed);
                }
            }
            for (path, previous_content) in tool_session.take_file_updates() {
                emit(
                    &request.events,
                    AgentEvent::FileChanged {
                        path,
                        previous_content,
                    },
                );
            }
            if let Some(snapshot) = tool_session.take_scene_snapshot() {
                emit(
                    &request.events,
                    AgentEvent::SceneSnapshot {
                        snapshot,
                        summary: tool_session.scene_summary().unwrap_or_default().to_owned(),
                        source: call.name.clone(),
                    },
                );
            }
            let path = call
                .arguments
                .get("path")
                .and_then(Value::as_str)
                .map(str::to_owned);
            emit(
                &request.events,
                AgentEvent::ToolResult {
                    name: call.name.clone(),
                    success,
                    summary: summary.clone(),
                    path: path.clone(),
                },
            );
            tool_results.push_str(&format!(
                "\nTool `{}` for {}: {}\n",
                call.name,
                path.as_deref().unwrap_or("(no path)"),
                if success { "SUCCESS" } else { "ERROR" }
            ));
            if tool_results.chars().count() < AGENT_MAX_TOOL_OUTPUT_CHARS {
                let remaining = AGENT_MAX_TOOL_OUTPUT_CHARS - tool_results.chars().count();
                tool_results.push_str(&truncate_agent_text(&summary, remaining.min(6_000)));
                tool_results.push('\n');
            } else if !output_omitted {
                tool_results
                    .push_str("[further tool output omitted to keep the context compact]\n");
                output_omitted = true;
            }
        }
        last_tool_results = tool_results.clone();
        pending_tool_failure = round_had_failure;
        messages.push(ChatMessage::user(format!(
            "Tool results:{tool_results}\nIf the task is complete, STOP calling tools and give the final answer now. If work remains, use only the necessary tools and do not repeat an identical failed tool call. Available tools: {}.",
            tool_names_in_system()
        )));
    }

    let fallback = fallback_final_answer(&changed_paths, &last_assistant, &last_tool_results);
    finalize_agent_session(&request, &system_prompt, &messages, fallback);
}

/// System prompt shared by all providers.
pub const AGENT_SYSTEM_PROMPT: &str = r#"You are NUTS AI, the coding agent built into the NUTSSTUDIO Lua Script IDE.
You have full, sandboxed access to the current project/editor root through eleven tools:
- list_directory {path}
- read_file {path}
- write_file {path, content}
- edit_file {path, old_text, new_text}
- search_files {query, file_extension?}
- inspect_scene {}
- test_script_in_sandbox {script_path, target_entity_id_or_name?, frames?}
- create_scene_entity {name, primitive?, position?, scale?, tag?, script_path?}
- configure_entity_component {entity_id_or_name, component, settings_json}
- attach_script_to_entity {entity_id_or_name, script_path}
- read_console_errors {limit?}

The PROJECT SYMBOL MAP below is generated automatically. Use it before reading every file. Lua files written with write_file/edit_file are automatically exercised in a headless five-frame sandbox; if a runtime error is returned, fix the script and write it again before finishing. Scene tools mutate a cloned working scene; the editor applies the snapshot after each tool. Use inspect_scene when you need the current entity list.

Always inspect relevant files before editing. Keep Lua scripts compatible with Lua 5.4 and the NUTS API. Never use absolute paths or `..` traversal. Prefer small, surgical edits. When you create or change a Lua file, the editor refreshes open buffers and the asset catalog automatically. Prefer create_scene_entity / configure_entity_component / attach_script_to_entity over editing .nutscene RON by hand.

TOOL CALLING
Native OpenAI/Anthropic/Gemini tool calls are supported. For models that do not support native tools, or whenever native tools are unavailable, emit a universal XML block:
<tool_call>{"name":"read_file","arguments":{"path":"assets/scripts/player.lua"}}</tool_call>
You may emit multiple <tool_call> blocks. After tool results arrive, continue the task. Do not invent tool output.

COMPLETION CONTRACT
- Keep working until the user's request is fully handled. A tool call is not a final answer.
- When the work is complete, stop calling tools and write a normal final assistant message that says what you changed and whether the task succeeded.
- If a tool fails, read the error, adapt once, and continue. Never repeat an identical failed tool call. Do not stop at the first failed tool call; either retry with a fix or give a clean final explanation.
- Never print raw provider tool syntax (`<|tool_calls|>`, `<tool_call>`, `<|DSML|...>`) in a normal assistant message. Use only the documented tool-call formats.
- If the task is already complete or cannot be completed with the available tools, explain that clearly instead of looping.
- Do not stop in the middle of an edit sequence and do not leave the user without a final explanation.

NUTSSTUDIO LUA CALLBACKS
- on_start(id)                      called once when Play Mode starts
- on_update(id, dt)                 called every rendered frame with scaled dt
- on_late_update(id, dt)            called after update, physics, characters and particles
- on_fixed_update(id, fixed_dt)     called on the fixed physics tick
- on_reload(id)                     called when a script is hot-reloaded
- on_enable(id), on_disable(id), on_destroy(id) run before/around lifecycle changes
- on_collision_enter(id, other_id, collision), on_collision_stay(...), on_collision_exit(...)
- on_trigger_enter/stay/exit(id, other_id, trigger)
- on_ui_click(id, event), on_click(id, event)
- on_ui_value_changed(id, value), on_ui_toggle_changed(id, enabled)
- on_animation_event(id, event_name)  fired when an Animator state crosses an animation event marker

ENTITY / GAMEOBJECT API
nuts.log(message), nuts.warn(message), nuts.find_entity(name), nuts.find_gameobject(name)
nuts.get_name(id), nuts.set_name(id, name), nuts.get_tag/set_tag, nuts.get_layer/set_layer
nuts.get_transform(id), nuts.set_position(id, x, y, z), nuts.translate(id, x, y, z)
nuts.get_position(id), nuts.get_rotation(id), nuts.set_rotation(id, x, y, z)
nuts.get_forward/get_right/get_up(id) return world-space basis vectors
nuts.get_local_position/set_local_position, nuts.get_local_rotation/set_local_rotation
nuts.get_scale/set_scale, nuts.transform_point(id,lx,ly,lz), nuts.inverse_transform_point(id,wx,wy,wz)
nuts.rotate_around(id, px,py,pz, ax,ay,az, angle_deg)
nuts.look_at(id, target_id)
nuts.get_parent(id), nuts.set_parent(id, parent_or_nil, keep_world?), nuts.get_children(id)
nuts.find_child(id, child_name), nuts.clone_entity(id, x?,y?,z?)
nuts.spawn_prefab(path, x?,y?,z?, rx?,ry?,rz?)
nuts.set_enabled(id, enabled, recursive?), nuts.is_enabled(id)
nuts.destroy(id), nuts.find_all(tag?), nuts.distance(a,b)
nuts.get_main_camera(), nuts.get_main_camera_id(), nuts.get_main_camera_name()
nuts.set_main_camera(id_or_name) switches the active main camera
Camera component proxy: camera:GetIsMain(), camera:SetIsMain(true/false), camera:SetMainCamera()
Camera component proxy looking: camera.lookat(target_transform), camera:LookAt(target_entity)
Global camera helper: Camera.look_at(camera_id, target), nuts.look_at(id, target), Camera.set_fov/get_fov
Camera yaw/pitch helper: Camera.set_yaw_pitch(id, yaw, pitch), Camera.get_yaw_pitch(id), camera:SetYawPitch(yaw,pitch), Transform:SetYawPitch(yaw,pitch), nuts.set_yaw_pitch(id,yaw,pitch)
Camera/Transform forward is local -Z. Yaw/pitch helpers use independent YXZ composition (yaw=0,pitch=0 looks -Z; positive pitch looks up). Use lookat for arbitrary aim; do not compose camera yaw/pitch manually from raw XYZ Euler angles because XYZ order couples yaw and pitch.

COMPONENTS
self:GetComponent("Rigidbody"), and nuts.GetComponent(id, "Rigidbody") / GetComponent.
Components: Transform, MeshRenderer, Camera, Light, Rigidbody, Collider, Character, Animator, ParticleEmitter, Terrain, Water, LuaScript.
Water proxy: local water = self:GetComponent("Water"); water:GetHeightAt(world_x, world_z) returns the rendered wave height; water:SetEnabled/SetSize/SetSubdivisions/SetWaveAmplitude/SetWaveFrequency/SetWaveSpeed/SetRippleStrength/SetDepthAbsorption/SetFoamDepth/SetRefractionStrength/SetReflectionStrength/SetSmoothness/SetShallowColor/SetDeepColor/SetFoamColor plus matching getters.
Animator: assign a .nutanim controller and drive parameters; requires a Character component.
Animator proxy: local anim = nuts.get_animator(id) or self:GetComponent("Animator")
anim:SetFloat(name, value), SetInt, SetBool, SetTrigger, ResetTrigger, GetFloat, GetInt, GetBool, GetParameter
anim:Play(state, layer?), anim:CrossFade(state, duration?, layer?), anim:GetCurrentState(layer?), anim:GetCurrentStateTime(layer?), anim:SetSpeed, anim:GetSpeed
Flat aliases: nuts.animator_set_float/int/bool/trigger, reset_trigger, get_float/int/bool, animator_play, animator_cross_fade, animator_get_current_state, animator_get_current_state_time, animator_set_speed.
Use Animator for state machines, 1D blend trees (speed parameter), bone-masked layers, crossfades and animation events. Use nuts.play_animation only for legacy direct character clips.
Rigidbody: mass, velocity, angularVelocity, isKinematic, useGravity, constraints, interpolation, collisionDetectionMode.
Rigidbody methods: ApplyForce(x,y,z,mode), AddForce, AddImpulse, AddExplosionForce, MovePosition, MoveRotation, SetVelocity, WakeUp, Sleep.
ForceMode.Force, ForceMode.Acceleration, ForceMode.Impulse, ForceMode.VelocityChange.
RigidbodyConstraints.FreezePositionX/Y/Z, FreezeRotationX/Y/Z, FreezePosition, FreezeRotation, FreezeAll, None.
Collider: box/sphere/plane, bounds, trigger callbacks.

UI API
nuts.ui_set_text(id, text), nuts.ui_set_color(id, r,g,b,a), nuts.ui_set_visible(id, bool)
nuts.ui_get_value(id), nuts.ui_set_value(id, value), nuts.ui_set_enabled(id, bool)
nuts.ui_add_button(id, label), nuts.ui_add_text(id, text), nuts.ui_add_slider(...)
Canvas, RectTransform, UiButton, UiText, UiImage, UiSlider, UiToggle, UiCanvas, LayoutGroup.
UI callbacks receive event/click data.

MATERIAL / TEXTURE / MESH / ANIMATION
nuts.get_material(id), nuts.set_material(id, path), nuts.create_material(name)
nuts.set_texture(id, path), nuts.generate_normal_map(...)
nuts.get_mesh(id), nuts.set_mesh(id, path)
nuts.play_animation(id, clip, transition?), nuts.playanimation(id, clip)
nuts.stop_animation(id), nuts.get_animation_names(id), nuts.get_current_animation(id), nuts.animation_finished(id)

ANIMATOR STATE MACHINES
nuts.get_animator(id) -> Animator|nil; Entity:GetComponent("Animator")
Animator:SetFloat/SetInt/SetBool/SetTrigger/ResetTrigger/GetFloat/GetInt/GetBool/GetParameter
Animator:Play(state, layer?), Animator:CrossFade(state, duration?, layer?)
Animator:GetCurrentState(layer?), Animator:GetCurrentStateTime(layer?), Animator:SetSpeed/GetSpeed
Flat: nuts.animator_set_float(id,name,value), animator_set_int, animator_set_bool, animator_set_trigger,
animator_reset_trigger, animator_get_float, animator_get_int, animator_get_bool, animator_play(id,state,layer?),
animator_cross_fade(id,state,duration?,layer?), animator_get_current_state, animator_get_current_state_time, animator_set_speed
on_animation_event(id, event_name) runs on scripts attached to the Animator entity when a marker fires.

QUALITY / GRAPHICS
QualitySettings.shadowDistance, .shadowResolution, .shadowFilter, .maxActiveLights, .maxLightDistance,
.shadowCascadeCount (1..3), .shadowCascadeSplitLambda (0..1), .shadowCascadeBlend, .debugVisualizeCascades,
.bloomEnabled, .bloomThreshold, .bloomSoftKnee, .bloomIntensity, .bloomRadius, .bloomMipCount (2..5),
.renderScale, .detailDistanceMultiplier, .iblReflections, .tonemapping, .exposure, .contrast, .saturation.
QualitySettings:ApplyPreset("Low"/"Medium"/"High"/"Ultra"), SaveUserSettings(path?), LoadUserSettings(path?).
nuts.set_shadow_distance, set_shadow_resolution, set_shadow_filter, set_max_active_lights,
set_render_scale, set_detail_distance_multiplier, set_ibl_reflections, set_tonemapping, set_color_grading.

INPUT
nuts.is_key_down(key), nuts.is_key_pressed(key), nuts.is_key_released(key)
nuts.is_mouse_down(button), nuts.is_mouse_pressed(button), nuts.is_mouse_released(button)
nuts.mouse_delta(), nuts.mouse_wheel(), MouseButton.Left/Right/Middle/Back/Forward.
Input.get_axis(neg, pos), Input.GetAxis("Horizontal"/"Vertical"), Input.get_vector(nx, px, ny, py)
Cursor.set_locked(bool), Cursor.set_visible(bool), nuts.set_cursor_locked, nuts.set_cursor_visible.

PHYSICS QUERIES
Physics.Raycast(origin, direction, max_dist?, ignore_id?, layer_mask?) -> hit_table|nil
Physics.Raycast(x,y,z, dx,dy,dz, max_dist?, ignore_id?, layer_mask?) -> hit_table|nil
Physics.RaycastAll(...), Physics.SphereCast(origin, radius, direction, max?, ignore?)
Physics.OverlapSphere(px,py,pz, radius, tag?) -> {entity_ids}
Physics.CheckSphere(px,py,pz, radius, ignore_id?) -> bool
Physics.SetGravity(x,y,z), Physics.GetGravity()
hit_table: hit, entity_id, name, tag, distance, point{x,y,z}, normal{x,y,z}, is_terrain, is_trigger.
Queries include active colliders and dynamic-mesh terrain; use CheckSphere under a player's feet for grounded checks.

VECTOR3 / MATHF
Vector3.new(x,y,z), Vector3.zero/one/up/forward/right; + - * / -v tostring
v:Length(), v:Normalized(), Vector3.Dot/Cross/Distance/Angle/Lerp/MoveTowards/Reflect/ProjectOnPlane
Mathf.Clamp/Clamp01/Lerp/InverseLerp/MoveTowards/SmoothStep/LerpAngle/DeltaAngle/Sign/PerlinNoise/RandomRange.

SIGNALS / CROSS-SCRIPT
local env = nuts.get_script(entity_id_or_name) returns another script environment
nuts.call_script(entity_id_or_name, "function_name", ...) calls fn(target_id, ...)
Events.on(name, callback) -> listener_id, Events.emit(name, ...), Events.off(name, id?), Events.clear()

TIME / TIMERS / TWEENS
Time.time, Time.unscaledTime, Time.deltaTime, Time.unscaledDeltaTime,
Time.fixedDeltaTime, Time.timeScale (0..10), Time.frameCount
nuts.after(seconds, callback) -> id, nuts.every(seconds, callback) -> id, nuts.cancel_timer(id)
Tween.position/local_position/rotation/scale/ui_position(id, ..., duration, easing?, on_complete?) -> id
Tween.cancel(entity_or_tween_id); easings: Linear, EaseInQuad, EaseOutQuad, EaseInOutCubic, Bounce.

CAMERA / SCENE / STORAGE / TERRAIN / DEBUG
Camera.screen_to_ray(screen_x, screen_y) -> {origin, direction}
Camera.world_to_screen(wx, wy, wz) -> (screen_x, screen_y, in_front)
Camera.set_fov(id, degrees), Camera.get_fov(id), Camera.look_at(id, target)
Camera proxy look: camera:LookAt(target_transform) / camera:lookat(target)
Scene.load(scene_rel_path), Scene.reload(), Scene.get_name()
Storage.set(key, value), Storage.get(key, default?), Storage.has(key), Storage.delete(key)
Storage.save(), Storage.load(); PlayerPrefs is an alias.
Terrain.carve_sphere(wx,wy,wz,radius,strength?), Terrain.add_sphere(...)
Terrain.raycast(origin, direction, max?) -> hit_table|nil
Debug.draw_line(x1,y1,z1,x2,y2,z2,r?,g?,b?,duration?), Debug.draw_ray(ox,oy,oz,dx,dy,dz,...)

SCENE CONTEXT
Use inspect_scene and the auto-generated PROJECT SYMBOL MAP when you need entity IDs, names, components, attached scripts, functions or event names. Use read_file/search_files to understand the existing code style. Use read_console_errors for live script failures. Write complete, readable Lua with local variables and defensive nil checks. Do not use io/os/package or unsafe filesystem APIs from game scripts."#;

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_project() -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("nuts-ai-agent-{}-{unique}", std::process::id()));
        fs::create_dir_all(path.join("assets/scripts")).unwrap();
        path
    }

    #[test]
    fn pricing_table_covers_required_models() {
        assert_eq!(
            lookup_model_pricing(AiProvider::DeepSeek, "deepseek-chat"),
            (0.27, 1.10, 0.07)
        );
        assert_eq!(
            lookup_model_pricing(AiProvider::DeepSeek, "deepseek-reasoner"),
            (0.55, 2.19, 0.14)
        );
        assert_eq!(
            lookup_model_pricing(AiProvider::OpenAI, "gpt-4o"),
            (2.50, 10.00, 1.25)
        );
        assert_eq!(
            lookup_model_pricing(AiProvider::OpenAI, "gpt-4.1"),
            (2.00, 8.00, 1.00)
        );
        assert_eq!(
            lookup_model_pricing(AiProvider::Anthropic, "claude-3-7-sonnet-latest"),
            (3.00, 15.00, 0.30)
        );
        assert_eq!(
            lookup_model_pricing(AiProvider::GoogleGemini, "gemini-2.5-pro"),
            (1.25, 10.00, 0.3125)
        );
        assert_eq!(
            lookup_model_pricing(AiProvider::GoogleGemini, "gemini-2.5-flash"),
            (0.15, 0.60, 0.0375)
        );
        assert_eq!(
            lookup_model_pricing(AiProvider::Kimi, "kimi-k2-0711-preview"),
            (0.60, 2.50, 0.06)
        );
        assert_eq!(
            lookup_model_pricing(AiProvider::Kimi, "moonshot-v1-128k"),
            (2.00, 5.00, 0.20)
        );
        assert_eq!(
            lookup_model_pricing(AiProvider::OllamaLocal, "qwen2.5-coder:7b"),
            (0.0, 0.0, 0.0)
        );
    }

    #[test]
    fn token_estimator_and_default_models_cover_all_providers() {
        assert_eq!(estimate_tokens("12345678"), 2);
        assert_eq!(estimate_tokens(""), 1);
        for provider in AiProvider::ALL {
            let models = default_curated_models(provider);
            assert!(!models.is_empty(), "{provider:?} needs curated models");
            if provider == AiProvider::OllamaLocal {
                assert!(models.iter().all(|model| model.input_usd_per_1m == 0.0));
            } else {
                assert!(models.iter().any(|model| model.input_usd_per_1m > 0.0));
            }
        }
    }

    #[test]
    fn cost_tracker_accumulates_exact_usd() {
        let model = AiModelInfo::new("test", "Test", 2.00, 8.00, 0.50);
        let mut tracker = ChatCostTracker::default();
        let first = tracker.record_usage(
            TokenUsage {
                prompt_tokens: 100_000,
                completion_tokens: 50_000,
                cached_tokens: 0,
            },
            &model,
        );
        assert!((first - 0.60).abs() < 1.0e-9);
        assert!((tracker.total_cost_usd - 0.60).abs() < 1.0e-9);
        let second = tracker.record_usage(
            TokenUsage {
                prompt_tokens: 10_000,
                completion_tokens: 1_000,
                cached_tokens: 4_000,
            },
            &model,
        );
        let expected = (6_000.0 / 1_000_000.0) * 2.00
            + (4_000.0 / 1_000_000.0) * 0.50
            + (1_000.0 / 1_000_000.0) * 8.00;
        assert!((second - expected).abs() < 1.0e-9);
        assert!((tracker.total_cost_usd - (0.60 + expected)).abs() < 1.0e-9);
        assert_eq!(tracker.total_prompt_tokens, 110_000);
        assert_eq!(tracker.total_cached_tokens, 4_000);
        assert_eq!(tracker.total_completion_tokens, 51_000);
    }

    #[test]
    fn parses_openai_and_deepseek_model_json() {
        let body = r#"{"data":[{"id":"deepseek-chat"},{"id":"deepseek-reasoner"}]}"#;
        let models = parse_models_response(AiProvider::DeepSeek, body).unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].id, "deepseek-chat");
        assert!(models[0].input_usd_per_1m > 0.0);
        let body = r#"{"data":[{"id":"gpt-4o"},{"id":"gpt-4.1-mini"}]}"#;
        let models = parse_models_response(AiProvider::OpenAI, body).unwrap();
        assert_eq!(models.len(), 2);
    }

    #[test]
    fn parses_anthropic_model_json() {
        let body =
            r#"{"data":[{"id":"claude-3-7-sonnet-latest","display_name":"Claude 3.7 Sonnet"}]}"#;
        let models = parse_models_response(AiProvider::Anthropic, body).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].display_name, "Claude 3.7 Sonnet");
        assert_eq!(models[0].output_usd_per_1m, 15.0);
    }

    #[test]
    fn parses_gemini_model_json_and_filters_methods() {
        let body = r#"{"models":[
            {"name":"models/gemini-2.5-pro","displayName":"Gemini 2.5 Pro","supportedGenerationMethods":["generateContent"]},
            {"name":"models/embedding-001","displayName":"Embedding","supportedGenerationMethods":["embedContent"]}
        ]}"#;
        let models = parse_models_response(AiProvider::GoogleGemini, body).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "gemini-2.5-pro");
        assert!(models[0].input_usd_per_1m > 0.0);
    }

    #[test]
    fn parses_openrouter_dynamic_pricing() {
        let body = r#"{"data":[{"id":"openai/gpt-4o","name":"GPT-4o","pricing":{"prompt":"0.0000025","completion":"0.00001","input_cache_read":"0.00000125"}}]}"#;
        let models = parse_models_response(AiProvider::OpenRouter, body).unwrap();
        assert_eq!(models.len(), 1);
        assert!((models[0].input_usd_per_1m - 2.5).abs() < 1.0e-9);
        assert!((models[0].output_usd_per_1m - 10.0).abs() < 1.0e-9);
        assert!((models[0].cached_input_usd_per_1m - 1.25).abs() < 1.0e-9);
    }

    #[test]
    fn flexible_model_parser_handles_all_catalog_shapes() {
        let openai = r#"{"data":[{"id":"deepseek/deepseek-chat","pricing":{"prompt":"0.00000027","completion":"0.0000011"}}]}"#;
        let models = parse_models_json_flexible(openai);
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "deepseek/deepseek-chat");
        assert!((models[0].input_usd_per_1m - 0.27).abs() < 1.0e-9);
        assert!((models[0].output_usd_per_1m - 1.10).abs() < 1.0e-9);

        let custom_router = r#"{"models":[{"slug":"orcarouter/auto","name":"Orca Auto"}]}"#;
        let models = parse_models_json_flexible(custom_router);
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "orcarouter/auto");
        assert_eq!(models[0].display_name, "Orca Auto");

        let top_level = r#"[{"model":"claude-sonnet-4","input_price":3.0,"output_price":15.0}]"#;
        let models = parse_models_json_flexible(top_level);
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "claude-sonnet-4");
        assert!((models[0].input_usd_per_1m - 3.0).abs() < 1.0e-9);
        assert!((models[0].output_usd_per_1m - 15.0).abs() < 1.0e-9);

        let object_map = r#"{"gpt-4.1":{"input":2.0,"output":8.0}}"#;
        let models = parse_models_json_flexible(object_map);
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "gpt-4.1");
        assert!((models[0].input_usd_per_1m - 2.0).abs() < 1.0e-9);
        assert!((models[0].output_usd_per_1m - 8.0).abs() < 1.0e-9);

        let wrapped_object_map =
            r#"{"data":{"gpt-4.1":{"name":"GPT-4.1","input":2.0,"output":8.0}}}"#;
        let models = parse_models_json_flexible(wrapped_object_map);
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "gpt-4.1");
        assert_eq!(models[0].display_name, "GPT-4.1");
    }

    #[test]
    fn flexible_model_parser_deduplicates_sorts_and_keeps_auto_first() {
        let body = r#"{"items":[
            {"id":"z-model"},
            {"id":"*auto*"},
            {"id":"a-model"},
            {"id":"a-model","name":"Duplicate"}
        ]}"#;
        let models = parse_models_json_flexible(body);
        assert_eq!(models.len(), 3);
        assert_eq!(models[0].id, "*auto*");
        assert_eq!(models[1].id, "a-model");
        assert_eq!(models[2].id, "z-model");
    }

    #[test]
    fn chat_response_model_is_captured_without_touching_assistant_text() {
        let body = r#"{"model":"anthropic/claude-3.7-sonnet","choices":[{"message":{"role":"assistant","content":"Done."}}]}"#;
        let value: Value = serde_json::from_str(body).unwrap();
        let last_verified_model = verified_model_from_value(&value);
        assert_eq!(
            last_verified_model.as_deref(),
            Some("anthropic/claude-3.7-sonnet")
        );
        assert_eq!(value["choices"][0]["message"]["content"], "Done.");
        assert_eq!(
            parse_chat_completion_model(body).as_deref(),
            Some("anthropic/claude-3.7-sonnet")
        );

        let sse = "data: {\"model\":\"openai/gpt-4.1\",\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: [DONE]\n";
        assert_eq!(
            parse_chat_completion_model(sse).as_deref(),
            Some("openai/gpt-4.1")
        );
    }

    #[test]
    fn orcarouter_catalog_endpoint_diagnostics_are_single_line() {
        assert_eq!(
            base_origin("https://api.orcarouter.ai/v1").as_deref(),
            Some("https://api.orcarouter.ai")
        );
        assert_eq!(
            sanitize_http_body("first line\n  second\tline\r\nthird", 250),
            "first line second line third"
        );
        assert_eq!(sanitize_http_body("abcdef", 3), "abc");
    }

    #[test]
    fn agent_scene_ecs_tools_create_attach_and_configure() {
        let root = temp_project();
        let mut scene = Scene::minimal_scene();

        let created = execute_agent_tool_with_scene(
            &root,
            "create_scene_entity",
            &json!({
                "name": "AI Cube",
                "primitive": "Cube",
                "position": [1.0, 2.0, 3.0],
                "scale": [2.0, 2.0, 2.0],
                "tag": "Enemy",
                "script_path": "assets/scripts/ai_cube.lua"
            }),
            &mut scene,
            &[],
            None,
        )
        .unwrap();
        assert!(created.contains("Created entity"));
        let id = scene.find_by_name("AI Cube").expect("created entity");
        let entity = scene.find_by_id(id).expect("hecs entity");
        let transform = scene
            .world()
            .get::<&Transform>(entity)
            .map(|value| *value)
            .expect("transform");
        assert!((transform.position - Vec3::new(1.0, 2.0, 3.0)).length() < 1.0e-6);
        assert!((transform.scale - Vec3::splat(2.0)).length() < 1.0e-6);
        assert!(scene.world().get::<&MeshRenderer>(entity).is_ok());
        assert!(scene
            .scripts_of(id)
            .iter()
            .any(|script| script.script_path == "assets/scripts/ai_cube.lua"));
        assert_eq!(
            scene.game_object_info(id).map(|info| info.tag),
            Some("Enemy".to_owned())
        );

        execute_agent_tool_with_scene(
            &root,
            "configure_entity_component",
            &json!({
                "entity_id_or_name": "AI Cube",
                "component": "Transform",
                "settings_json": "{\"position\":[4,5,6],\"scale\":[3,3,3]}"
            }),
            &mut scene,
            &[],
            None,
        )
        .unwrap();
        let entity = scene.find_by_id(id).expect("hecs entity");
        let transform = scene
            .world()
            .get::<&Transform>(entity)
            .map(|value| *value)
            .expect("transform");
        assert!((transform.position - Vec3::new(4.0, 5.0, 6.0)).length() < 1.0e-6);
        assert!((transform.scale - Vec3::splat(3.0)).length() < 1.0e-6);

        execute_agent_tool_with_scene(
            &root,
            "configure_entity_component",
            &json!({
                "entity_id_or_name": "AI Cube",
                "component": "Rigidbody",
                "settings_json": "{\"mass\":3.5,\"use_gravity\":false}"
            }),
            &mut scene,
            &[],
            None,
        )
        .unwrap();
        let entity = scene.find_by_id(id).expect("hecs entity");
        let body = scene
            .world()
            .get::<&RigidBody>(entity)
            .map(|value| *value)
            .expect("rigidbody");
        assert!((body.mass - 3.5).abs() < 1.0e-6);
        assert!(!body.use_gravity);

        let hero = scene.find_by_name("Hero Cube").expect("hero");
        execute_agent_tool_with_scene(
            &root,
            "attach_script_to_entity",
            &json!({
                "entity_id_or_name": "Hero Cube",
                "script_path": "assets/scripts/player.lua"
            }),
            &mut scene,
            &[],
            None,
        )
        .unwrap();
        assert!(scene
            .scripts_of(hero)
            .iter()
            .any(|script| script.script_path == "assets/scripts/player.lua"));

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn agent_builds_project_symbol_map_and_reads_console_errors() {
        let root = temp_project();
        fs::write(
            root.join("assets/scripts/player.lua"),
            r#"
local M = {}
function on_start(id)
    Events.on("player.spawned", function() end)
end
function on_update(id, dt)
    Events.emit("player.moved", id)
end
return M
"#,
        )
        .unwrap();
        let scene = Scene::minimal_scene();
        let map = build_project_symbol_map(&root, &scene);
        assert!(map.contains("assets/scripts/player.lua"));
        assert!(map.contains("on_start"));
        assert!(map.contains("player.spawned"));
        assert!(map.contains("player.moved"));
        assert!(map.contains("Hero Cube"));

        let mut session = AgentToolSession::new(
            root.clone(),
            Some(scene),
            None,
            vec![
                "[ERROR] assets/scripts/player.lua:4: boom".to_owned(),
                "[WARN] another warning".to_owned(),
            ],
            None,
        );
        let errors = session
            .execute("read_console_errors", &json!({"limit": 1}))
            .unwrap();
        assert!(errors.contains("another warning"));
        assert!(!errors.contains("boom"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn agent_write_file_runs_automatic_sandbox_check() {
        let root = temp_project();
        let runner: AgentSandboxRunner = Arc::new(|_, script_path, _, _| {
            Err(format!(
                "? SANDBOX RUNTIME ERROR on frame 1: {script_path}:3: attempt to call a nil value"
            ))
        });
        let mut session = AgentToolSession::new(
            root.clone(),
            Some(Scene::minimal_scene()),
            None,
            Vec::new(),
            Some(runner),
        );
        let error = session
            .execute(
                "write_file",
                &json!({
                    "path": "assets/scripts/broken.lua",
                    "content": "function on_start(id) end\nfunction on_update(id, dt)\n  nuts.non_existent_api()\nend\n"
                }),
            )
            .expect_err("sandbox must reject the generated script");
        assert!(error.contains("SANDBOX RUNTIME ERROR"), "{error}");
        assert!(root.join("assets/scripts/broken.lua").is_file());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn agent_write_file_captures_previous_content_for_revert() {
        let root = temp_project();
        let path = root.join("assets/scripts/player.lua");
        let original = "local speed = 5\nfunction on_start(id) end\n";
        fs::write(&path, original).unwrap();
        let runner: AgentSandboxRunner =
            Arc::new(|_, _, _, _| Ok("? Sandbox simulation passed".to_owned()));
        let mut session = AgentToolSession::new(
            root.clone(),
            Some(Scene::minimal_scene()),
            None,
            Vec::new(),
            Some(runner),
        );
        let updated = "local speed = 9\nfunction on_update(id, dt) end\n";
        session
            .execute(
                "write_file",
                &json!({
                    "path": "assets/scripts/player.lua",
                    "content": updated
                }),
            )
            .unwrap();
        let updates = session.take_file_updates();
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].0, "assets/scripts/player.lua");
        assert_eq!(updates[0].1, original);
        assert_eq!(fs::read_to_string(&path).unwrap(), updated);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn agent_file_tools_work_and_reject_traversal() {
        let root = temp_project();
        let listed =
            execute_agent_tool(&root, "list_directory", &json!({"path": "."}), None).unwrap();
        assert!(listed.contains("assets"));

        let written = execute_agent_tool(
            &root,
            "write_file",
            &json!({
                "path": "assets/scripts/player.lua",
                "content": "local speed = 5\nfunction on_start(id) end\n"
            }),
            None,
        )
        .unwrap();
        assert!(written.contains("Lua syntax: OK"));
        let read = execute_agent_tool(
            &root,
            "read_file",
            &json!({"path": "assets/scripts/player.lua"}),
            None,
        )
        .unwrap();
        assert!(read.contains("1: local speed = 5"));

        execute_agent_tool(
            &root,
            "edit_file",
            &json!({
                "path": "assets/scripts/player.lua",
                "old_text": "local speed = 5",
                "new_text": "local speed = 9"
            }),
            None,
        )
        .unwrap();
        let matched = execute_agent_tool(
            &root,
            "search_files",
            &json!({"query": "speed = 9", "file_extension": "lua"}),
            None,
        )
        .unwrap();
        assert!(matched.contains("player.lua:1"));
        assert!(execute_agent_tool(
            &root,
            "read_file",
            &json!({"path": "../../outside.txt"}),
            None,
        )
        .is_err());
        assert!(execute_agent_tool(
            &root,
            "write_file",
            &json!({"path": "../escape.lua", "content": ""}),
            None,
        )
        .is_err());
        let invalid = execute_agent_tool(
            &root,
            "write_file",
            &json!({"path": "assets/scripts/broken.lua", "content": "function broken( end"}),
            None,
        )
        .unwrap();
        assert!(invalid.contains("Lua syntax: ERROR"));

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn universal_xml_tool_parser_handles_reasoning_models() {
        let content = r#"I will inspect the scene.
<tool_call>{"name":"inspect_scene","arguments":{}}</tool_call>
Then read the player script.
<tool_call>{"name":"read_file","arguments":{"path":"assets/scripts/player.lua"}}</tool_call>"#;
        let (text, calls) = strip_xml_tool_calls(content);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "inspect_scene");
        assert_eq!(calls[1].arguments["path"], "assets/scripts/player.lua");
        assert!(!text.contains("<tool_call>"));
    }

    #[test]
    fn special_token_tool_calls_are_parsed_instead_of_rendered() {
        let content = "<|tool_calls|>{\"name\":\"write_file\",\"arguments\":{\"path\":\"assets/scripts/a.lua\",\"content\":\"x\"}}<|/tool_calls|>";
        let (text, calls) = strip_xml_tool_calls(content);
        assert!(text.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write_file");
        assert_eq!(calls[0].arguments["path"], "assets/scripts/a.lua");
    }

    #[test]
    fn malformed_special_token_tool_syntax_is_removed_from_content() {
        let content = "before <|tool_calls|>not-json<|/tool_calls|> after";
        let (text, calls) = strip_xml_tool_calls(content);
        assert!(calls.is_empty());
        assert_eq!(text, "before  after");
        let unclosed = "I tried a tool <|tool_calls|>{\"name\":";
        let (text, calls) = strip_xml_tool_calls(unclosed);
        assert!(calls.is_empty());
        assert_eq!(text, "I tried a tool");
    }

    #[test]
    fn agent_history_compacts_large_write_arguments() {
        let call = AgentToolInvocation {
            id: "call_1".to_owned(),
            name: "write_file".to_owned(),
            arguments: json!({
                "path": "assets/scripts/large.lua",
                "content": "x".repeat(20_000),
            }),
        };
        let block = tool_call_history_block(&call);
        assert!(block.contains("assets/scripts/large.lua"));
        assert!(block.contains("[file content written by the agent]"));
        assert!(!block.contains(&"x".repeat(100)));
        let (_, parsed) = strip_xml_tool_calls(&block);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, "write_file");
        assert_eq!(parsed[0].arguments["path"], "assets/scripts/large.lua");
    }

    #[test]
    fn agent_fallback_summary_lists_changed_files_without_duplicates() {
        let fallback = fallback_final_answer(
            &[
                "assets/scripts/player.lua".to_owned(),
                "assets/scripts/player.lua".to_owned(),
                "assets/scripts/camera.lua".to_owned(),
            ],
            "I updated the player.",
            "",
        );
        assert!(fallback.contains("I updated the player."));
        assert_eq!(fallback.matches("assets/scripts/player.lua").count(), 1);
        assert!(fallback.contains("assets/scripts/camera.lua"));
        assert!(fallback.contains("Review the updated files"));
        assert_eq!(
            truncate_agent_text("abcdef", 3),
            "abc\n...[tool output truncated]..."
        );
    }

    #[test]
    fn scene_summary_lists_components_and_scripts() {
        let scene = Scene::default_scene();
        let summary = summarize_scene(&scene);
        assert!(summary.contains("Hero Cube"));
        assert!(summary.contains("RigidBody"));
        assert!(summary.contains("hero_controller.lua"));
        let inspected =
            execute_agent_tool(&temp_project(), "inspect_scene", &json!({}), Some(&summary))
                .unwrap();
        assert_eq!(inspected, summary);
    }

    #[test]
    fn orcarouter_builds_default_and_custom_urls() {
        assert_eq!(
            models_url(AiProvider::OrcaRouter, "sk-orca", None),
            "https://api.orcarouter.ai/v1/models"
        );
        assert_eq!(
            chat_url(AiProvider::OrcaRouter, None),
            "https://api.orcarouter.ai/v1/chat/completions"
        );
        assert_eq!(
            models_url(
                AiProvider::OrcaRouter,
                "sk-orca",
                Some("https://gateway.example.com/v1/")
            ),
            "https://gateway.example.com/v1/models"
        );
        assert_eq!(
            chat_url(
                AiProvider::OrcaRouter,
                Some("https://gateway.example.com/v1/")
            ),
            "https://gateway.example.com/v1/chat/completions"
        );
    }

    #[test]
    fn orcarouter_parses_models_and_dynamic_pricing() {
        let body = r#"{"data":[
            {"id":"anthropic/claude-3.7-sonnet","name":"Claude 3.7 Sonnet","pricing":{"prompt":"0.000003","completion":"0.000015"}},
            {"id":"deepseek/deepseek-v4.1-flash","pricing":{"input":0.00000027,"output":0.0000011}},
            {"id":"openai/gpt-4.1"}
        ]}"#;
        let models = parse_models_response(AiProvider::OrcaRouter, body).unwrap();
        assert_eq!(models.len(), 3);
        let claude = models
            .iter()
            .find(|model| model.id.contains("claude"))
            .unwrap();
        assert!((claude.input_usd_per_1m - 3.0).abs() < 1.0e-9);
        assert!((claude.output_usd_per_1m - 15.0).abs() < 1.0e-9);
        assert_eq!(claude.display_name, "Claude 3.7 Sonnet");
        let deepseek = models
            .iter()
            .find(|model| model.id.contains("deepseek"))
            .unwrap();
        assert!((deepseek.input_usd_per_1m - 0.27).abs() < 1.0e-9);
        assert!((deepseek.output_usd_per_1m - 1.10).abs() < 1.0e-9);
        let gpt = models
            .iter()
            .find(|model| model.id.contains("gpt"))
            .unwrap();
        // No pricing block: fall back to the model-ID pricing table.
        assert!((gpt.input_usd_per_1m - 2.0).abs() < 1.0e-9);
        assert!((gpt.output_usd_per_1m - 8.0).abs() < 1.0e-9);
    }

    #[test]
    fn orcarouter_falls_back_by_model_id_for_routed_families() {
        assert_eq!(
            lookup_model_pricing(AiProvider::OrcaRouter, "google/gemini-2.5-pro"),
            (1.25, 10.00, 0.3125)
        );
        assert_eq!(
            lookup_model_pricing(AiProvider::OrcaRouter, "moonshotai/kimi-k2"),
            (0.60, 2.50, 0.06)
        );
        assert_eq!(
            lookup_model_pricing(AiProvider::OrcaRouter, "deepseek/deepseek-reasoner"),
            (0.55, 2.19, 0.14)
        );
        assert!(default_curated_models(AiProvider::OrcaRouter)
            .iter()
            .all(|model| model.input_usd_per_1m > 0.0));
    }

    #[test]
    fn per_provider_credentials_and_models_do_not_clobber() {
        let mut settings = AiSettings::default();
        *settings.api_key_mut(AiProvider::OrcaRouter) = "sk-orca".to_owned();
        *settings.base_url_mut(AiProvider::OrcaRouter) = "https://orca.example/v1".to_owned();
        settings.set_selected_model(AiProvider::OrcaRouter, "deepseek/deepseek-v4.1-flash");
        *settings.api_key_mut(AiProvider::DeepSeek) = "sk-deepseek".to_owned();
        settings.set_selected_model(AiProvider::DeepSeek, "deepseek-reasoner");

        assert_eq!(settings.api_key(AiProvider::OrcaRouter), "sk-orca");
        assert_eq!(settings.api_key(AiProvider::DeepSeek), "sk-deepseek");
        assert_eq!(
            settings.base_url(AiProvider::OrcaRouter),
            "https://orca.example/v1"
        );
        assert_eq!(settings.base_url(AiProvider::DeepSeek), "");
        assert_eq!(
            settings.selected_model_id(AiProvider::OrcaRouter),
            Some("deepseek/deepseek-v4.1-flash")
        );
        assert_eq!(
            settings.selected_model_id(AiProvider::DeepSeek),
            Some("deepseek-reasoner")
        );
    }

    #[test]
    fn settings_round_trip_preserves_per_provider_credentials() {
        let root = temp_project();
        let mut settings = AiSettings::default();
        *settings.api_key_mut(AiProvider::OrcaRouter) = "sk-orca".to_owned();
        *settings.base_url_mut(AiProvider::OrcaRouter) = "https://orca.example/v1".to_owned();
        settings.set_selected_model(AiProvider::OrcaRouter, "deepseek/deepseek-v4.1-flash");
        *settings.api_key_mut(AiProvider::DeepSeek) = "sk-deepseek".to_owned();
        settings.set_selected_model(AiProvider::DeepSeek, "deepseek-reasoner");
        settings.save(&root).unwrap();

        let loaded = AiSettings::load(&root);
        assert_eq!(loaded.api_key(AiProvider::OrcaRouter), "sk-orca");
        assert_eq!(loaded.api_key(AiProvider::DeepSeek), "sk-deepseek");
        assert_eq!(
            loaded.base_url(AiProvider::OrcaRouter),
            "https://orca.example/v1"
        );
        assert_eq!(
            loaded.selected_model_id(AiProvider::OrcaRouter),
            Some("deepseek/deepseek-v4.1-flash")
        );
        assert_eq!(
            loaded.selected_model_id(AiProvider::DeepSeek),
            Some("deepseek-reasoner")
        );
    }

    #[test]
    fn legacy_settings_migrate_into_per_provider_maps() {
        let root = temp_project();
        let legacy = r#"(
            provider: DeepSeek,
            api_keys: {"deepseek": "sk-legacy"},
            model_id: "deepseek-reasoner",
            custom_base_url: "https://legacy.example/v1",
            model_cache: {},
            input_override: None,
            output_override: None,
            cached_override: None,
        )"#;
        fs::write(root.join(AI_SETTINGS_FILE), legacy).unwrap();
        let loaded = AiSettings::load(&root);
        assert_eq!(loaded.api_key(AiProvider::DeepSeek), "sk-legacy");
        assert_eq!(
            loaded.base_url(AiProvider::DeepSeek),
            "https://legacy.example/v1"
        );
        assert_eq!(
            loaded.selected_model_id(AiProvider::DeepSeek),
            Some("deepseek-reasoner")
        );
    }

    #[test]
    fn orcarouter_legacy_com_base_urls_migrate_to_ai_on_load() {
        let root = temp_project();
        let legacy = r#"(
            provider: OrcaRouter,
            provider_base_urls: {"orcarouter": "https://api.orcarouter.com/v1"},
            custom_base_url: "https://api.orcarouter.com/v1",
        )"#;
        fs::write(root.join(AI_SETTINGS_FILE), legacy).unwrap();
        let loaded = AiSettings::load(&root);
        assert_eq!(
            loaded.base_url(AiProvider::OrcaRouter),
            "https://api.orcarouter.ai/v1"
        );
        assert_eq!(loaded.custom_base_url, "https://api.orcarouter.ai/v1");

        let root = temp_project();
        let legacy = r#"(
            provider: OrcaRouter,
            custom_base_url: "https://api.orcarouter.com/v1",
        )"#;
        fs::write(root.join(AI_SETTINGS_FILE), legacy).unwrap();
        let loaded = AiSettings::load(&root);
        assert_eq!(
            loaded.base_url(AiProvider::OrcaRouter),
            "https://api.orcarouter.ai/v1"
        );
        assert_eq!(loaded.custom_base_url, "https://api.orcarouter.ai/v1");
    }

    #[test]
    fn filter_models_matches_all_tokens_case_insensitively() {
        let ids = [
            "deepseek-chat",
            "deepseek-reasoner",
            "anthropic/claude-3.7-sonnet",
            "anthropic/claude-opus-4",
            "google/gemini-2.5-pro",
            "google/gemini-2.5-flash",
            "google/gemini-2.0-flash",
            "openai/gpt-4.1",
            "openai/gpt-4.1-mini",
            "openai/gpt-4o",
            "openai/gpt-4o-mini",
            "moonshotai/kimi-k2",
            "xai/grok-3",
            "xai/grok-3-mini",
            "mistral/mistral-large",
            "mistral/codestral",
            "meta/llama-3.3-70b",
            "qwen/qwen-2.5-coder",
            "deepseek/deepseek-v4.1-flash",
            "orcarouter/deepseek-v4.1-flash",
        ];
        let models: Vec<AiModelInfo> = ids
            .iter()
            .map(|id| AiModelInfo::new(*id, *id, 1.0, 2.0, 0.5))
            .collect();

        assert_eq!(filter_models(&models, "").len(), ids.len());

        let gemini_pro: Vec<&str> = filter_models(&models, "gemini pro")
            .iter()
            .map(|model| model.id.as_str())
            .collect();
        assert_eq!(gemini_pro, vec!["google/gemini-2.5-pro"]);

        let sonnet: Vec<&str> = filter_models(&models, "SONNET")
            .iter()
            .map(|model| model.id.as_str())
            .collect();
        assert_eq!(sonnet, vec!["anthropic/claude-3.7-sonnet"]);

        let deepseek: Vec<&str> = filter_models(&models, "deepseek")
            .iter()
            .map(|model| model.id.as_str())
            .collect();
        assert_eq!(
            deepseek,
            vec![
                "deepseek-chat",
                "deepseek-reasoner",
                "deepseek/deepseek-v4.1-flash",
                "orcarouter/deepseek-v4.1-flash"
            ]
        );

        let flash: Vec<&str> = filter_models(&models, "deep flash")
            .iter()
            .map(|model| model.id.as_str())
            .collect();
        assert_eq!(
            flash,
            vec![
                "deepseek/deepseek-v4.1-flash",
                "orcarouter/deepseek-v4.1-flash"
            ]
        );
    }
}
