//! Limiar semântico adaptativo baseado no comprimento/tokens do prompt.
//!
//! Prompts curtos carregam menos contexto lexical e exigem maior proximidade
//! cosseno (`max_threshold`); prompts longos relaxam monotonicamente até
//! `min_threshold` conforme a curva configurada (`linear`, `logarithmic` ou
//! `exponential`). Desligado por padrão para preservar o contrato explícito.

use std::str::FromStr;

use semantic_cache_rs::TokenMeter;
use serde::Deserialize;

const EXP_RATE: f64 = 3.0;

/// Curva monotônica entre `max_threshold` (curtos) e `min_threshold` (longos).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AdaptiveCurve {
    Linear,
    #[default]
    Logarithmic,
    Exponential,
}

impl FromStr for AdaptiveCurve {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "linear" => Ok(Self::Linear),
            "logarithmic" => Ok(Self::Logarithmic),
            "exponential" => Ok(Self::Exponential),
            _ => Err(()),
        }
    }
}

/// Parâmetros da adaptação dinâmica de limiar por tamanho de prompt.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AdaptiveThresholdConfig {
    pub enabled: bool,
    pub min_threshold: f32,
    pub max_threshold: f32,
    pub short_tokens: usize,
    pub long_tokens: usize,
    pub curve: AdaptiveCurve,
    /// Quando `true`, garante ao menos o piso adaptativo mesmo se `threshold` vier na requisição.
    pub apply_floor: bool,
}

impl Default for AdaptiveThresholdConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_threshold: 0.85,
            max_threshold: 0.98,
            short_tokens: 4,
            long_tokens: 64,
            curve: AdaptiveCurve::Logarithmic,
            apply_floor: false,
        }
    }
}

impl AdaptiveThresholdConfig {
    /// Valida faixa `(0, 1]`, ordem `min_threshold <= max_threshold` e `short_tokens < long_tokens`.
    ///
    /// # Errors
    /// Mensagem descritiva se algum parâmetro estiver fora de faixa.
    pub fn validate(&self) -> Result<(), &'static str> {
        let valid_bounds = |v: f32| v.is_finite() && v > 0.0 && v <= 1.0;
        if !valid_bounds(self.min_threshold) || !valid_bounds(self.max_threshold) {
            return Err("similarity.adaptive thresholds devem estar em (0, 1]");
        }
        if self.min_threshold > self.max_threshold {
            return Err("similarity.adaptive: min_threshold <= max_threshold");
        }
        if self.short_tokens >= self.long_tokens {
            return Err("similarity.adaptive: short_tokens < long_tokens");
        }
        Ok(())
    }
}

/// Estimador O(N) sem alocações para comprimento do prompt em tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PromptTokenMeter;

impl TokenMeter for PromptTokenMeter {
    fn count_tokens(&self, text: &str) -> usize {
        let (mut words, mut chars, mut in_word) = (0usize, 0usize, false);
        for ch in text.chars() {
            chars += 1;
            if ch.is_whitespace() {
                in_word = false;
            } else if !in_word {
                in_word = true;
                words += 1;
            }
        }
        if words == 0 {
            0
        } else {
            words.max(chars.div_ceil(4))
        }
    }
}

/// Resolvedor imutável do limiar adaptativo por número de tokens ou [`TokenMeter`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveThreshold {
    cfg: AdaptiveThresholdConfig,
}

impl AdaptiveThreshold {
    /// Cria e valida o resolvedor a partir da configuração.
    ///
    /// # Errors
    /// Retorna erro de validação se `cfg` for inválida.
    pub fn new(cfg: AdaptiveThresholdConfig) -> Result<Self, &'static str> {
        cfg.validate()?;
        Ok(Self { cfg })
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.cfg.enabled
    }

    #[must_use]
    pub const fn config(&self) -> AdaptiveThresholdConfig {
        self.cfg
    }

    /// Calcula o limiar adaptativo para `tokens`, monotônico e limitado a `[min_threshold, max_threshold]`.
    #[must_use]
    pub fn for_tokens(&self, tokens: usize) -> f32 {
        if tokens <= self.cfg.short_tokens {
            return self.cfg.max_threshold;
        }
        if tokens >= self.cfg.long_tokens {
            return self.cfg.min_threshold;
        }
        let span = u32::try_from(self.cfg.long_tokens - self.cfg.short_tokens).unwrap_or(u32::MAX);
        let pos = u32::try_from(tokens - self.cfg.short_tokens)
            .unwrap_or(u32::MAX)
            .min(span);
        let (span_f, pos_f) = (f64::from(span), f64::from(pos));
        let progress = match self.cfg.curve {
            AdaptiveCurve::Linear => pos_f / span_f,
            AdaptiveCurve::Logarithmic => (1.0 + pos_f).ln() / (1.0 + span_f).ln(),
            AdaptiveCurve::Exponential => {
                (1.0 - (-EXP_RATE * (pos_f / span_f)).exp()) / (1.0 - (-EXP_RATE).exp())
            }
        }
        .clamp(0.0, 1.0);
        let (min_f, max_f) = (
            f64::from(self.cfg.min_threshold),
            f64::from(self.cfg.max_threshold),
        );
        #[allow(clippy::cast_possible_truncation)]
        let raw = (max_f - (max_f - min_f) * progress) as f32;
        raw.clamp(self.cfg.min_threshold, self.cfg.max_threshold)
    }

    /// Calcula o limiar adaptativo para `prompt` usando [`PromptTokenMeter`].
    #[must_use]
    pub fn for_prompt(&self, prompt: &str) -> f32 {
        self.for_prompt_with(prompt, &PromptTokenMeter)
    }

    /// Calcula o limiar adaptativo para `prompt` usando um [`TokenMeter`] plugável (ex.: `Tokenizer::count`).
    #[must_use]
    pub fn for_prompt_with<M: TokenMeter + ?Sized>(&self, prompt: &str, meter: &M) -> f32 {
        self.for_tokens(meter.count_tokens(prompt))
    }

    /// Resolve o limiar efetivo de uma consulta preservando compatibilidade com `threshold` explícito.
    #[must_use]
    pub fn resolve(&self, prompt: &str, explicit: Option<f32>, base_min: f32) -> f32 {
        match explicit {
            Some(t) if self.cfg.enabled && self.cfg.apply_floor => t.max(self.for_prompt(prompt)),
            Some(t) => t,
            None if self.cfg.enabled => self.for_prompt(prompt),
            None => base_min,
        }
    }
}
