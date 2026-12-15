//! Auto-calibrador de threshold orientado por feedback (PR 86/100).
//! Mantém janela deslizante limitada de feedbacks positivos/negativos com
//! guarda de amostras mínimas, histerese anti-oscilação e passo limitado.

use std::collections::VecDeque;
use std::sync::{Mutex, PoisonError};

use serde::{Deserialize, Serialize};

/// Parâmetros do calibrador automático.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CalibratorConfig {
    pub min_threshold: f32,
    pub max_threshold: f32,
    pub window_size: usize,
    pub min_samples: usize,
    pub step_size: f32,
    pub target_negative_rate: f64,
    pub hysteresis: f64,
}

impl Default for CalibratorConfig {
    fn default() -> Self {
        Self {
            min_threshold: 0.75,
            max_threshold: 0.98,
            window_size: 64,
            min_samples: 10,
            step_size: 0.01,
            target_negative_rate: 0.05,
            hysteresis: 0.03,
        }
    }
}

impl CalibratorConfig {
    /// # Errors
    /// Retorna erro estático se limites, janela, passo ou histerese forem inválidos.
    pub fn validate(&self) -> Result<(), &'static str> {
        let ok_t = self.min_threshold.is_finite()
            && self.max_threshold.is_finite()
            && self.min_threshold > 0.0
            && self.min_threshold <= self.max_threshold
            && self.max_threshold <= 1.0;
        let ok_step = self.step_size.is_finite() && self.step_size > 0.0 && self.step_size <= 0.25;
        let ok_rates = (0.0..=1.0).contains(&self.target_negative_rate)
            && (0.0..=0.5).contains(&self.hysteresis);
        if ok_t && ok_step && ok_rates && self.window_size > 0 && self.min_samples > 0 {
            return Ok(());
        }
        Err("auto_calibrate: configuração inválida")
    }
}

/// Feedback de um hit avaliado pelo usuário ou avaliador.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct FeedbackEvent {
    pub positive: bool,
    pub score: f32,
}

/// Estado atual da calibração exposto em `GET /admin/calibration`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct CalibrationSnapshot {
    pub current_threshold: f32,
    pub sample_count: usize,
    pub window_len: usize,
    pub negative_rate: f64,
    pub adjustments: u64,
}

#[derive(Debug)]
struct State {
    threshold: f32,
    window: VecDeque<FeedbackEvent>,
    adjustments: u64,
    total_samples: usize,
}

/// Calibrador thread-safe protegido por `Mutex`.
#[derive(Debug)]
pub struct AutoCalibrator {
    cfg: CalibratorConfig,
    state: Mutex<State>,
}

impl AutoCalibrator {
    /// Cria o calibrador com `initial_threshold` clampado em `[min_threshold, max_threshold]`.
    ///
    /// # Errors
    /// [`CalibratorConfig::validate`] se a configuração for inválida.
    pub fn new(cfg: CalibratorConfig, initial_threshold: f32) -> Result<Self, &'static str> {
        cfg.validate()?;
        let threshold = if initial_threshold.is_finite() {
            initial_threshold.clamp(cfg.min_threshold, cfg.max_threshold)
        } else {
            cfg.min_threshold
        };
        Ok(Self {
            cfg,
            state: Mutex::new(State {
                threshold,
                window: VecDeque::with_capacity(cfg.window_size),
                adjustments: 0,
                total_samples: 0,
            }),
        })
    }

    #[must_use]
    pub fn current_threshold(&self) -> f32 {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .threshold
    }

    #[must_use]
    pub fn snapshot(&self) -> CalibrationSnapshot {
        let st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        snapshot_of(&st)
    }

    /// Registra um feedback e ajusta o threshold se fora da banda de histerese.
    ///
    /// # Errors
    /// Retorna erro estático se `ev.score` for inválido.
    pub fn record_feedback(&self, ev: FeedbackEvent) -> Result<CalibrationSnapshot, &'static str> {
        if !ev.score.is_finite() || !(0.0..=1.0).contains(&ev.score) {
            return Err("score de feedback fora de [0, 1]");
        }
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.window.len() >= self.cfg.window_size {
            st.window.pop_front();
        }
        st.window.push_back(ev);
        st.total_samples += 1;

        if st.window.len() >= self.cfg.min_samples {
            let neg = st.window.iter().filter(|f| !f.positive).count();
            #[allow(clippy::cast_precision_loss)]
            let rate = neg as f64 / st.window.len() as f64;
            let upper = self.cfg.target_negative_rate + self.cfg.hysteresis;
            let lower = (self.cfg.target_negative_rate - self.cfg.hysteresis).max(0.0);
            let next = if rate > upper {
                (st.threshold + self.cfg.step_size).min(self.cfg.max_threshold)
            } else if rate < lower {
                (st.threshold - self.cfg.step_size).max(self.cfg.min_threshold)
            } else {
                st.threshold
            };
            if (next - st.threshold).abs() > f32::EPSILON {
                st.threshold = next;
                st.adjustments += 1;
            }
        }
        Ok(snapshot_of(&st))
    }
}

fn snapshot_of(st: &State) -> CalibrationSnapshot {
    let neg = st.window.iter().filter(|f| !f.positive).count();
    #[allow(clippy::cast_precision_loss)]
    let negative_rate = if st.window.is_empty() {
        0.0
    } else {
        neg as f64 / st.window.len() as f64
    };
    CalibrationSnapshot {
        current_threshold: st.threshold,
        sample_count: st.total_samples,
        window_len: st.window.len(),
        negative_rate,
        adjustments: st.adjustments,
    }
}
