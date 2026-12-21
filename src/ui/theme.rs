//! TUI theme — `SPEC.md` §6.B palette & accessibility.
//!
//! Truecolor neutral theme: terminal default background, muted slate borders and
//! labels, distinct per-provider badge colors (cyan Ollama, violet LM Studio,
//! emerald llama.cpp, amber vLLM, rose SGLang, blue HF/MLX). Falls back to the
//! basic 8/16-color set when truecolor is unsupported, and to `Color::Reset`
//! everywhere when `NO_COLOR` is set or `--no-color` is passed.

use ratatui::style::Color;

use crate::model::InstanceState;

/// Palette used by every TUI zone (`SPEC.md` §6.B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Theme {
    pub border: Color,
    pub label: Color,
    pub dim: Color,
    pub ok: Color,
    pub warn: Color,
    pub err: Color,
    pub provider_ollama: Color,
    pub provider_lmstudio: Color,
    pub provider_llamacpp: Color,
    pub provider_vllm: Color,
    pub provider_sglang: Color,
    pub provider_hf: Color,
}

impl Theme {
    /// Detect the palette from `--no-color` plus the environment.
    ///
    /// Precedence (`SPEC.md` §6.B): `NO_COLOR` → everything reset;
    /// truecolor support (`COLORTERM=truecolor` / `TERM` kitty or 24-bit) →
    /// full palette; otherwise basic 8/16-color approximations.
    pub fn detect(no_color: bool) -> Self {
        let no_color_env = std::env::var_os("NO_COLOR").is_some();
        let colorterm = std::env::var("COLORTERM").ok();
        let term = std::env::var("TERM").ok();
        Self::detect_with(no_color, no_color_env, colorterm.as_deref(), term.as_deref())
    }

    /// Pure core of [`Theme::detect`] so color detection stays unit-testable
    /// without mutating process environment state.
    pub fn detect_with(
        no_color: bool,
        no_color_env: bool,
        colorterm: Option<&str>,
        term: Option<&str>,
    ) -> Self {
        if no_color || no_color_env {
            return Self::all_reset();
        }
        if supports_truecolor(colorterm, term) {
            Self::truecolor()
        } else {
            Self::basic()
        }
    }

    /// Map a provider badge label (`ProviderKind::label()`) to its palette color.
    /// Unknown labels degrade to the neutral label color — never panic.
    pub fn provider_color(&self, label: &str) -> Color {
        match label {
            "ollama" => self.provider_ollama,
            "lmstudio" => self.provider_lmstudio,
            "llama.cpp" => self.provider_llamacpp,
            "vllm" => self.provider_vllm,
            "sglang" => self.provider_sglang,
            "hf" | "mlx" | "hf/mlx" => self.provider_hf,
            _ => self.label,
        }
    }

    /// Semantic status pill: `● READY` / `◐ LOADING` / `▲ BUSY` / `○ IDLE` /
    /// `✕ ERROR` / `◌ EVICTING` with its palette color.
    pub fn status_glyph_and_color(state: InstanceState, theme: &Self) -> (&'static str, Color) {
        let color = match state {
            InstanceState::Ready => theme.ok,
            InstanceState::Loading | InstanceState::Busy => theme.warn,
            InstanceState::Idle | InstanceState::Evicting => theme.dim,
            InstanceState::Error => theme.err,
        };
        (state.glyph(), color)
    }

    fn all_reset() -> Self {
        Self {
            border: Color::Reset,
            label: Color::Reset,
            dim: Color::Reset,
            ok: Color::Reset,
            warn: Color::Reset,
            err: Color::Reset,
            provider_ollama: Color::Reset,
            provider_lmstudio: Color::Reset,
            provider_llamacpp: Color::Reset,
            provider_vllm: Color::Reset,
            provider_sglang: Color::Reset,
            provider_hf: Color::Reset,
        }
    }

    /// Full truecolor palette (muted slate chrome + Tailwind-adjacent badges).
    fn truecolor() -> Self {
        Self {
            border: Color::Rgb(90, 100, 115),    // muted slate
            label: Color::Rgb(148, 163, 184),    // slate-400
            dim: Color::Rgb(100, 108, 120),      // dim slate
            ok: Color::Rgb(52, 211, 153),        // emerald
            warn: Color::Rgb(245, 180, 60),      // amber
            err: Color::Rgb(248, 100, 112),      // red/rose
            provider_ollama: Color::Rgb(56, 215, 255),   // cyan
            provider_lmstudio: Color::Rgb(167, 120, 255), // violet
            provider_llamacpp: Color::Rgb(80, 230, 160),  // emerald
            provider_vllm: Color::Rgb(255, 190, 70),      // amber
            provider_sglang: Color::Rgb(255, 120, 160),   // rose
            provider_hf: Color::Rgb(90, 160, 255),        // blue
        }
    }

    /// Basic 8/16-color approximations for terminals without truecolor.
    fn basic() -> Self {
        Self {
            border: Color::DarkGray,
            label: Color::Gray,
            dim: Color::DarkGray,
            ok: Color::Green,
            warn: Color::Yellow,
            err: Color::Red,
            provider_ollama: Color::Cyan,
            provider_lmstudio: Color::Magenta,
            provider_llamacpp: Color::Green,
            provider_vllm: Color::Yellow,
            provider_sglang: Color::Red,
            provider_hf: Color::Blue,
        }
    }
}

/// Truecolor support: `COLORTERM=truecolor|24bit`, or a known 24-bit TERM
/// (kitty, -direct, -truecolor suffixes).
fn supports_truecolor(colorterm: Option<&str>, term: Option<&str>) -> bool {
    if let Some(ct) = colorterm {
        let ct = ct.to_ascii_lowercase();
        if ct == "truecolor" || ct == "24bit" {
            return true;
        }
    }
    let Some(t) = term else { return false };
    let t = t.to_ascii_lowercase();
    t == "xterm-kitty" || t == "kitty" || t.ends_with("-truecolor") || t.ends_with("-direct")
}

#[cfg(test)]
mod tests {
    use super::*;

    const RESET: Theme = Theme {
        border: Color::Reset,
        label: Color::Reset,
        dim: Color::Reset,
        ok: Color::Reset,
        warn: Color::Reset,
        err: Color::Reset,
        provider_ollama: Color::Reset,
        provider_lmstudio: Color::Reset,
        provider_llamacpp: Color::Reset,
        provider_vllm: Color::Reset,
        provider_sglang: Color::Reset,
        provider_hf: Color::Reset,
    };

    fn is_reset(t: &Theme) -> bool {
        *t == RESET
    }

    #[test]
    fn no_color_flag_disables_everything() {
        assert!(is_reset(&Theme::detect_with(true, false, Some("truecolor"), Some("xterm-256color"))));
    }

    #[test]
    fn no_color_env_disables_everything() {
        assert!(is_reset(&Theme::detect_with(false, true, Some("truecolor"), Some("xterm-kitty"))));
        // NO_COLOR wins even when both flag and truecolor are present.
        assert!(is_reset(&Theme::detect_with(true, true, Some("truecolor"), None)));
    }

    #[test]
    fn truecolor_via_colorterm() {
        let t = Theme::detect_with(false, false, Some("truecolor"), None);
        assert_eq!(t.provider_ollama, Color::Rgb(56, 215, 255));
        assert_eq!(t.border, Color::Rgb(90, 100, 115));
    }

    #[test]
    fn truecolor_via_kitty_term() {
        let t = Theme::detect_with(false, false, None, Some("xterm-kitty"));
        assert_eq!(t.provider_lmstudio, Color::Rgb(167, 120, 255));
    }

    #[test]
    fn no_truecolor_falls_back_to_basic_16() {
        let t = Theme::detect_with(false, false, None, Some("xterm"));
        assert_eq!(t.provider_ollama, Color::Cyan);
        assert_eq!(t.provider_lmstudio, Color::Magenta);
        assert_eq!(t.ok, Color::Green);
        assert_eq!(t.err, Color::Red);
    }

    #[test]
    fn missing_env_falls_back_to_basic_16() {
        let t = Theme::detect_with(false, false, None, None);
        assert_eq!(t.provider_vllm, Color::Yellow);
        assert_eq!(t.provider_hf, Color::Blue);
    }

    #[test]
    fn provider_color_maps_badges() {
        let t = Theme::truecolor();
        assert_eq!(t.provider_color("ollama"), t.provider_ollama);
        assert_eq!(t.provider_color("llama.cpp"), t.provider_llamacpp);
        assert_eq!(t.provider_color("vllm"), t.provider_vllm);
        assert_eq!(t.provider_color("sglang"), t.provider_sglang);
        assert_eq!(t.provider_color("hf"), t.provider_hf);
        assert_eq!(t.provider_color("lmstudio"), t.provider_lmstudio);
        // Unknown labels never panic — neutral fallback.
        assert_eq!(t.provider_color("jan"), t.label);
        assert_eq!(t.provider_color(""), t.label);
    }

    #[test]
    fn status_glyph_and_color_matches_state() {
        let t = Theme::truecolor();
        assert_eq!(Theme::status_glyph_and_color(InstanceState::Ready, &t), ("●", t.ok));
        assert_eq!(Theme::status_glyph_and_color(InstanceState::Loading, &t), ("◐", t.warn));
        assert_eq!(Theme::status_glyph_and_color(InstanceState::Busy, &t), ("▲", t.warn));
        assert_eq!(Theme::status_glyph_and_color(InstanceState::Idle, &t), ("○", t.dim));
        assert_eq!(Theme::status_glyph_and_color(InstanceState::Error, &t), ("✕", t.err));
        assert_eq!(Theme::status_glyph_and_color(InstanceState::Evicting, &t), ("◌", t.dim));
    }

    #[test]
    fn reset_theme_pills_stay_reset() {
        let t = Theme::detect(true);
        let (_, color) = Theme::status_glyph_and_color(InstanceState::Ready, &t);
        assert_eq!(color, Color::Reset);
    }
}
