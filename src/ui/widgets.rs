//! Custom TUI widgets — `SPEC.md` §6.B (segmented capacity bars, throughput
//! sparklines, semantic status pills). Rendered straight through the ratatui
//! `Buffer` API: no `Layout`, no panics on degenerate input.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Style};
use ratatui::widgets::Widget;

// ---------------------------------------------------------------------------
// SegmentedBar
// ---------------------------------------------------------------------------

/// Horizontal capacity bar: `██████████░░░░░░░░░░▒▒`.
///
/// Filled `█` covers `used/total`, optional `▒` slice marks unattributed
/// memory (zombie processes per `SPEC.md` §6.C), remainder is `░`. When
/// `total == 0` (or `used > total` from racy telemetry) the bar degrades
/// gracefully instead of dividing by zero or overflowing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentedBar {
    pub used: u64,
    pub total: u64,
    pub width: u16,
    /// Bytes on the GPU that no `LoadedInstance` claims (`hw.unattributed_vram_bytes`).
    pub unattributed: u64,
}

impl SegmentedBar {
    pub fn new(used: u64, total: u64, width: u16) -> Self {
        Self { used, total, width, unattributed: 0 }
    }

    /// Builder for the `▒` unattributed slice.
    pub fn with_unattributed(mut self, unattributed: u64) -> Self {
        self.unattributed = unattributed;
        self
    }

    /// Pure slice computation — unit-testable without a `Buffer`.
    /// Returns `(filled, unattributed)` cell counts summing to `<= width`.
    fn slices(&self, width: u16) -> (u16, u16) {
        let w = width.min(self.width) as u64;
        if w == 0 {
            return (0, 0);
        }
        if self.total == 0 {
            return (0, 0);
        }
        let filled = (self.used.min(self.total).saturating_mul(w) / self.total).min(w);
        // Unattributed slice takes whatever room is left after the used fill,
        // capped so the two never overflow the bar.
        let unattr = (self.unattributed.saturating_mul(w) / self.total)
            .min(w.saturating_sub(filled));
        (filled as u16, unattr as u16)
    }
}

impl Widget for SegmentedBar {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let width = area.width.min(self.width);
        if width == 0 || area.height == 0 {
            return;
        }
        let (filled, unattr) = self.slices(width);
        for i in 0..width {
            let symbol = if i < filled {
                "█"
            } else if i < filled + unattr {
                "▒"
            } else {
                "░"
            };
            let cell = &mut buf[(area.x + i, area.y)];
            cell.set_symbol(symbol);
        }
    }
}

impl SegmentedBar {
    /// Render the bar as a plain string for use inside `Span`s
    /// (`Line`/`Paragraph` composition) without needing a `Buffer`.
    pub fn render_to_string(&self) -> String {
        let (filled, unattr) = self.slices(self.width);
        let mut out = String::new();
        for i in 0..self.width {
            out.push_str(if i < filled {
                "█"
            } else if i < filled + unattr {
                "▒"
            } else {
                "░"
            });
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Sparkline2
// ---------------------------------------------------------------------------

/// Braille sparkline of a metric history (e.g. `gen_tps` samples), `▁▂▃▄▅▆▇█`.
#[derive(Debug, Clone, PartialEq)]
pub struct Sparkline2 {
    pub data: Vec<f64>,
    pub color: Color,
}

impl Sparkline2 {
    pub fn new(data: Vec<f64>, color: Color) -> Self {
        Self { data, color }
    }

    /// Map samples to the 8-level block ramp. Pure — no clock, no panics:
    /// empty input → empty string, flat input → all `█`.
    pub fn to_braille(&self) -> String {
        const LEVELS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
        if self.data.is_empty() {
            return String::new();
        }
        let min = self.data.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = self.data.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let span = max - min;
        self.data
            .iter()
            .map(|v| {
                if !v.is_finite() {
                    return LEVELS[0];
                }
                let level = if span <= f64::EPSILON {
                    7 // flat series: peak level, monotonic mapping preserved
                } else {
                    (((v - min) / span) * 7.0).round().clamp(0.0, 7.0) as usize
                };
                LEVELS[level]
            })
            .collect()
    }
}

impl Widget for Sparkline2 {
    fn render(self, area: Rect, buf: &mut Buffer) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        let s = self.to_braille();
        let style = Style::new().fg(self.color);
        for (i, ch) in s.chars().take(area.width as usize).enumerate() {
            let cell = &mut buf[(area.x + i as u16, area.y)];
            cell.set_char(ch);
            cell.set_style(style);
        }
    }
}

// ---------------------------------------------------------------------------
// StatusPill
// ---------------------------------------------------------------------------

/// Semantic status pill rendered as `[ ● READY ]` in its palette color.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatusPill<'a> {
    pub text: &'a str,
    pub color: Color,
}

impl<'a> StatusPill<'a> {
    pub fn new(text: &'a str, color: Color) -> Self {
        Self { text, color }
    }
}

impl Widget for StatusPill<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        let full = format!("[ {} ]", self.text);
        let style = Style::new().fg(self.color);
        for (i, ch) in full.chars().take(area.width as usize).enumerate() {
            let cell = &mut buf[(area.x + i as u16, area.y)];
            cell.set_char(ch);
            cell.set_style(style);
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn symbols(bar: SegmentedBar, width: u16) -> Vec<String> {
        let area = Rect::new(0, 0, width, 1);
        let mut buf = Buffer::empty(area);
        bar.render(area, &mut buf);
        (0..width)
            .map(|x| buf[(x, 0)].symbol().to_string())
            .collect()
    }

    #[test]
    fn bar_half_full() {
        let s = symbols(SegmentedBar::new(50, 100, 10), 10);
        assert_eq!(s.iter().filter(|c| c.as_str() == "█").count(), 5);
        assert_eq!(s.iter().filter(|c| c.as_str() == "░").count(), 5);
    }

    #[test]
    fn bar_with_unattributed_slice() {
        // 50 used + 30 unattributed of 100 across 10 cells → 5 █ + 3 ▒ + 2 ░
        let bar = SegmentedBar::new(50, 100, 10).with_unattributed(30);
        let s = symbols(bar, 10);
        assert_eq!(s.iter().filter(|c| c.as_str() == "█").count(), 5);
        assert_eq!(s.iter().filter(|c| c.as_str() == "▒").count(), 3);
        assert_eq!(s.iter().filter(|c| c.as_str() == "░").count(), 2);
    }

    #[test]
    fn bar_degenerates_safely() {
        // total == 0 → all empty, no division by zero
        let s = symbols(SegmentedBar::new(10, 0, 4), 4);
        assert!(s.iter().all(|c| c.as_str() == "░"));
        // used > total (racy telemetry) → fully filled, no overflow
        let s = symbols(SegmentedBar::new(120, 100, 4), 4);
        assert!(s.iter().all(|c| c.as_str() == "█"));
        // zero width never panics
        symbols(SegmentedBar::new(5, 10, 0), 0);
    }

    #[test]
    fn bar_caps_at_render_width() {
        let s = symbols(SegmentedBar::new(100, 100, 20), 6);
        assert!(s.iter().all(|c| c.as_str() == "█"));
    }

    #[test]
    fn braille_empty_data_is_empty_string() {
        assert_eq!(Sparkline2::new(vec![], Color::Green).to_braille(), "");
    }

    #[test]
    fn braille_covers_all_eight_levels() {
        let data = (0..8).map(|i| i as f64).collect();
        assert_eq!(Sparkline2::new(data, Color::Green).to_braille(), "▁▂▃▄▅▆▇█");
    }

    #[test]
    fn braille_monotonic_mapping() {
        let data = vec![1.0, 2.0, 3.0, 10.0, 20.0, 100.0];
        let out = Sparkline2::new(data, Color::Green).to_braille();
        let levels: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
        let mut prev = 0usize;
        for ch in out.chars() {
            let idx = levels.iter().position(|l| *l == ch).expect("ramp char");
            assert!(idx >= prev, "levels must be non-decreasing for increasing data");
            prev = idx;
        }
        assert_eq!(prev, 7, "max value maps to the top level");
    }

    #[test]
    fn braille_flat_series_is_all_peak() {
        assert_eq!(Sparkline2::new(vec![5.0, 5.0, 5.0], Color::Green).to_braille(), "███");
        assert_eq!(Sparkline2::new(vec![42.0], Color::Green).to_braille(), "█");
    }

    #[test]
    fn braille_handles_nan_without_panicking() {
        let out = Sparkline2::new(vec![f64::NAN, 1.0, 2.0], Color::Green).to_braille();
        assert_eq!(out.chars().count(), 3);
    }

    #[test]
    fn pill_renders_padded_bracket_span() {
        let area = Rect::new(0, 0, 12, 1);
        let mut buf = Buffer::empty(area);
        StatusPill::new("● READY", Color::Green).render(area, &mut buf);
        let rendered: String = (0..11).map(|x| buf[(x, 0)].symbol()).collect();
        assert_eq!(rendered, "[ ● READY ]");
        assert_eq!(buf[(0, 0)].fg, Color::Green);
    }

    #[test]
    fn pill_truncates_to_area() {
        let area = Rect::new(0, 0, 5, 1);
        let mut buf = Buffer::empty(area);
        StatusPill::new("● LOADING", Color::Yellow).render(area, &mut buf);
        let rendered: String = (0..5).map(|x| buf[(x, 0)].symbol()).collect();
        assert_eq!(rendered.chars().count(), 5);
    }
}

// ---------------------------------------------------------------------------
// Clipboard (OSC 52) — terminal-native copy without external deps
// ---------------------------------------------------------------------------

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Minimal standard base64 (RFC 4648, padding) — enough for OSC 52 payloads.
pub fn base64(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(B64[(n >> 18) as usize & 63] as char);
        out.push(B64[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            B64[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// `copy <text>` via the OSC 52 escape sequence (works in tmux/kitty/alacritty
/// with clipboard passthrough; silently ignored elsewhere).
pub fn osc52_copy(text: &str) -> String {
    format!("\x1b]52;c;{}\x07", base64(text.as_bytes()))
}

#[cfg(test)]
mod base64_tests {
    use super::*;

    #[test]
    fn base64_vectors() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn osc52_wraps_payload() {
        let seq = osc52_copy("m");
        assert!(seq.starts_with("\x1b]52;c;"));
        assert!(seq.ends_with("\x07"));
        assert!(seq.contains("bQ=="));
    }
}
