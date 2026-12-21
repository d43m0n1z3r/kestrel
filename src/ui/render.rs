//! 3-zone adaptive TUI layout — `SPEC.md` §6.B, premium pass.
//!
//! Zone 1: header block (title bar with GPU/temp/power, VRAM + RAM gauges,
//! per-provider VRAM breakdown, throughput, warnings/flash). Zone 2: active
//! models table with row selection, sort indicator and (toggleable) detail
//! drawer on the right. Zone 3: tabbed bottom zone (Inventory / Storage &
//! Dupes / Slots / GPUs & PIDs / Logs) with a live key-hint footer that doubles
//! as the action-flash area.
//!
//! `draw` is deterministic: all time flows through the explicit `now` arg.

use chrono::{DateTime, Utc};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::symbols::border;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Cell, Clear, Paragraph, Row, Table, TableState};
use std::sync::Mutex;

/// Last-frame pane geometry for mouse hit-testing (written during render,
/// read by the input handler). Not serialized anywhere — pure UI plumbing.
#[derive(Debug, Clone, Default)]
pub struct PaneRect {
    pub x: u16,
    pub y: u16,
    pub w: u16,
    pub h: u16,
    /// First visible data row (table scroll offset).
    pub offset: usize,
}

#[derive(Debug, Clone, Default)]
pub struct Geometry {
    /// Tab title x-ranges on the tabs-zone top border row.
    pub tabs: Vec<(u16, u16)>,
    pub tabs_y: u16,
    pub models: Option<PaneRect>,
    pub inventory: Option<PaneRect>,
    pub storage: Option<PaneRect>,
    pub servers: Option<PaneRect>,
    pub hub: Option<PaneRect>,
    /// Hub tag lines in the details pane: (x, first-line y, visible count).
    pub hub_tags: Option<(u16, u16, u16)>,
    /// Clickable Hub title controls: (x0, x1, key-equivalent) on the title row.
    pub hub_title: Vec<(u16, u16, char)>,
    pub hub_title_y: u16,
}

static GEOMETRY: Mutex<Geometry> = Mutex::new(Geometry::new());

impl Geometry {
    const fn new() -> Self {
        Self {
            tabs: Vec::new(),
            tabs_y: 0,
            models: None,
            inventory: None,
            storage: None,
            servers: None,
            hub: None,
            hub_tags: None,
            hub_title: Vec::new(),
            hub_title_y: 0,
        }
    }
}

/// Snapshot of the last rendered geometry (for the mouse handler).
pub fn geometry() -> Geometry {
    GEOMETRY.lock().map(|g| g.clone()).unwrap_or_default()
}

fn set_geometry(f: impl FnOnce(&mut Geometry)) {
    if let Ok(mut g) = GEOMETRY.lock() {
        f(&mut g);
    }
}

fn pane(inner: Rect, offset: usize) -> PaneRect {
    PaneRect { x: inner.x, y: inner.y, w: inner.width, h: inner.height, offset }
}

use crate::model::{LoadedInstance, ModelAsset, Snapshot};
use crate::ui::theme::Theme;
use crate::ui::widgets::SegmentedBar;

/// Which zone owns keyboard focus (border highlight + input routing).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Focus {
    Header,
    Models,
    Tabs,
}

/// Zone-3 tab titles — `SPEC.md` §6.B mock.
pub const TAB_TITLES: [&str; 6] = [
    "Inventory",
    "Storage & Dupes",
    "Slots",
    "GPUs & PIDs",
    "Logs",
    "Hub",
];

/// Active-table sort key — cycles with `s`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortKey {
    Name,
    Vram,
    Tps,
}

impl SortKey {
    /// Title annotation for the active sort.
    pub fn label(self) -> &'static str {
        match self {
            Self::Name => "name",
            Self::Vram => "vram",
            Self::Tps => "tok/s",
        }
    }
}

/// The displayed (sorted + filtered) instance list — shared by the renderer
/// and the key dispatcher so selection indices always agree.
pub fn display_list(snap: &Snapshot, view: &super::ViewState) -> Vec<LoadedInstance> {
    let mut list: Vec<LoadedInstance> = snap
        .loaded
        .iter()
        .filter(|i| {
            let f = view.filter.trim().to_lowercase();
            f.is_empty()
                || i.instance_id.to_lowercase().contains(&f)
                || i
                    .model_asset_id
                    .as_deref()
                    .is_some_and(|a| a.to_lowercase().contains(&f))
                || i
                    .endpoint_url
                    .as_deref()
                    .is_some_and(|e| e.to_lowercase().contains(&f))
        })
        .cloned()
        .collect();
    sort_loaded(&mut list, view.sort);
    list
}

/// The Inventory tab's filtered asset list (stable order), shared by the
/// renderer and the key dispatcher — `l` loads from here.
pub fn display_inventory(snap: &Snapshot, view: &super::ViewState) -> Vec<ModelAsset> {
    let f = view.filter.trim().to_lowercase();
    snap.models
        .iter()
        .filter(|m| {
            f.is_empty()
                || m.canonical_id.to_lowercase().contains(&f)
                || m.display_name.to_lowercase().contains(&f)
        })
        .cloned()
        .collect()
}

/// The Hub tab's filtered catalog, shared by renderer + key dispatcher.
/// Filters on the Hub's own `\` search query — not the global `/` filter.
pub fn display_hub(view: &super::ViewState) -> Vec<crate::ops::hub::HubEntry> {
    let Some(cat) = &view.hub_models else {
        return Vec::new();
    };
    let f = view.hub_search.trim().to_lowercase();
    cat.entries
        .iter()
        .filter(|e| {
            f.is_empty()
                || e.name.to_lowercase().contains(&f)
                || e.desc.to_lowercase().contains(&f)
        })
        .cloned()
        .collect()
}

/// In-place sort: `Name` asc, `Vram` desc (biggest first), `Tps` desc.
pub fn sort_loaded(list: &mut [LoadedInstance], key: SortKey) {
    match key {
        SortKey::Name => list.sort_by(|a, b| a.instance_id.cmp(&b.instance_id)),
        SortKey::Vram => list.sort_by(|a, b| b.vram_bytes.cmp(&a.vram_bytes)),
        SortKey::Tps => list.sort_by(|a, b| {
            b.gen_tps
                .unwrap_or(0.0)
                .partial_cmp(&a.gen_tps.unwrap_or(0.0))
                .unwrap_or(std::cmp::Ordering::Equal)
        }),
    }
}

/// Render one full frame. `now` is injected so rendering stays pure and
/// unit-testable.
pub fn draw(
    frame: &mut ratatui::Frame,
    snap: &Snapshot,
    theme: &Theme,
    view: &super::ViewState,
    now: DateTime<Utc>,
) {
    let area = frame.area();
    let hint_h: u16 = if area.height >= 24 { 1 } else { 0 };
    let banner_h: u16 = if area.height >= 30 && area.width >= 72 {
        6 + u16::from(area.height >= 33)
    } else {
        0
    };
    let rows = snap
        .loaded
        .len()
        .min(area.height.saturating_sub(6 + hint_h + banner_h) as usize)
        as u16;
    let models_h = (3 + rows).max(4).min(area.height);

    // Vertical skeleton: banner · gauges · strip · content · hint.
    let [banner_z, gauges_z, strip_z, content_z, hint_z] = Layout::vertical([
        Constraint::Length(banner_h),
        Constraint::Length(4),
        Constraint::Length(1),
        Constraint::Min(0),
        Constraint::Length(hint_h),
    ])
    .areas::<5>(area);

    // Content: left = models + tabs; right = ALWAYS-ON details pane (≥100
    // cols). The pane follows the focused selection — no Enter toggle needed.
    let show_details = content_z.width >= 100;
    let [left_z, details_z] = if show_details {
        Layout::horizontal([Constraint::Min(56), Constraint::Length(48)])
            .areas::<2>(content_z)
    } else {
        [content_z, Rect::default()]
    };
    let [models_z, tabs_z] = Layout::vertical([Constraint::Length(models_h), Constraint::Min(0)])
        .areas::<2>(left_z);

    if banner_h > 0 {
        draw_banner(frame, banner_z, theme);
    }
    draw_gauge_row(frame, gauges_z, snap, theme, view, now);
    draw_status_strip(frame, strip_z, snap, theme, view, now);
    draw_active_models(frame, models_z, snap, theme, view, now);
    draw_tabs_zone(frame, tabs_z, snap, theme, view.filter.trim(), view, view.tab, now);
    if show_details {
        draw_details_pane(frame, details_z, snap, theme, view, now);
    }
    if hint_h > 0 {
        draw_hint(frame, hint_z, theme, view, now);
    }
    // Modal confirmations render last, centered over everything.
    draw_confirm_modal(frame, area, theme, view);
    draw_password_modal(frame, area, theme, view);
}

/// Centered sudo-password modal: typed characters render as `●` — the value
/// never appears anywhere.
fn draw_password_modal(
    frame: &mut ratatui::Frame,
    area: Rect,
    theme: &Theme,
    view: &super::ViewState,
) {
    let Some(p) = &view.password else { return };
    let width = (p.prompt.chars().count() as u16 + 8).clamp(48, 80).min(area.width);
    let height = 7.min(area.height);
    let x = area.x + (area.width.saturating_sub(width)) / 2;
    let y = area.y + (area.height.saturating_sub(height)) / 2;
    let rect = Rect { x, y, width, height };
    frame.render_widget(Clear, rect);
    let block = Block::bordered()
        .border_set(border::ROUNDED)
        .title(Span::styled(
            " ⚠ Sudo password ",
            Style::new().fg(theme.warn).bold(),
        ))
        .border_style(Style::new().fg(theme.warn));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);
    let dots: String = "●".repeat(p.buffer.chars().count());
    let lines = vec![
        Line::from(Span::raw(format!(" {}", p.prompt))),
        Line::from(""),
        Line::from(Span::styled(
            format!(" {dots}▏"),
            Style::new().fg(theme.label),
        )),
        Line::from(""),
        Line::from(Span::styled(
            " Enter submit · Esc cancel",
            Style::new().fg(theme.dim),
        )),
    ];
    frame.render_widget(
        Paragraph::new(lines).wrap(ratatui::widgets::Wrap { trim: false }),
        inner,
    );
}

/// ASCII wordmark — ANSI Shadow (rendered from the canonical .flf, not
/// hand-copied: the previous banner's "L" was actually the font's `!` glyph,
/// which read as "KESTRE!"). The vertical fade (bold → dim) gives it depth.
const BANNER: [&str; 6] = [
    "██╗  ██╗███████╗███████╗████████╗██████╗ ███████╗██╗     ",
    "██║ ██╔╝██╔════╝██╔════╝╚══██╔══╝██╔══██╗██╔════╝██║     ",
    "█████╔╝ █████╗  ███████╗   ██║   ██████╔╝█████╗  ██║     ",
    "██╔═██╗ ██╔══╝  ╚════██║   ██║   ██╔══██╗██╔══╝  ██║     ",
    "██║  ██╗███████╗███████║   ██║   ██║  ██║███████╗███████╗",
    "╚═╝  ╚═╝╚══════╝╚══════╝   ╚═╝   ╚═╝  ╚═╝╚══════╝╚══════╝",
];

const BANNER_TAGLINE: &str = "═══◆═══  L O C A L   A I   F L E E T   C O N T R O L  ═══◆═══";

fn draw_banner(frame: &mut ratatui::Frame, area: Rect, theme: &Theme) {
    let w = BANNER.iter().map(|l| l.chars().count()).max().unwrap_or(0) as u16;
    if area.width < w || area.height < 6 {
        return;
    }
    let x = area.x + (area.width - w) / 2;
    for (i, line) in BANNER.iter().enumerate() {
        // Vertical fade: bright cap rows, dimmed lower rows — a 3-D feel
        // without needing truecolor gradients.
        let style = if i < 3 {
            Style::new().fg(theme.ok).bold()
        } else {
            Style::new().fg(theme.ok).add_modifier(Modifier::DIM)
        };
        let rect = Rect { x, y: area.y + i as u16, width: w, height: 1 };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled((*line).to_string(), style))),
            rect,
        );
    }
    // Tagline only when the terminal can afford the extra row.
    if area.height >= 7 && area.width >= BANNER_TAGLINE.chars().count() as u16 {
        let tw = BANNER_TAGLINE.chars().count() as u16;
        let rect = Rect {
            x: area.x + (area.width - tw) / 2,
            y: area.y + 6,
            width: tw,
            height: 1,
        };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                BANNER_TAGLINE.to_string(),
                Style::new().fg(theme.dim),
            ))),
            rect,
        );
    }
}

/// Centered modal for pending confirmations (`l`/`u`/`D`/`P`/`E`): the only
/// live keys are `y`/Enter (run) and `n`/Esc (cancel) — everything else,
/// including `q`, is swallowed so an accidental press behind the modal can't
/// quit the TUI or fire an action.
fn draw_confirm_modal(
    frame: &mut ratatui::Frame,
    area: Rect,
    theme: &Theme,
    view: &super::ViewState,
) {
    let Some(confirm) = &view.confirm else { return };
    let text_w = confirm.text.chars().count() as u16;
    let width = (text_w + 8).clamp(40, 76).min(area.width);
    let height = 7.min(area.height);
    let x = area.x + (area.width.saturating_sub(width)) / 2;
    let y = area.y + (area.height.saturating_sub(height)) / 2;
    let rect = Rect { x, y, width, height };

    let color = if confirm.danger { theme.err } else { theme.warn };
    frame.render_widget(Clear, rect);
    let block = Block::bordered()
        .border_set(border::ROUNDED)
        .title(Span::styled(
            if confirm.danger { " ⚠ Confirm delete " } else { " Confirm " },
            Style::new().fg(color).bold(),
        ))
        .border_style(Style::new().fg(color));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);

    let mut lines: Vec<Line<'static>> = Vec::new();
    lines.push(Line::from(Span::raw(format!(" {}", confirm.text))));
    lines.push(Line::from(""));
    if confirm.danger {
        lines.push(Line::from(Span::styled(
            " this cannot be undone",
            Style::new().fg(theme.err),
        )));
    }
    lines.push(Line::from(Span::styled(
        " y confirm · n/Esc cancel",
        Style::new().fg(theme.dim),
    )));
    frame.render_widget(
        Paragraph::new(lines).wrap(ratatui::widgets::Wrap { trim: false }),
        inner,
    );
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Zone 1 — gauge row (GPU · CPU · MEM, responsive boxes)
// ---------------------------------------------------------------------------

/// One bordered gauge box: `title` + a segmented bar + a numeric line.
fn gauge_box(
    frame: &mut ratatui::Frame,
    area: Rect,
    theme: &Theme,
    title: String,
    used: u64,
    total: u64,
    sub: String,
    accent: ratatui::style::Color,
) {
    if area.width < 10 || area.height == 0 {
        return;
    }
    let block = Block::bordered()
        .border_set(border::ROUNDED)
        .title(Span::styled(format!(" {title} "), Style::new().fg(accent).bold()))
        .border_style(Style::new().fg(accent));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height < 2 || inner.width < 8 {
        return;
    }
    let [bar_l, num_l] = Layout::vertical([Constraint::Length(1), Constraint::Length(1)])
        .areas::<2>(inner);
    let bar_w = (inner.width as u64).saturating_sub(2) as u16;
    let bar = SegmentedBar::new(used, total, bar_w).render_to_string();
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(bar, Style::new().fg(accent)))),
        bar_l,
    );
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            format!(" {sub}"),
            Style::new().fg(theme.label),
        ))),
        num_l,
    );
}

/// The responsive gauge row: GPU (VRAM) · CPU · MEM — one row of boxes on wide
/// terminals, stacked on narrow ones (<72 cols).
fn draw_gauge_row(
    frame: &mut ratatui::Frame,
    area: Rect,
    snap: &Snapshot,
    theme: &Theme,
    _view: &super::ViewState,
    _now: DateTime<Utc>,
) {
    if area.height == 0 {
        return;
    }
    let gpu = snap.host.gpus.first();
    let gpu_used = gpu.map(|g| g.vram_used_bytes).unwrap_or(0);
    let gpu_total = gpu.map(|g| g.vram_total_bytes).unwrap_or(0);
    let gpu_name = gpu.map(|g| g.name.clone()).unwrap_or_else(|| "none".into());
    let vram_sub = format!(
        "{}/{} · {}",
        fmt_gb(gpu_used),
        fmt_gb(gpu_total),
        gpu.and_then(|g| g.temperature_c).map(|t| format!("{t}°C")).unwrap_or_else(|| "-".into()),
    );
    let cpu_pct = snap.host.cpu_usage_pct;
    let mem_sub = format!("{}/{}", fmt_gb(snap.host.ram_used_bytes), fmt_gb(snap.host.ram_total_bytes));
    let cpu_title = if snap.host.cpu_model.is_empty() {
        "CPU".to_string()
    } else {
        format!("CPU · {}", snap.host.cpu_model)
    };
    let disk_sub = format!(
        "{}/{}",
        fmt_gb(snap.host.disk_used_bytes),
        fmt_gb(snap.host.disk_total_bytes)
    );

    if area.width < 72 {
        let rows = area.height / 4;
        let [gpu_z, cpu_z, mem_z, disk_z] = Layout::vertical([
            Constraint::Length(rows),
            Constraint::Length(rows),
            Constraint::Length(rows),
            Constraint::Length(area.height.saturating_sub(rows * 3)),
        ]).areas::<4>(area);
        gauge_box(frame, gpu_z, theme, format!("GPU · {gpu_name}"), gpu_used, gpu_total, vram_sub, theme.provider_color("llama.cpp"));
        gauge_box(frame, cpu_z, theme, cpu_title.clone(), (cpu_pct as u64).min(100), 100, format!("{cpu_pct:.0}% system-wide"), theme.provider_color("vllm"));
        gauge_box(frame, mem_z, theme, "MEM".into(), snap.host.ram_used_bytes, snap.host.ram_total_bytes, mem_sub, theme.provider_color("hf"));
        gauge_box(frame, disk_z, theme, "DISK · /".into(), snap.host.disk_used_bytes, snap.host.disk_total_bytes, disk_sub, theme.provider_color("ollama"));
        return;
    }

    let [gpu_z, cpu_z, mem_z, disk_z] = Layout::horizontal([
        Constraint::Percentage(34),
        Constraint::Percentage(21),
        Constraint::Percentage(22),
        Constraint::Percentage(23),
    ]).areas::<4>(area);
    let gpu_sub = format!(
        "{}/{} · {} · {}",
        fmt_gb(gpu_used),
        fmt_gb(gpu_total),
        gpu.and_then(|g| g.temperature_c).map(|t| format!("{t}°C")).unwrap_or_else(|| "-".into()),
        gpu.and_then(|g| g.power_watts).map(|w| format!("{w}W")).unwrap_or_else(|| "-".into()),
    );
    gauge_box(frame, gpu_z, theme, format!("GPU · {gpu_name}"), gpu_used, gpu_total, gpu_sub, theme.provider_color("llama.cpp"));
    gauge_box(frame, cpu_z, theme, cpu_title, (cpu_pct as u64).min(100), 100, format!("{cpu_pct:.0}% system-wide"), theme.provider_color("vllm"));
    gauge_box(frame, mem_z, theme, "MEM".into(), snap.host.ram_used_bytes, snap.host.ram_total_bytes, mem_sub, theme.provider_color("hf"));
    gauge_box(frame, disk_z, theme, "DISK · /".into(), snap.host.disk_used_bytes, snap.host.disk_total_bytes, disk_sub, theme.provider_color("ollama"));
}

// ---------------------------------------------------------------------------
// Zone 2 — active models (+ detail drawer)
// ---------------------------------------------------------------------------

/// `9.2` → `"9.2B"`, `0.5` → `"0.5B"`, `235.0` → `"235B"` (billions of params).
fn fmt_params(b: f64) -> String {
    let s = if b >= 100.0 {
        format!("{b:.0}")
    } else if b >= 10.0 {
        format!("{b:.1}")
    } else {
        format!("{b:.2}")
    };
    let s = if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s.as_str()
    };
    format!("{s}B")
}

/// Human summary of what a model can do (modalities + learned capabilities).
/// `None` when there is nothing beyond plain text.
fn capability_summary(asset: &ModelAsset) -> Option<String> {
    use crate::model::{ModelCapability as Cap, Modality};
    let mut labels: Vec<&str> = Vec::new();
    for cap in &asset.capabilities {
        labels.push(match cap {
            Cap::Tools => "tools",
            Cap::Thinking => "thinking",
            Cap::Fim => "fim",
            Cap::JsonSchema => "json-schema",
        });
    }
    for m in &asset.modalities {
        labels.push(match m {
            Modality::Vision => "vision",
            Modality::AudioStt => "audio-in",
            Modality::AudioTts => "audio-out",
            Modality::Image => "image-gen",
            Modality::Embed => "embed",
            Modality::Rerank => "rerank",
            Modality::Text => continue,
        });
    }
    if labels.is_empty() {
        None
    } else {
        Some(labels.join(" · "))
    }
}

/// Decode-throughput estimate line: `~51 t/s GPU · ~10 t/s CPU (est)`.
fn speed_line(asset: &ModelAsset, gpu: Option<&crate::model::Gpu>) -> Option<String> {
    let est = crate::hw::fit::estimate_speed(asset, gpu);
    if est.bytes_per_token <= 0.0 {
        return None;
    }
    let fmt = |t: f64| {
        if t >= 10.0 {
            format!("~{:.0}", t)
        } else {
            format!("~{:.1}", t)
        }
    };
    Some(match est.gpu_tok_s {
        Some(g) => format!("{} t/s GPU · {} t/s CPU (est)", fmt(g), fmt(est.cpu_tok_s)),
        None => format!("{} t/s CPU (est)", fmt(est.cpu_tok_s)),
    })
}

/// Detail body for a disk ASSET (Asset Details pane).
fn draw_asset_body(
    frame: &mut ratatui::Frame,
    area: Rect,
    asset: &ModelAsset,
    theme: &Theme,
    view: &super::ViewState,
    gpu: Option<&crate::model::Gpu>,
) {
    let kv = |k: &str, v: String| {
        Line::from(vec![
            Span::styled(format!(" {:<11}", k), Style::new().fg(theme.dim)),
            Span::raw(v),
        ])
    };
    let mut lines: Vec<Line<'static>> = Vec::new();
    lines.push(kv("model", asset.display_name.clone()));
    lines.push(kv("canonical", asset.canonical_id.clone()));
    lines.push(kv(
        "format",
        crate::model::format_label(asset.format).to_string(),
    ));
    if let Some(q) = &asset.quantization {
        lines.push(kv("quant", q.clone()));
    }
    if let Some(f) = &asset.family {
        lines.push(kv("family", f.clone()));
    }
    if let Some(b) = asset.param_count_b {
        lines.push(kv("params", fmt_params(b)));
    }
    if let Some(ctx) = asset.context_max {
        lines.push(kv("ctx max", fmt_ctx(ctx)));
    }
    if let Some(caps) = capability_summary(asset) {
        lines.push(kv("caps", caps));
    }
    if asset.companion_files.iter().any(|c| c.kind == crate::model::CompanionKind::Mmproj)
        && !asset.modalities.contains(&crate::model::Modality::Vision)
    {
        lines.push(kv("caps", "vision (mmproj)".into()));
    }
    if let Some(speed) = speed_line(asset, gpu) {
        lines.push(kv("est tok/s", speed));
    }
    if let Some(ctx) = asset.context_max {
        lines.push(kv(
            "sub-agents",
            format!(
                "server `-np` slots · each gets {} of the {} ctx",
                fmt_ctx((ctx / 4).max(1)),
                fmt_ctx(ctx)
            ),
        ));
    }
    lines.push(kv("size", crate::ui::format::fmt_bytes(asset.apparent_bytes)));
    let saved = asset.apparent_bytes.saturating_sub(asset.unique_bytes);
    if saved > 0 {
        lines.push(kv("dupes save", crate::ui::format::fmt_bytes(saved)));
    }
    for r in asset.provider_refs.iter().take(4) {
        let label = if r.kind == crate::model::ProviderKind::Ollama {
            "alias"
        } else {
            "ref"
        };
        lines.push(kv(label, format!("{}:{}", r.provider_id, r.local_ref)));
    }
    lines.push(Line::from(""));
    // Contextual hint: which action key applies from here.
    let hint = if view.tab == 1 {
        " this row = Storage & Dupes detail"
    } else {
        " l load · u unload · D delete · P pull"
    };
    lines.push(Line::from(Span::styled(hint, Style::new().fg(theme.dim))));
    frame.render_widget(
        Paragraph::new(lines).wrap(ratatui::widgets::Wrap { trim: false }),
        area,
    );
}

/// Slim strip under the gauges: provider VRAM breakdown + throughput (left),
/// flash/warnings (right).
fn draw_status_strip(
    frame: &mut ratatui::Frame,
    area: Rect,
    snap: &Snapshot,
    theme: &Theme,
    view: &super::ViewState,
    now: DateTime<Utc>,
) {
    if area.height == 0 {
        return;
    }
    let [left_z, right_z] = Layout::horizontal([
        Constraint::Percentage(55),
        Constraint::Percentage(45),
    ])
    .areas::<2>(area);

    // Left: per-provider VRAM + total throughput.
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut order: Vec<String> = Vec::new();
    let mut per_provider: Vec<(String, u64)> = Vec::new();
    for inst in &snap.loaded {
        if !order.contains(&inst.provider_id) {
            order.push(inst.provider_id.clone());
            per_provider.push((inst.provider_id.clone(), 0));
        }
        if let Some(entry) = per_provider.iter_mut().find(|(id, _)| *id == inst.provider_id) {
            entry.1 = entry.1.saturating_add(inst.vram_bytes);
        }
    }
    for (i, (pid, bytes)) in per_provider.iter().enumerate() {
        let label = snap
            .providers
            .iter()
            .find(|p| &p.id == pid || pid.starts_with(&format!("{}:", p.id)))
            .map(|p| p.kind.label())
            .unwrap_or("custom");
        if i > 0 {
            spans.push(Span::styled(" · ", Style::new().fg(theme.dim)));
        }
        spans.push(Span::styled(
            format!("{label} {}", fmt_g(*bytes)),
            Style::new().fg(theme.provider_color(label)),
        ));
    }
    let tps: f64 = snap.loaded.iter().filter_map(|l| l.gen_tps).sum();
    if tps > 0.0 {
        spans.push(Span::styled(
            format!("   ⚡ {tps:.1} t/s"),
            Style::new().fg(theme.ok).bold(),
        ));
    }
    frame.render_widget(Paragraph::new(Line::from(spans)), left_z);

    // Right: flash > warnings > healthy.
    let flash_span = view.flash.as_ref().and_then(|(msg, is_err, until)| {
        (*until > now).then(|| {
            let color = if *is_err { theme.err } else { theme.ok };
            Span::styled(format!("◆ {msg}"), Style::new().fg(color).bold())
        })
    });
    let right = match flash_span {
        Some(span) => Line::from(vec![Span::raw(" "), span]),
        None => {
            if snap.warnings.is_empty() {
                Line::from(Span::styled("all providers healthy", Style::new().fg(theme.dim)))
            } else {
                let joined = snap
                    .warnings
                    .iter()
                    .take(2)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" · ");
                Line::from(Span::styled(format!("⚠ {joined}"), Style::new().fg(theme.warn)))
            }
        }
    };
    frame.render_widget(
        Paragraph::new(Line::from(right).alignment(ratatui::layout::Alignment::Right)),
        right_z,
    );
}

fn draw_active_models(
    frame: &mut ratatui::Frame,
    area: Rect,
    snap: &Snapshot,
    theme: &Theme,
    view: &super::ViewState,
    now: DateTime<Utc>,
) {
    if area.height == 0 {
        return;
    }
    let list = display_list(snap, view);
    let filter_note = if view.filtering {
        format!("  · /{}▏", view.filter)
    } else if !view.filter.is_empty() {
        format!("  · /{}", view.filter)
    } else {
        String::new()
    };
    let title = format!(
        " Active Models ({})  ·  sort: {}{filter_note} ",
        list.len(),
        view.sort.label()
    );
    let focused = view.focus == Focus::Models;
    let block = Block::bordered()
        .border_set(border::ROUNDED)
        .title(Span::styled(
            title,
            Style::new().fg(if focused { theme.ok } else { theme.label }),
        ))
        .border_style(Style::new().fg(if focused { theme.ok } else { theme.border }));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 || inner.width < 8 {
        return;
    }

    let header = Row::new([
        Cell::from("MODEL"),
        Cell::from("PROV"),
        Cell::from("STATE"),
        Cell::from("VRAM"),
        Cell::from("GPU%"),
        Cell::from("CTX"),
        Cell::from("REQ b/t"),
        Cell::from("TOK/S"),
        Cell::from("TTL"),
    ])
    .style(Style::new().fg(theme.dim).add_modifier(Modifier::BOLD));

    if list.is_empty() {
        let empty = Paragraph::new(vec![
            Line::from(""),
            Line::from(Span::styled(
                " no loaded models",
                Style::new().fg(theme.dim).bold(),
            )),
            Line::from(Span::styled(
                " press [1], pick a model with j/k and load it with `l`",
                Style::new().fg(theme.dim),
            )),
        ]);
        frame.render_widget(empty, inner);
        return;
    }

    let rows = list.iter().map(|inst| loaded_row(inst, snap, theme, now));
    let widths = [
        Constraint::Min(10),
        Constraint::Length(10),
        Constraint::Length(9),
        Constraint::Length(7),
        Constraint::Length(6),
        Constraint::Length(8),
        Constraint::Length(6),
        Constraint::Length(6),
        Constraint::Length(5),
    ];
    let table = Table::new(rows, widths)
        .header(header)
        .row_highlight_style(Style::new().add_modifier(Modifier::REVERSED))
        .block(Block::default());
    let mut state = TableState::default().with_selected(Some(view.selected));
    frame.render_stateful_widget(table, inner, &mut state);
    let offset = state.offset();
    set_geometry(|g| g.models = Some(pane(inner, offset)));
}

fn loaded_row(inst: &LoadedInstance, snap: &Snapshot, theme: &Theme, now: DateTime<Utc>) -> Row<'static> {
    let model_name = user_facing_name(inst, snap);
    let prov_label = snap
        .providers
        .iter()
        .find(|p| p.id == inst.provider_id)
        .map(|p| p.kind.label().to_string())
        .unwrap_or_else(|| inst.provider_id.clone());
    let (glyph, color) = Theme::status_glyph_and_color(inst.state, theme);
    let state = format!("{glyph} {}", state_label(inst.state));
    let gpu_pct = inst
        .gpu_split_pct
        .map(|p| format!("{:.0}%", p))
        .unwrap_or_else(|| "-".into());
    let ctx = inst.ctx_configured.map(fmt_ctx).unwrap_or_else(|| "-".into());
    let slots = match (inst.slots_busy, inst.slots_total) {
        (Some(b), Some(t)) => format!("{b}/{t}"),
        _ => "-".to_string(),
    };
    let tps = inst.gen_tps.map(|t| format!("{t:.1}")).unwrap_or_else(|| "-".into());
    Row::new([
        Cell::from(truncate(&model_name, 30)),
        Cell::from(prov_label.clone()).style(Style::new().fg(theme.provider_color(&prov_label))),
        Cell::from(state).style(Style::new().fg(color)),
        Cell::from(fmt_g(inst.vram_bytes)),
        Cell::from(gpu_pct),
        Cell::from(ctx),
        Cell::from(slots),
        Cell::from(tps),
        Cell::from(fmt_ttl(inst.keep_alive_expires_at, now)),
    ])
}

/// `ollama:<tag>#<hash>` → `<tag>` (the user-facing model name).
fn ollama_tag_of(inst: &LoadedInstance) -> Option<String> {
    let rest = inst.instance_id.strip_prefix("ollama:")?;
    Some(match rest.split_once('#') {
        Some((tag, _)) => tag.to_string(),
        None => rest.to_string(),
    })
}

/// Best human-facing name for a table row / drawer title:
/// ollama tag > linked asset display name > path stem > raw instance id.
fn user_facing_name(inst: &LoadedInstance, snap: &Snapshot) -> String {
    if let Some(tag) = ollama_tag_of(inst) {
        return tag;
    }
    if let Some(id) = &inst.model_asset_id {
        if let Some(a) = snap.models.iter().find(|m| &m.canonical_id == id) {
            return a.display_name.clone();
        }
    }
    if let Some(path) = inst.instance_id.strip_prefix("path:") {
        if let Some(stem) = std::path::Path::new(path).file_stem() {
            return stem.to_string_lossy().into_owned();
        }
    }
    inst.instance_id.clone()
}

/// Always-on right pane: details of the current selection, no toggle needed.
/// Models focus → instance details; Inventory/Storage tabs → asset details;
/// anything else → a quiet placeholder. Empty when nothing is selected.
fn draw_details_pane(
    frame: &mut ratatui::Frame,
    area: Rect,
    snap: &Snapshot,
    theme: &Theme,
    view: &super::ViewState,
    now: DateTime<Utc>,
) {
    let inventory_pane = view.focus == Focus::Tabs && view.tab <= 1;
    let title = if inventory_pane { " Asset Details " } else { " Model Details " };
    let block = Block::bordered()
        .border_set(border::ROUNDED)
        .title(Span::styled(title, Style::new().fg(theme.label).bold()))
        .border_style(Style::new().fg(theme.border));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 || inner.width < 12 {
        return;
    }

    let mut placeholder = |hint: &str| {
        let mut lines = vec![Line::from("")];
        lines.push(Line::from(Span::styled(
            " nothing selected",
            Style::new().fg(theme.dim).bold(),
        )));
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            format!(" {hint}"),
            Style::new().fg(theme.dim),
        )));
        frame.render_widget(Paragraph::new(lines), inner);
    };

    // Hub · For You: the selected suggestion's card.
    if view.focus == Focus::Tabs && view.tab == 5 && view.hub_mode == super::HubMode::Suggest {
        let Some(report) = &view.hub_suggest else {
            placeholder("evaluation pending…");
            return;
        };
        let Some(s) = report.items.get(view.sug_selected) else {
            placeholder("focus the For-You list with j/k");
            return;
        };
        let kv = |k: &str, v: String| {
            Line::from(vec![
                Span::styled(format!(" {:<11}", k), Style::new().fg(theme.dim)),
                Span::raw(v),
            ])
        };
        let speed = match s.gpu_tok_s {
            Some(g) => format!("~{:.0} t/s GPU · ~{:.1} t/s CPU (est)", g, s.cpu_tok_s),
            None => format!("~{:.1} t/s CPU (est)", s.cpu_tok_s),
        };
        let lines = vec![
            kv("model", s.model.clone()),
            kv("provider", "ollama registry".to_string()),
            kv("params", format!("{:.1}B (est)", s.params_est_b)),
            kv("size", crate::ui::format::fmt_bytes(s.size_bytes)),
            kv("est tok/s", speed),
            kv("est %vram", format!("{:.0}% of your GPU", s.vram_pct)),
            kv("fit", s.fit.label().to_string()),
            kv("score", format!("{:.0} / 100", s.score)),
            Line::from(""),
            Line::from(Span::styled(
                " P pull (modal confirm) · j/k browse suggestions",
                Style::new().fg(theme.dim),
            )),
        ];
        frame.render_widget(
            Paragraph::new(lines).wrap(ratatui::widgets::Wrap { trim: false }),
            inner,
        );
        return;
    }

    // Hub tab → remote model details with tag variants. Rendered in two
    // fixed areas so the tag lines have exact row positions (mouse clicks).
    if view.focus == Focus::Tabs && view.tab == 5 {
        let entries = display_hub(view);
        let Some(entry) = entries.get(view.hub_selected) else {
            placeholder("focus the Hub list with j/k, / to search");
            return;
        };
        let kv = |k: &str, v: String| {
            Line::from(vec![
                Span::styled(format!(" {:<11}", k), Style::new().fg(theme.dim)),
                Span::raw(v),
            ])
        };
        let mut info: Vec<Line<'static>> = Vec::new();
        info.push(kv("model", entry.name.clone()));
        info.push(kv(
            "provider",
            entry.source.label().to_string(),
        ));
        let info_h = info.len() as u16 + 1; // + blank separator
        let [info_z, tags_z, hint_z] = Layout::vertical([
            Constraint::Length(info_h),
            Constraint::Min(0),
            Constraint::Length(1),
        ])
        .areas::<3>(inner);
        frame.render_widget(Paragraph::new(info), info_z);

        // Hub · HF: file list + per-file card (P pulls hf.co/…).
        if view.hub_source == crate::ops::hub::Source::HuggingFace {
            let kv = |k: &str, v: String| {
                Line::from(vec![
                    Span::styled(format!(" {:<11}", k), Style::new().fg(theme.dim)),
                    Span::raw(v),
                ])
            };
            let mut info: Vec<Line<'static>> = Vec::new();
            info.push(kv("model", entry.name.clone()));
            info.push(kv("provider", "huggingface".to_string()));
            if !entry.desc.is_empty() {
                info.push(kv("stats", entry.desc.clone()));
            }
            let info_h = info.len() as u16 + 1;
            let [info_z, files_z, hint_z] = Layout::vertical([
                Constraint::Length(info_h),
                Constraint::Min(0),
                Constraint::Length(1),
            ])
            .areas::<3>(inner);
            frame.render_widget(Paragraph::new(info), info_z);

            match &view.hf_files {
                Some((n, files)) if n == &entry.name && !files.is_empty() => {
                    let show_card = view.hub_side == super::HubSide::Tags
                        && view.hub_tag_selected < files.len();
                    // One line per file; reserve room for the card when shown.
                    let vis = if show_card {
                        ((files_z.height.saturating_sub(1)) as usize / 2).max(1)
                    } else {
                        (files_z.height.saturating_sub(1) as usize).max(1)
                    };
                    let start = view.hub_tag_selected.saturating_sub(vis.saturating_sub(1));
                    let mut file_lines: Vec<Line<'static>> = Vec::new();
                    file_lines.push(Line::from(Span::styled(
                        format!(
                            " gguf files ({} · {}) — ← list, j/k select",
                            files.len(),
                            if show_card { "focused" } else { "→ focus" }
                        ),
                        Style::new().fg(theme.dim),
                    )));
                    for (i, f) in files.iter().enumerate().skip(start).take(vis) {
                        let style = if i == view.hub_tag_selected {
                            Style::new().fg(theme.ok).bold()
                        } else {
                            Style::new().fg(theme.label)
                        };
                        file_lines.push(Line::from(Span::styled(
                            format!(
                                "  {} {} · {}",
                                if i == view.hub_tag_selected { "▸" } else { " " },
                                truncate(&f.tag, tags_z.width.saturating_sub(16) as usize),
                                crate::ui::format::fmt_bytes(f.size_bytes),
                            ),
                            style,
                        )));
                    }
                    frame.render_widget(Paragraph::new(file_lines), files_z);
                    set_geometry(|g| {
                        g.hub_tags = Some((files_z.x, files_z.y + 1, vis as u16));
                    });
                    // Per-file card, anchored after the rendered list.
                    if show_card {
                        if let Some(f) = files.get(view.hub_tag_selected) {
                            let rendered = files
                                .len()
                                .min(vis)
                                .min(view.hub_tag_selected - start + 1) as u16;
                            let card_y = files_z.y + rendered + 1;
                            let card_h = hint_z.y.saturating_sub(card_y);
                            if card_h > 2 {
                                let card = Rect {
                                    x: files_z.x,
                                    y: card_y,
                                    width: files_z.width,
                                    height: card_h,
                                };
                                draw_hub_tag_card(
                                    frame,
                                    card,
                                    theme,
                                    entry,
                                    f,
                                    &[],
                                    snap,
                                );
                            }
                        }
                    }
                }
                _ => {
                    frame.render_widget(
                        Paragraph::new(Line::from(Span::styled(
                            " ⏎ fetch gguf file list…",
                            Style::new().fg(theme.dim),
                        ))),
                        files_z,
                    );
                    set_geometry(|g| g.hub_tags = None);
                }
            }
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(
                    " P pull hf.co/<repo>:<file> via ollama",
                    Style::new().fg(theme.dim),
                ))),
                hint_z,
            );
            return;
        }
        match &view.hub_page {
            Some((n, page)) if n == &entry.name => {
                // Tag list (compact) + full card for the SELECTED tag.
                let sel = page.tags.get(view.hub_tag_selected);
                let mut tag_lines: Vec<Line<'static>> = Vec::new();
                tag_lines.push(Line::from(Span::styled(
                    format!(
                        " tags ({} · {}) — ← list, j/k select",
                        page.tags.len(),
                        if view.hub_side == super::HubSide::Tags { "focused" } else { "→ focus" }
                    ),
                    Style::new().fg(theme.dim),
                )));
                // Reserve room for the card below: show at most 4 tag rows
                // while a tag's details are displayed.
                let mut reserved = 1u16;
                if view.hub_side == super::HubSide::Tags && sel.is_some() {
                    reserved = 8;
                }
                let visible_tags = (tags_z.height.saturating_sub(reserved) as usize).max(1);
                let start = view.hub_tag_selected.saturating_sub(visible_tags - 1);
                for (i, tag) in page
                    .tags
                    .iter()
                    .enumerate()
                    .skip(start)
                    .take(visible_tags)
                {
                    let style = if i == view.hub_tag_selected {
                        Style::new().fg(theme.ok).bold()
                    } else {
                        Style::new().fg(theme.label)
                    };
                    tag_lines.push(Line::from(Span::styled(
                        format!(
                            "  {} {}:{}  {}",
                            if i == view.hub_tag_selected { "▸" } else { " " },
                            entry.name,
                            tag.tag,
                            crate::ui::format::fmt_bytes(tag.size_bytes),
                        ),
                        style,
                    )));
                }
                frame.render_widget(Paragraph::new(tag_lines), tags_z);
                // Exact hit-test geometry for tag lines (click/wheel targets).
                set_geometry(|g| {
                    g.hub_tags = Some((tags_z.x, tags_z.y + 1, visible_tags as u16));
                });

                // Card for the selected tag: description, params (est),
                // sizes, (est) tok/s, %VRAM, caps, ctx max + suggestion,
                // sub-agents. Anchored right after the rendered tag lines.
                if view.hub_side == super::HubSide::Tags {
                    if let Some(tag) = sel {
                        let rendered = page
                            .tags
                            .len()
                            .min(visible_tags) as u16;
                        let card_y = tags_z.y + rendered + 1;
                        let card_h = hint_z.y.saturating_sub(card_y);
                        if card_h > 0 {
                            let card = Rect {
                                x: tags_z.x,
                                y: card_y,
                                width: tags_z.width,
                                height: card_h,
                            };
                            draw_hub_tag_card(frame, card, theme, entry, tag, &page.caps, snap);
                        }
                    }
                }
            }
            _ => {
                frame.render_widget(
                    Paragraph::new(Line::from(Span::styled(
                        " ⏎ fetch tag variants…",
                        Style::new().fg(theme.dim),
                    ))),
                    tags_z,
                );
                set_geometry(|g| g.hub_tags = None);
            }
        }
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                " P pull selected (modal confirm)",
                Style::new().fg(theme.dim),
            ))),
            hint_z,
        );
        return;
    }

    // Tabs pane -> asset details (Inventory + Storage share the selection).
    if inventory_pane {
        let assets = display_inventory(snap, view);
        let Some(asset) = assets.get(view.inv_selected) else {
            placeholder("focus Inventory [1] and move with j/k");
            return;
        };
        draw_asset_body(frame, inner, asset, theme, view, snap.host.gpus.first());
        return;
    }

    // Models focus -> instance details; other tabs have no selection.
    if view.focus != Focus::Models {
        placeholder("focus a model or an Inventory row with j/k");
        return;
    }
    let list = display_list(snap, view);
    let Some(inst) = list.get(view.selected) else {
        placeholder("focus Models with `m`, then move with j/k");
        return;
    };

    let linked = inst
        .model_asset_id
        .as_deref()
        .and_then(|id| snap.models.iter().find(|m| m.canonical_id == id));
    let kv = |k: &str, v: String| {
        Line::from(vec![
            Span::styled(format!(" {:<11}", k), Style::new().fg(theme.dim)),
            Span::raw(v),
        ])
    };
    let mut lines: Vec<Line<'static>> = Vec::new();
    lines.push(kv("model", user_facing_name(inst, snap)));
    lines.push(kv("provider", inst.provider_id.clone()));
    let (glyph, color) = Theme::status_glyph_and_color(inst.state, theme);
    lines.push(Line::from(vec![
        Span::styled(format!(" {:<11}", "state"), Style::new().fg(theme.dim)),
        Span::styled(
            format!("{glyph} {}", state_label(inst.state)),
            Style::new().fg(color),
        ),
    ]));
    lines.push(kv("vram", fmt_g(inst.vram_bytes)));
    if let Some(ctx) = inst.ctx_configured {
        lines.push(kv("ctx", fmt_ctx(ctx)));
    }
    if let Some(kv_bytes) = inst.kv_cache_bytes {
        lines.push(kv("kv cache", fmt_g(kv_bytes)));
    }
    if let (Some(b), Some(t)) = (inst.slots_busy, inst.slots_total) {
        lines.push(kv("slots", format!("{b}/{t}")));
    }
    if let Some(tps) = inst.gen_tps {
        lines.push(kv("tok/s", format!("{tps:.1}")));
    }
    lines.push(kv("ttl", fmt_ttl(inst.keep_alive_expires_at, now)));
    if let Some(pid) = inst.pid {
        lines.push(kv("pid", pid.to_string()));
    }
    if let Some(url) = &inst.endpoint_url {
        lines.push(kv("endpoint", url.clone()));
    }
    if let Some(a) = linked {
        lines.push(Line::from(""));
        lines.push(kv("canonical", a.canonical_id.clone()));
        if let Some(q) = &a.quantization {
            lines.push(kv("quant", q.clone()));
        }
        if let Some(f) = &a.family {
            lines.push(kv("family", f.clone()));
        }
        if let Some(b) = a.param_count_b {
            lines.push(kv("params", fmt_params(b)));
        }
        if let Some(caps) = capability_summary(a) {
            lines.push(kv("caps", caps));
        }
        if let Some(speed) = speed_line(a, snap.host.gpus.first()) {
            lines.push(kv("est tok/s", speed));
        }
        // "Sub-agents" = parallel serving slots; the context splits across
        // them (llama-server `-np`, ollama's num_parallel).
        let slots_sub = inst.slots_total.map(|t| {
            let t = t.max(1) as u64;
            let each = inst
                .ctx_configured
                .map(|c| c / t)
                .or(a.context_max.map(|c| c / t));
            match each {
                Some(e) => format!("{t} slot(s) · ~{} ctx each", fmt_ctx(e.max(1))),
                None => format!("{t} slot(s)"),
            }
        });
        if let Some(s) = slots_sub {
            lines.push(kv("sub-agents", s));
        }
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        " l load · u unload · D delete · P pull",
        Style::new().fg(theme.dim),
    )));
    frame.render_widget(
        Paragraph::new(lines).wrap(ratatui::widgets::Wrap { trim: false }),
        inner,
    );
}

// ---------------------------------------------------------------------------
// Zone 3 — tabbed bottom zone
// ---------------------------------------------------------------------------

fn draw_tabs_zone(
    frame: &mut ratatui::Frame,
    area: Rect,
    snap: &Snapshot,
    theme: &Theme,
    filter: &str,
    view: &super::ViewState,
    tab: usize,
    _now: DateTime<Utc>,
) {
    let focused = view.focus == Focus::Tabs;
    if area.height == 0 {
        return;
    }
    let mut spans: Vec<Span<'static>> = vec![Span::raw(" ")];
    let mut tab_ranges: Vec<(u16, u16)> = Vec::new();
    let mut cursor_x = area.x + 1;
    for (i, name) in TAB_TITLES.iter().enumerate() {
        if i > 0 {
            spans.push(Span::styled("  ", Style::new().fg(theme.dim)));
            cursor_x += 2;
        }
        let label = format!("[{}] {name}", i + 1);
        let label_w = label.chars().count() as u16;
        tab_ranges.push((cursor_x, cursor_x + label_w));
        cursor_x += label_w;
        let style = if focused && i == tab % TAB_TITLES.len() {
            Style::new().fg(theme.ok).bold()
        } else {
            Style::new().fg(theme.label)
        };
        spans.push(Span::styled(label, style));
    }
    set_geometry(|g| {
        g.tabs = tab_ranges;
        g.tabs_y = area.y;
    });
    let block = Block::bordered()
        .border_set(border::ROUNDED)
        .title(Line::from(spans))
        .border_style(Style::new().fg(if focused { theme.ok } else { theme.border }));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 || inner.width < 8 {
        return;
    }

    let tab = tab % TAB_TITLES.len();
    match tab {
        0 => draw_inventory_tab(frame, inner, snap, theme, filter, view),
        1 => draw_storage_tab(frame, inner, snap, theme, view),
        2 => draw_slots_tab(frame, inner, snap, theme),
        3 => draw_gpus_tab(frame, inner, snap, theme, view),
        4 => draw_logs_tab(frame, inner, snap, theme),
        _ => draw_hub_tab(frame, inner, snap, theme, view),
    }
}

/// Tab [6] Hub: searchable directory of models pullable from the connected
/// ollama registry. Live scrape with an offline curated fallback.
/// Card shown under the tag list for the SELECTED tag (Hub → tags side):
/// description, params (est), sizes, (est) tok/s, %VRAM, caps, ctx max and
/// a context suggestion based on this machine's GPU/RAM, and sub-agents.
fn draw_hub_tag_card(
    frame: &mut ratatui::Frame,
    area: Rect,
    theme: &Theme,
    entry: &crate::ops::hub::HubEntry,
    tag: &crate::ops::hub::TagInfo,
    page_caps: &[String],
    snap: &Snapshot,
) {
    // Synthetic asset: the remote tag's size + page context feed the same
    // fit/speed calculators the local inventory uses.
    let params_est_b = tag.size_bytes as f64 / 6.0e8; // ~Q4 bytes/param
    let asset = crate::model::ModelAsset {
        canonical_id: format!("{}:{}", entry.name, tag.tag),
        display_name: format!("{}:{}", entry.name, tag.tag),
        provider_refs: vec![],
        storage_paths: vec![],
        family: None,
        architecture: None,
        param_count_b: Some(params_est_b),
        format: crate::model::ModelFormat::Gguf,
        quantization: None,
        apparent_bytes: tag.size_bytes,
        unique_bytes: tag.size_bytes,
        content_hash: None,
        dedupe_group_id: None,
        context_max: tag.ctx,
        modalities: vec![],
        capabilities: vec![],
        companion_files: vec![],
        license: None,
        integrity_status: crate::model::IntegrityStatus::Ok,
        last_modified: None,
        last_used_at: None,
    };
    let gpu = snap.host.gpus.first();
    let speed = crate::hw::fit::estimate_speed(&asset, gpu);
    let vram_total: u64 = snap.host.gpus.iter().map(|g| g.vram_total_bytes).sum();
    let vram_pct = if vram_total > 0 {
        tag.size_bytes as f64 / vram_total as f64 * 100.0
    } else {
        100.0
    };

    // Context suggestion: how much ctx fits on the GPU next to these weights
    // (f16 KV, single slot), capped by the page's native context.
    let layers = crate::hw::fit::estimate_layers(Some(params_est_b));
    let kv_per_token = 2.0 * 8.0 * 128.0 * layers as f64 * 2.0; // K+V · heads · dim · f16
    let vram_free = vram_total.saturating_sub(tag.size_bytes + 600 * 1024 * 1024);
    let ctx_gpu = if kv_per_token > 0.0 {
        (vram_free as f64 / kv_per_token) as u64
    } else {
        0
    };
    let ctx_suggest = tag.ctx.map(|native| ctx_gpu.min(native)).unwrap_or(ctx_gpu);

    let mut caps_v: Vec<String> = page_caps.to_vec();
    if tag.modalities.contains("Image") && !caps_v.iter().any(|c| c == "vision") {
        caps_v.push("vision".to_string());
    }
    if tag.modalities.contains("Audio") && !caps_v.iter().any(|c| c == "audio") {
        caps_v.push("audio".to_string());
    }
    let caps = if caps_v.is_empty() { "-".to_string() } else { caps_v.join(" · ") };
    let kv = |k: &str, v: String| {
        Line::from(vec![
            Span::styled(format!(" {:<11}", k), Style::new().fg(theme.dim)),
            Span::raw(v),
        ])
    };
    let speed_str = match speed.gpu_tok_s {
        Some(g) => format!("~{:.0} t/s GPU · ~{:.1} t/s CPU (est)", g, speed.cpu_tok_s),
        None => format!("~{:.1} t/s CPU (est)", speed.cpu_tok_s),
    };
    let mut lines: Vec<Line<'static>> = Vec::new();
    lines.push(Line::from(Span::styled(
        format!(" ── {}:{}", entry.name, tag.tag),
        Style::new().fg(theme.label).bold(),
    )));
    if !entry.desc.is_empty() {
        lines.push(kv("about", entry.desc.chars().take(60).collect::<String>()));
    }
    lines.push(kv("params", format!("{:.1}B (est)", params_est_b)));
    lines.push(kv("size", crate::ui::format::fmt_bytes(tag.size_bytes)));
    lines.push(kv("est tok/s", speed_str));
    lines.push(kv(
        "est %vram",
        format!("{:.0}% of {} GPU", vram_pct, fmt_gb(vram_total)),
    ));
    lines.push(kv("caps", caps));
    lines.push(kv(
        "ctx max",
        tag.ctx.map(fmt_ctx).unwrap_or_else(|| "?".into()),
    ));
    lines.push(kv(
        "ctx suggest",
        if ctx_suggest > 0 {
            format!("~{} fits your GPU", fmt_ctx(ctx_suggest))
        } else {
            "weights exceed VRAM".into()
        },
    ));
    lines.push(kv("sub-agents", "server `-np` slots · ctx shared".into()));
    frame.render_widget(
        Paragraph::new(lines).wrap(ratatui::widgets::Wrap { trim: false }),
        area,
    );
}

fn draw_hub_tab(
    frame: &mut ratatui::Frame,
    area: Rect,
    snap: &Snapshot,
    theme: &Theme,
    view: &super::ViewState,
) {
    // Title segments with click targets: (text, active, Some(key-equivalent)).
    let mut segs: Vec<(String, bool, Option<char>)> = vec![(" Hub · ".into(), false, None)];
    match view.hub_mode {
        super::HubMode::Browse => {
            segs.push(("[b]rowse".into(), true, Some('b')));
            segs.push((" · ".into(), false, None));
            segs.push(("[f]or you".into(), false, Some('f')));
        }
        super::HubMode::Suggest => {
            segs.push(("[b]rowse".into(), false, Some('b')));
            segs.push((" · ".into(), false, None));
            segs.push(("[f]or you".into(), true, Some('f')));
            segs.push((" · ".into(), false, None));
            segs.push(("e re-evaluate".into(), false, Some('e')));
        }
    }
    segs.push((" · ".into(), false, None));
    match view.hub_source {
        crate::ops::hub::Source::Ollama => {
            segs.push(("[o] ollama".into(), true, Some('o')));
            segs.push((" · ".into(), false, None));
            segs.push(("[h] hf".into(), false, Some('h')));
        }
        crate::ops::hub::Source::HuggingFace => {
            segs.push(("[o] ollama".into(), false, Some('o')));
            segs.push((" · ".into(), false, None));
            segs.push(("[h] hf".into(), true, Some('h')));
        }
    }
    let status = if view.hub_loading || view.hub_suggest_loading {
        " · fetching…"
    } else {
        match &view.hub_models {
            Some(c) if c.live => " · live registry",
            Some(_) => " · offline (curated list)",
            None => " · press r to fetch",
        }
    };
    segs.push((format!("{status} "), false, None));

    // Render segments, recording x-ranges for mouse clicks.
    let mut title_spans: Vec<Span<'static>> = Vec::new();
    let mut acts: Vec<(u16, u16, char)> = Vec::new();
    let mut cx = area.x + 1;
    for (text, active, action) in &segs {
        let w = text.chars().count() as u16;
        if let Some(c) = action {
            acts.push((cx, cx + w.saturating_sub(1), *c));
        }
        let style = if *active {
            Style::new().fg(theme.ok).bold()
        } else {
            Style::new().fg(theme.label)
        };
        title_spans.push(Span::styled(text.clone(), style));
        cx += w;
    }
    set_geometry(|g| {
        g.hub_title = acts;
        g.hub_title_y = area.y;
    });
    let block = Block::bordered()
        .border_set(border::ROUNDED)
        .title(Line::from(title_spans))
        .border_style(Style::new().fg(theme.border));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 || inner.width < 12 {
        return;
    }
    if view.hub_mode == super::HubMode::Suggest {
        draw_hub_suggest_tab(frame, inner, snap, theme, view);        return;
    }
    draw_hub_browse_tab(frame, inner, theme, view);
}

/// Hub · For You: machine-evaluated model suggestions (est tok/s, %VRAM,
/// score) — computed once and kept; `e` re-evaluates against fresh numbers.
fn draw_hub_suggest_tab(
    frame: &mut ratatui::Frame,
    inner: Rect,
    _snap: &Snapshot,
    theme: &Theme,
    view: &super::ViewState,
) {
    let Some(report) = &view.hub_suggest else {
        let msg = if view.hub_suggest_loading {
            " evaluating this machine against the registry…"
        } else {
            " press f again / wait — evaluation runs once and is saved"
        };
        frame.render_widget(
            Paragraph::new(vec![
                Line::from(""),
                Line::from(Span::styled(msg.to_string(), Style::new().fg(theme.dim))),
            ]),
            inner,
        );
        set_geometry(|g| g.hub = None); // no list yet: don't leak stale rects
        return;
    };
    let [sum_z, list_z] = Layout::vertical([Constraint::Length(2), Constraint::Min(0)])
        .areas::<2>(inner);
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled(
                format!(" machine: {}", report.machine),
                Style::new().fg(theme.dim),
            )),
            Line::from(Span::styled(
                format!(
                    " evaluated {} · e re-evaluate",
                    report.evaluated_at.format("%H:%M:%S UTC")
                ),
                Style::new().fg(theme.dim),
            )),
        ]),
        sum_z,
    );
    if report.items.is_empty() {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                " no viable models for this machine from the current catalog",
                Style::new().fg(theme.dim),
            ))),
            list_z,
        );
        return;
    }
    let visible = list_z.height.saturating_sub(1) as usize;
    let rows = report
        .items
        .iter()
        .skip(view.sug_window)
        .take(visible)
        .map(|s| {
            let fit_color = match s.fit {
                crate::ops::hub::Fit::Gpu => theme.ok,
                crate::ops::hub::Fit::Mixed => theme.warn,
                _ => theme.dim,
            };
            Row::new([
                Cell::from(s.model.clone()).style(Style::new().fg(theme.label)),
                Cell::from(format!("{:.1}B", s.params_est_b)),
                Cell::from(crate::ui::format::fmt_bytes(s.size_bytes)),
                Cell::from(match s.gpu_tok_s {
                    Some(g) => format!("~{:.0}/{:.0}", g, s.cpu_tok_s),
                    None => format!("~{:.1} cpu", s.cpu_tok_s),
                }),
                Cell::from(format!("{:.0}%", s.vram_pct)),
                Cell::from(Span::styled(s.fit.label(), Style::new().fg(fit_color))),
                Cell::from(format!("{:.0}", s.score)),
            ])
        });
    let header = Row::new([
        Cell::from("MODEL:TAG"),
        Cell::from("PARAMS"),
        Cell::from("SIZE"),
        Cell::from("EST T/S"),
        Cell::from("%VRAM"),
        Cell::from("FIT"),
        Cell::from("SCORE"),
    ])
    .style(Style::new().fg(theme.dim).add_modifier(Modifier::BOLD));
    let table = Table::new(
        rows,
        [
            Constraint::Length(24),
            Constraint::Length(8),
            Constraint::Length(9),
            Constraint::Length(10),
            Constraint::Length(7),
            Constraint::Length(6),
            Constraint::Length(6),
        ],
    )
    .header(header)
    .row_highlight_style(Style::new().add_modifier(Modifier::REVERSED));
    let rel = view.sug_selected.saturating_sub(view.sug_window);
    let mut state = TableState::default().with_selected(Some(rel));
    frame.render_stateful_widget(table, list_z, &mut state);
    set_geometry(|g| {
        g.hub = Some(pane(list_z, view.sug_window));
    });
}

fn draw_hub_browse_tab(
    frame: &mut ratatui::Frame,
    area: Rect,
    theme: &Theme,
    view: &super::ViewState,
) {
    let entries = display_hub(view);
    let _status = if view.hub_loading {
        " · fetching…"
    } else {
        match &view.hub_models {
            Some(c) if c.live => " · live registry",
            Some(_) => " · offline (curated list)",
            None => " · press r to fetch",
        }
    };
    // The outer Hub block already frames this pane; render straight in.
    let inner = area;
    if inner.height == 0 || inner.width < 12 {
        return;
    }

    // Search box line: shown while typing or whenever a query is applied.
    let search_h = if view.hub_searching || !view.hub_search.is_empty() {
        1
    } else {
        0
    };
    let [search_z, list_z] = Layout::vertical([Constraint::Length(search_h), Constraint::Min(0)])
        .areas::<2>(inner);
    if search_h > 0 {
        let text = if view.hub_searching {
            format!(" \\ search: {}▏", view.hub_input)
        } else {
            format!(" \\ search: {}", view.hub_search)
        };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                text,
                Style::new().fg(if view.hub_searching {
                    theme.ok
                } else {
                    theme.label
                }),
            ))),
            search_z,
        );
    }
    let inner = list_z;
    if inner.height == 0 || inner.width < 12 {
        return;
    }
    if entries.is_empty() {
        let empty = Paragraph::new(vec![
            Line::from(""),
            Line::from(Span::styled(
                if view.hub_loading {
                    " fetching the registry directory…"
                } else {
                    " no models — press `r` to fetch, or / to type a search"
                },
                Style::new().fg(theme.dim),
            )),
        ]);
        frame.render_widget(empty, inner);
        return;
    }
    // Manual viewport: rows [hub_window .. +visible]; the wheel scrolls this
    // window (highlight keeps its screen position), j/k move the highlight.
    let visible = inner.height.saturating_sub(1) as usize; // minus header
    let rows = entries
        .iter()
        .skip(view.hub_window)
        .take(visible)
        .map(|e| {
            Row::new([
                Cell::from(e.name.clone()).style(Style::new().fg(theme.label)),
                Cell::from(e.source.label())
                    .style(Style::new().fg(theme.provider_color("ollama"))),
            ])
        });
    let header = Row::new([Cell::from("MODEL"), Cell::from("PROVIDER")])
        .style(Style::new().fg(theme.dim).add_modifier(Modifier::BOLD));
    let table = Table::new(
        rows,
        [Constraint::Length(28), Constraint::Length(16)],
    )
    .header(header)
    .row_highlight_style(Style::new().add_modifier(Modifier::REVERSED));
    let rel_selected = view.hub_selected.saturating_sub(view.hub_window);
    let mut state = TableState::default().with_selected(Some(rel_selected));
    frame.render_stateful_widget(table, inner, &mut state);
    set_geometry(|g| g.hub = Some(pane(inner, view.hub_window)));
}

/// Tab [1]: disk-truth inventory, filtered by substring on canonical id /
/// display name (`SPEC.md` §6.A facets land in phase 3).
fn draw_inventory_tab(
    frame: &mut ratatui::Frame,
    area: Rect,
    snap: &Snapshot,
    theme: &Theme,
    filter: &str,
    view: &super::ViewState,
) {
    // Same filtering the key dispatcher uses (display_inventory).
    let filtered: Vec<ModelAsset> = {
        let f = filter.trim().to_lowercase();
        snap.models
            .iter()
            .filter(|m| {
                f.is_empty()
                    || m.canonical_id.to_lowercase().contains(&f)
                    || m.display_name.to_lowercase().contains(&f)
            })
            .cloned()
            .collect()
    };
    let header = Row::new([
        Cell::from("NAME"),
        Cell::from("FORMAT"),
        Cell::from("QUANT"),
        Cell::from("SIZE"),
        Cell::from("UNIQUE"),
        Cell::from("INTEGRITY"),
    ])
    .style(Style::new().fg(theme.dim).add_modifier(Modifier::BOLD));
    let rows = filtered.iter().map(|m| {
        Row::new([
            Cell::from(truncate(&m.display_name, 36)),
            Cell::from(crate::model::format_label(m.format).to_string()),
            Cell::from(m.quantization.clone().unwrap_or_else(|| "-".into())),
            Cell::from(crate::ui::format::fmt_bytes(m.apparent_bytes)),
            Cell::from(crate::ui::format::fmt_bytes(m.unique_bytes)),
            Cell::from(integrity_label(m.integrity_status)).style(Style::new().fg(
                match m.integrity_status {
                    crate::model::IntegrityStatus::Ok => theme.ok,
                    _ => theme.warn,
                },
            )),
        ])
    });
    let widths = [
        Constraint::Min(24),
        Constraint::Length(12),
        Constraint::Length(8),
        Constraint::Length(10),
        Constraint::Length(10),
        Constraint::Length(14),
    ];
    let focused_here = view.focus == Focus::Tabs && view.tab == 0;
    let table = Table::new(rows, widths)
        .header(header)
        .row_highlight_style(Style::new().add_modifier(Modifier::REVERSED))
        .block(Block::default());
    let mut state = TableState::default().with_selected(if focused_here {
        Some(view.inv_selected)
    } else {
        None
    });
    frame.render_stateful_widget(table, area, &mut state);
    let offset = state.offset();
    set_geometry(|g| {
        if view.tab == 0 {
            g.inventory = Some(pane(area, offset));
        } else {
            g.storage = Some(pane(area, offset));
        }
    });
}

/// Tab [2]: unique vs apparent footprint per model (dupe candidates).
/// Same asset list + selection as Inventory — j/k navigates, drawer shows
/// the selected asset's details.
fn draw_storage_tab(
    frame: &mut ratatui::Frame,
    area: Rect,
    snap: &Snapshot,
    theme: &Theme,
    view: &super::ViewState,
) {
    let assets = display_inventory(snap, view);
    let header = Row::new([
        Cell::from("NAME"),
        Cell::from("APPARENT"),
        Cell::from("UNIQUE"),
        Cell::from("SAVED"),
        Cell::from("REFS"),
    ])
    .style(Style::new().fg(theme.dim).add_modifier(Modifier::BOLD));
    let rows = assets.iter().map(|m| {
        let saved = m.apparent_bytes.saturating_sub(m.unique_bytes);
        Row::new([
            Cell::from(truncate(&m.display_name, 32)),
            Cell::from(crate::ui::format::fmt_bytes(m.apparent_bytes)),
            Cell::from(crate::ui::format::fmt_bytes(m.unique_bytes)),
            Cell::from(if saved > 0 {
                crate::ui::format::fmt_bytes(saved)
            } else {
                "-".to_string()
            }),
            Cell::from(m.provider_refs.len().to_string()),
        ])
    });
    let widths = [
        Constraint::Min(24),
        Constraint::Length(11),
        Constraint::Length(11),
        Constraint::Length(10),
        Constraint::Length(6),
    ];
    let focused_here = view.focus == Focus::Tabs && view.tab == 1;
    let table = Table::new(rows, widths)
        .header(header)
        .row_highlight_style(Style::new().add_modifier(Modifier::REVERSED))
        .block(Block::default());
    let mut state = TableState::default().with_selected(if focused_here {
        Some(view.inv_selected)
    } else {
        None
    });
    frame.render_stateful_widget(table, area, &mut state);
    let offset = state.offset();
    set_geometry(|g| g.storage = Some(pane(area, offset)));
}

/// Tab [3]: per-instance slots / queue / KV cache.
fn draw_slots_tab(frame: &mut ratatui::Frame, area: Rect, snap: &Snapshot, theme: &Theme) {
    let mut lines: Vec<Line<'static>> = Vec::new();
    lines.push(Line::from(Span::styled(
        "  slots = parallel request slots (llama-server -np / --parallel): busy/total",
        Style::new().fg(theme.dim),
    )));
    if snap.loaded.is_empty() {
        lines.push(Line::from(Span::styled("  no loaded instances", Style::new().fg(theme.dim))));
    }
    for inst in snap.loaded.iter().take(area.height.saturating_sub(2) as usize) {
        let name = user_facing_name(inst, snap);
        let slots = match (inst.slots_busy, inst.slots_total) {
            (Some(b), Some(t)) => format!("{b}/{t} busy"),
            _ => "slots n/a".to_string(),
        };
        let queue = inst.queue_depth.map(|q| format!("queue {q}")).unwrap_or_default();
        let kv = inst
            .kv_cache_bytes
            .map(|k| format!("kv {}", crate::ui::format::fmt_bytes(k)))
            .unwrap_or_default();
        lines.push(Line::from(Span::styled(
            format!(
                "  {}  {}  {}  {}",
                truncate(&name, 32),
                slots,
                queue,
                kv
            ),
            Style::new().fg(theme.label),
        )));
    }
    frame.render_widget(Paragraph::new(lines), area);
}

/// Tab [4]: hardware + servers, two tables with load bars — scannable at a
/// glance instead of a loose column of lines.
fn draw_gpus_tab(
    frame: &mut ratatui::Frame,
    area: Rect,
    snap: &Snapshot,
    theme: &Theme,
    view: &super::ViewState,
) {
    let srv_count = snap.providers.len() as u16;
    let [hw_z, srv_z] = Layout::vertical([
        Constraint::Min(0),
        Constraint::Length((srv_count + 2).max(3)),
    ])
    .areas::<2>(area);

    // ── Hardware: system · CPU · MEM · each GPU with load bars ──
    let mut hw_rows: Vec<Row<'static>> = Vec::new();
    hw_rows.push(Row::new([
        Cell::from("OS"),
        Cell::from(if snap.host.os_name.is_empty() {
            snap.host.os.clone()
        } else {
            snap.host.os_name.clone()
        }),
        Cell::from(""),
        Cell::from(""),
        Cell::from(""),
        Cell::from(""),
    ]));
    hw_rows.push(Row::new([
        Cell::from("HOST"),
        Cell::from(if snap.host.hostname.is_empty() {
            "-".to_string()
        } else {
            snap.host.hostname.clone()
        }),
        Cell::from(Span::styled(
            "kernel",
            Style::new().fg(theme.dim),
        )),
        Cell::from(if snap.host.kernel.is_empty() {
            "-".to_string()
        } else {
            snap.host.kernel.clone()
        }),
        Cell::from(""),
        Cell::from(""),
    ]));
    hw_rows.push(Row::new([
        Cell::from("CPU"),
        Cell::from(if snap.host.cpu_model.is_empty() {
            "unknown".to_string()
        } else {
            snap.host.cpu_model.clone()
        }),
        Cell::from(Span::styled(
            crate::ui::widgets::SegmentedBar::new(
                (snap.host.cpu_usage_pct as u64).min(100),
                100,
                14,
            )
            .render_to_string(),
            Style::new().fg(theme.provider_color("vllm")),
        )),
        Cell::from(format!("{:.0}%", snap.host.cpu_usage_pct)),
        Cell::from("-"),
        Cell::from("-"),
    ]));
    hw_rows.push(Row::new([
        Cell::from("MEM"),
        Cell::from("system RAM"),
        Cell::from(Span::styled(
            crate::ui::widgets::SegmentedBar::new(snap.host.ram_used_bytes, snap.host.ram_total_bytes, 14)
                .render_to_string(),
            Style::new().fg(theme.provider_color("hf")),
        )),
        Cell::from(format!(
            "{}/{} GB",
            snap.host.ram_used_bytes / 1_000_000_000,
            snap.host.ram_total_bytes / 1_000_000_000
        )),
        Cell::from("-"),
        Cell::from("-"),
    ]));
    for g in &snap.host.gpus {
        hw_rows.push(Row::new([
            Cell::from(format!("GPU {}", g.index)),
            Cell::from(g.name.clone()),
            Cell::from(Span::styled(
                crate::ui::widgets::SegmentedBar::new(g.vram_used_bytes, g.vram_total_bytes, 14)
                    .render_to_string(),
                Style::new().fg(theme.provider_color("llama.cpp")),
            )),
            Cell::from(format!(
                "{}/{} GB",
                g.vram_used_bytes / 1_000_000_000,
                g.vram_total_bytes / 1_000_000_000
            )),
            Cell::from(g.temperature_c.map(|t| format!("{t}°C")).unwrap_or_else(|| "-".into())),
            Cell::from(g.power_watts.map(|w| format!("{w}W")).unwrap_or_else(|| "-".into())),
        ]));
    }
    hw_rows.push(Row::new([
        Cell::from("DISK"),
        Cell::from("/ (root)"),
        Cell::from(Span::styled(
            crate::ui::widgets::SegmentedBar::new(snap.host.disk_used_bytes, snap.host.disk_total_bytes, 14)
                .render_to_string(),
            Style::new().fg(theme.provider_color("ollama")),
        )),
        Cell::from(format!(
            "{}/{} GB",
            snap.host.disk_used_bytes / 1_000_000_000,
            snap.host.disk_total_bytes / 1_000_000_000
        )),
        Cell::from("-"),
        Cell::from("-"),
    ]));
    let hw_header = Row::new([
        Cell::from("HW"),
        Cell::from("DEVICE"),
        Cell::from("LOAD"),
        Cell::from("USED"),
        Cell::from("TEMP"),
        Cell::from("POWER"),
    ])
    .style(Style::new().fg(theme.dim).add_modifier(Modifier::BOLD));
    let hw_block = Block::bordered()
        .border_set(border::ROUNDED)
        .title(Span::styled(" Hardware ", Style::new().fg(theme.label).bold()))
        .border_style(Style::new().fg(theme.border));
    let hw_table = Table::new(
        hw_rows,
        [
            Constraint::Length(6),
            Constraint::Min(16),
            Constraint::Length(16),
            Constraint::Length(10),
            Constraint::Length(6),
            Constraint::Length(6),
        ],
    )
    .header(hw_header)
    .block(hw_block);
    frame.render_widget(hw_table, hw_z);

    // ── Servers: one row per provider (selectable: s start · x stop · R restart) ──
    let srv_rows = snap.providers.iter().map(|p| {
        let (glyph, color) = match p.status {
            crate::model::ProviderStatus::Running => ("●", theme.ok),
            crate::model::ProviderStatus::AuthRequired => ("▲", theme.warn),
            _ => ("○", theme.dim),
        };
        let port = p
            .port
            .map(|pt| format!(":{pt}"))
            .unwrap_or_else(|| "-".into());
        Row::new([
            Cell::from(p.kind.label().to_string())
                .style(Style::new().fg(theme.provider_color(p.kind.label()))),
            Cell::from(Span::styled(
                format!("{glyph} {}", format!("{:?}", p.status).to_lowercase()),
                Style::new().fg(color),
            )),
            Cell::from(p.pid.map(|x| x.to_string()).unwrap_or_else(|| "-".into())),
            Cell::from(port),
            Cell::from(p.bind_addr.clone().unwrap_or_else(|| "-".into())),
        ])
    });
    let srv_header = Row::new([
        Cell::from("PROVIDER"),
        Cell::from("STATUS"),
        Cell::from("PID"),
        Cell::from("PORT"),
        Cell::from("BIND"),
    ])
    .style(Style::new().fg(theme.dim).add_modifier(Modifier::BOLD));
    let srv_block = Block::bordered()
        .border_set(border::ROUNDED)
        .title(Span::styled(
            " Servers · [S] start [x] stop [R] restart ",
            Style::new().fg(theme.label).bold(),
        ))
        .border_style(Style::new().fg(theme.border));
    let srv_inner = srv_block.inner(srv_z);
    let srv_table = Table::new(
        srv_rows,
        [
            Constraint::Length(12),
            Constraint::Length(14),
            Constraint::Length(8),
            Constraint::Length(8),
            Constraint::Min(12),
        ],
    )
    .header(srv_header)
    .row_highlight_style(Style::new().add_modifier(Modifier::REVERSED))
    .block(srv_block);
    let mut state = TableState::default().with_selected(Some(view.srv_selected));
    frame.render_stateful_widget(srv_table, srv_z, &mut state);
    let offset = state.offset();
    set_geometry(|g| g.servers = Some(pane(srv_inner, offset)));
}

/// Tab [5]: live logs — kestrel's always-on event log + captured
/// llama-server stderr + provider logs, classified OOM/CUDA/error, followed
/// by current snapshot warnings.
fn draw_logs_tab(frame: &mut ratatui::Frame, area: Rect, snap: &Snapshot, theme: &Theme) {
    let budget = area.height.saturating_sub(1) as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();

    let files = crate::ops::logs::default_log_files();
    let tailed = crate::ops::logs::tail_from_files(&files, 80);
    if tailed.is_empty() {
        lines.push(Line::from(Span::styled(
            "  no log lines yet — load/unload events land in ~/.local/state/kestrel/kestrel.log",
            Style::new().fg(theme.dim),
        )));
    }
    for line in tailed.into_iter().take(budget) {
        let (glyph, color) = match line.class {
            crate::ops::logs::LineClass::Oom => ("✖ OOM ", theme.err),
            crate::ops::logs::LineClass::Error => ("✖ ", theme.err),
            crate::ops::logs::LineClass::Cuda => ("◆ ", theme.warn),
            crate::ops::logs::LineClass::Nan => ("⚠ NaN ", theme.warn),
            crate::ops::logs::LineClass::Info => ("  ", theme.label),
        };
        lines.push(Line::from(vec![
            Span::styled(glyph.to_string(), Style::new().fg(color)),
            Span::styled(truncate(&line.text, 160), Style::new().fg(color)),
        ]));
    }
    for w in snap.warnings.iter().take(budget.saturating_sub(lines.len())) {
        lines.push(Line::from(Span::styled(format!("  ⚠ {w}"), Style::new().fg(theme.warn))));
    }
    frame.render_widget(Paragraph::new(lines), area);
}

/// Footer: contextual key guide for the focused pane (doubles as the
/// action-flash area for a few seconds after any action).
fn draw_hint(
    frame: &mut ratatui::Frame,
    area: Rect,
    theme: &Theme,
    view: &super::ViewState,
    now: DateTime<Utc>,
) {
    if area.height == 0 {
        return;
    }
    if let Some((msg, is_err, until)) = &view.flash {
        if *until > now {
            let color = if *is_err { theme.err } else { theme.ok };
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(
                    format!(" ◆ {msg}"),
                    Style::new().fg(color),
                ))),
                area,
            );
            return;
        }
    }
    use super::HubSide;
    let dim = Style::new().fg(theme.dim);
    let key = |k: &str, d: &str| -> Line<'static> {
        Line::from(vec![
            Span::styled(format!(" {k} "), Style::new().fg(theme.label).bold()),
            Span::styled(format!("{d}  "), dim),
        ])
    };
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut push_line = |ls: Vec<Line<'static>>| {
        for l in ls {
            for s in l.spans {
                spans.push(s);
            }
        }
    };
    if view.filtering || view.hub_searching {
        push_line(vec![key("type", "to search"), key("enter", "apply"), key("esc", "cancel")]);
    } else if view.focus == Focus::Models {
        push_line(vec![
            key("j/k", "move"),
            key("scroll", "move"),
            key("/", "filter"),
            key("s", "sort"),
            key("l/u", "load·unload"),
            key("E", "free"),
            key("H", "hw"),
            key("p", "ping"),
            key("c", "copy"),
            key("r", "refresh"),
            key("q", "quit"),
        ]);
        push_line(vec![Line::from(Span::styled(
            format!(" hw refresh: {} ms (H cycles·saves)", view.hw_ms),
            Style::new().fg(theme.dim),
        ))]);
    } else {
        let tab = view.tab % TAB_TITLES.len();
        match tab {
            0 | 1 => push_line(vec![
                key("j/k", "move"),
                key("scroll", "move"),
                key("/", "filter"),
                key("l/u", "load·unload"),
                key("D", "delete"),
                key("P", "pull"),
                key("m", "models"),
                key("q", "quit"),
            ]),
            2 => push_line(vec![
                key("slots", "parallel request slots"),
                key("m", "models"),
                key("q", "quit"),
            ]),
            3 => push_line(vec![
                key("j/k", "select"),
                key("click", "select"),
                key("S", "start"),
                key("x", "stop"),
                key("R", "restart"),
                key("m", "models"),
                key("q", "quit"),
            ]),
            4 => push_line(vec![key("logs", "event + server + provider"), key("q", "quit")]),
            _ => push_line(vec![
                key("j/k", "move"),
                key("→/←", "tags⇄list"),
                key("scroll", "move"),
                key("\\", "search"),
                key("⏎", "tags"),
                key("[/]", "tag"),
                key("P", "pull"),
                key("r", "refetch"),
                key("q", "quit"),
            ]),
        }
    }
    let _ = HubSide::List;
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

// ---------------------------------------------------------------------------
// Pure helpers (unit-tested below)
// ---------------------------------------------------------------------------

/// TTL column: `None` → `∞`, expired → `0m`, `14m30s` → `14m`, `2h` → `120m`.
fn fmt_ttl(expires: Option<DateTime<Utc>>, now: DateTime<Utc>) -> String {
    match expires {
        None => "∞".to_string(),
        Some(exp) => {
            let mins = (exp - now).num_minutes().max(0);
            format!("{mins}m")
        }
    }
}

/// `8192` → `8k`, `32768` → `32k`, `1_048_576` → `1M`, `512` → `512`.
fn fmt_ctx(ctx: u64) -> String {
    if ctx >= 1_048_576 && ctx % 1_048_576 == 0 {
        format!("{}M", ctx / 1_048_576)
    } else if ctx >= 1024 && ctx % 1024 == 0 {
        format!("{}k", ctx / 1024)
    } else {
        ctx.to_string()
    }
}

/// Compact VRAM figure: `10.1G`, `980M`, `512B`.
fn fmt_g(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1}G", bytes as f64 / 1e9)
    } else if bytes >= 1_000_000 {
        format!("{:.0}M", bytes as f64 / 1e6)
    } else {
        format!("{bytes}B")
    }
}

/// Full `15.2 GB` figure for the header bars.
fn fmt_gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

fn state_label(state: crate::model::InstanceState) -> &'static str {
    match state {
        crate::model::InstanceState::Loading => "LOADING",
        crate::model::InstanceState::Ready => "READY",
        crate::model::InstanceState::Busy => "BUSY",
        crate::model::InstanceState::Idle => "IDLE",
        crate::model::InstanceState::Evicting => "EVICTING",
        crate::model::InstanceState::Error => "ERROR",
    }
}

fn integrity_label(s: crate::model::IntegrityStatus) -> &'static str {
    match s {
        crate::model::IntegrityStatus::Ok => "ok",
        crate::model::IntegrityStatus::Incomplete => "incomplete",
        crate::model::IntegrityStatus::Corrupt => "corrupt",
        crate::model::IntegrityStatus::MissingShard => "missing-shard",
        crate::model::IntegrityStatus::BrokenSymlink => "broken-symlink",
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(n.saturating_sub(1)).collect::<String>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ModelAsset, ModelFormat};
    use chrono::Duration;

    fn asset(id: &str, name: &str) -> ModelAsset {
        ModelAsset {
            canonical_id: id.into(),
            display_name: name.into(),
            provider_refs: vec![],
            storage_paths: vec![],
            family: None,
            architecture: None,
            param_count_b: None,
            format: ModelFormat::Gguf,
            quantization: None,
            apparent_bytes: 0,
            unique_bytes: 0,
            content_hash: None,
            dedupe_group_id: None,
            context_max: None,
            modalities: vec![],
            capabilities: vec![],
            companion_files: vec![],
            license: None,
            integrity_status: crate::model::IntegrityStatus::Ok,
            last_modified: None,
            last_used_at: None,
        }
    }

    #[test]
    fn ttl_none_is_infinity() {
        let now = Utc::now();
        assert_eq!(fmt_ttl(None, now), "∞");
    }

    #[test]
    fn ttl_past_clamps_to_zero() {
        let now = Utc::now();
        assert_eq!(fmt_ttl(Some(now - Duration::minutes(3)), now), "0m");
        assert_eq!(fmt_ttl(Some(now - Duration::hours(2)), now), "0m");
    }

    #[test]
    fn ttl_floors_minutes() {
        let now = Utc::now();
        // 14m30s → "14m"
        assert_eq!(fmt_ttl(Some(now + Duration::seconds(14 * 60 + 30)), now), "14m");
        // 2h → "120m"
        assert_eq!(fmt_ttl(Some(now + Duration::hours(2)), now), "120m");
    }

    #[test]
    fn ctx_formatting() {
        assert_eq!(fmt_ctx(512), "512");
        assert_eq!(fmt_ctx(8192), "8k");
        assert_eq!(fmt_ctx(32768), "32k");
        assert_eq!(fmt_ctx(1_048_576), "1M");
        assert_eq!(fmt_ctx(131_072), "128k");
        assert_eq!(fmt_ctx(4097), "4097"); // non-power-of-ten stays raw
    }

    #[test]
    fn compact_g_formatting() {
        assert_eq!(fmt_g(10_100_000_000), "10.1G");
        assert_eq!(fmt_g(980_000_000), "980M");
        assert_eq!(fmt_g(512), "512B");
    }
}
