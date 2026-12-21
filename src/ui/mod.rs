//! TUI event loop — `SPEC.md` §6.B. Panic-safe terminal restore guard.
//!
//! Architecture (lag-free by construction):
//! - **Data refresher task** scans providers + hardware in the background and
//!   publishes `Snapshot`s over a channel — the render path *never* awaits a
//!   scan, so keys are drawn immediately against the last known state.
//!   Hardware rides the fast tick; provider/API probes ride a slower cadence
//!   — and any `refresh.notified()` signal (`r`, or a finished action)
//!   short-circuits the wait and forces an immediate **full** refresh.
//! - **Dedicated input thread** polls crossterm every 30 ms and forwards
//!   keycodes — input latency is ~1 frame, not one data tick.
//! - **Render heartbeat** (250 ms) keeps TTL countdowns and flash messages
//!   fresh between data refreshes.
//!
//! Keymap (SPEC §6.B footer): `j/k` move · `/` filter · `s` sort · `Enter`
//! detail drawer · `l` load · `u` unload · `E` free-all · `p` ping · `c` copy ·
//! `r` refresh · `m` focus models · `1-5` tabs · `Tab` focus · `q` quit.
//! `l`/`u` operate on the Active selection OR the Inventory selection (tab 1)
//! — unloaded models are only reachable through the Inventory list.

pub mod format;
pub mod render;
pub mod theme;
pub mod widgets;

use crate::error::KestrelResult;
use crate::model::Snapshot;
use chrono::{DateTime, Utc};
use ratatui::crossterm::event::{KeyCode, KeyEventKind};
use render::Focus;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Mutable TUI session state — shared between the input handler and the
/// spawned action tasks (flash messages) behind an `Arc<Mutex<…>>`.
pub struct ViewState {
    pub focus: Focus,
    /// Zone-3 tab index, 0..`render::TAB_TITLES.len()`.
    pub tab: usize,
    /// `/` filter mode: keystrokes edit `filter` instead of dispatching verbs.
    pub filtering: bool,
    pub filter: String,
    /// Selected row index into the *displayed* (sorted + filtered) active list.
    pub selected: usize,
    /// Selected row index into the Inventory tab's filtered asset list.
    pub inv_selected: usize,
    /// Sort key cycling with `s`.
    pub sort: render::SortKey,
    /// `Enter` toggles the right-hand detail drawer.
    pub drawer_open: bool,
    /// Transient footer message: (text, is_error, shown-until).
    pub flash: Option<(String, bool, DateTime<Utc>)>,
    /// Last unloaded target (ollama tag or llama.cpp path) — `l` prefers it so
    /// "unload then re-load the same thing" is a single keypress.
    pub last_unloaded: Option<String>,
    /// Modal confirmation awaiting y/n — set by `l`/`u`/`D`/`P`/`E`.
    pub confirm: Option<Confirm>,
}

impl ViewState {
    /// Arm a modal: stash the action until the user answers y/n.
    pub fn ask(&mut self, action: Action, text: String, danger: bool) {
        self.confirm = Some(Confirm { action, text, danger });
    }
}
impl ViewState {
    fn new() -> Self {
        Self {
            focus: Focus::Models,
            tab: 0,
            filtering: false,
            filter: String::new(),
            selected: 0,
            inv_selected: 0,
            sort: render::SortKey::Vram,
            drawer_open: false,
            flash: None,
            last_unloaded: None,
            confirm: None,
        }
    }

    pub fn flash_ok(&mut self, msg: impl Into<String>) {
        self.flash = Some((msg.into(), false, Utc::now() + chrono::Duration::seconds(4)));
    }

    pub fn flash_err(&mut self, msg: impl Into<String>) {
        self.flash = Some((msg.into(), true, Utc::now() + chrono::Duration::seconds(6)));
    }
}

type Shared<T> = Arc<Mutex<T>>;

/// What one keypress asks the loop to do.
#[derive(Debug, Clone)]
pub enum Action {
    None,
    Quit,
    Refresh,
    /// Load an ollama tag or a llama.cpp GGUF path (by selection).
    Load(String),
    /// Unload an ollama tag or terminate a llama.cpp server (by selection).
    Unload(String),
    /// Free-all VRAM.
    Free,
    /// Delete an inventory target (ollama tag or GGUF path) — already confirmed.
    Delete(String),
    /// Pull/update an ollama tag (background, flash progress).
    Pull(String),
}

/// A modal confirmation: the action to run on `y` and what to tell the user.
#[derive(Debug, Clone)]
pub struct Confirm {
    pub action: Action,
    pub text: String,
    /// True for irreversible ops (delete) — red styling + stronger warning.
    pub danger: bool,
}

/// Run the interactive TUI until the user quits (`q` / Ctrl+C).
pub async fn run(interval: Duration) -> KestrelResult<()> {
    let no_color = std::env::var_os("NO_COLOR").is_some();
    let theme = theme::Theme::detect(no_color);

    use std::io::IsTerminal;
    if !std::io::stdout().is_terminal() {
        return Err(crate::error::KestrelError::Runtime(
            "`top` requires an interactive terminal (stdout is not a TTY)".into(),
        ));
    }

    let data: Shared<Option<Snapshot>> = Arc::new(Mutex::new(None));
    let view: Shared<ViewState> = Arc::new(Mutex::new(ViewState::new()));

    let (data_tx, mut data_rx) = tokio::sync::mpsc::unbounded_channel::<Snapshot>();
    let (input_tx, mut input_rx) = tokio::sync::mpsc::unbounded_channel::<KeyCode>();
    let refresh = Arc::new(tokio::sync::Notify::new());

    // ── Input thread: 30 ms crossterm poll → instant keystrokes ──────────
    {
        let tx = input_tx.clone();
        std::thread::spawn(move || loop {
            let ok = ratatui::crossterm::event::poll(Duration::from_millis(30)).unwrap_or(false);
            if ok {
                if let Ok(ratatui::crossterm::event::Event::Key(k)) =
                    ratatui::crossterm::event::read()
                {
                    if k.kind == KeyEventKind::Press && tx.send(k.code).is_err() {
                        break; // receiver dropped → TUI exiting
                    }
                }
            }
        });
    }

    // ── Refresher task: background scans; render path never blocks ───────
    // Hardware rides the fast tick; provider/API probes ride a slower cadence
    // (SPEC §6.B polling discipline). `refresh.notified()` (`r`, or a finished
    // action) short-circuits the wait and forces an immediate FULL refresh —
    // this is why `r` and post-load/unload updates feel instant.
    {
        let data_tx = data_tx.clone();
        let refresh = refresh.clone();
        let provider_cadence = interval.mul_f64(3.0).max(Duration::from_millis(1500));
        tokio::spawn(async move {
            let mut last: Snapshot = Snapshot::empty(Default::default());
            let mut forced = true; // first iteration scans everything
            let mut last_provider_scan = Instant::now() - provider_cadence;
            loop {
                // Hardware (fast path) — every iteration.
                {
                    let mut m = last.clone();
                    match crate::hw::collector().collect_lean().await {
                        Ok(hw) => m.host = hw.host,
                        Err(e) => {
                            if !m.warnings.iter().any(|w| w.starts_with("hw:")) {
                                m.warnings.push(format!("hw: {e}"));
                            }
                        }
                    }
                    m.generated_at = Utc::now();
                    let _ = data_tx.send(m.clone());
                    last = m;
                }

                // Providers — on cadence OR when forced.
                if forced || last_provider_scan.elapsed() >= provider_cadence {
                    let (providers_out, models, loaded, warnings) = scan_providers().await;
                    let mut m = last.clone();
                    m.providers = providers_out;
                    m.models = models;
                    m.loaded = loaded;
                    for w in &warnings {
                        if !m.warnings.contains(w) {
                            m.warnings.push(w.clone());
                        }
                    }
                    m.generated_at = Utc::now();
                    let _ = data_tx.send(m.clone());
                    last = m;
                    last_provider_scan = Instant::now();
                }

                // Wait for the next trigger; a notification short-circuits the
                // sleep and forces a full scan next iteration.
                forced = tokio::select! {
                    _ = refresh.notified() => true,
                    _ = tokio::time::sleep(interval) => false,
                };
            }
        });
    }
    drop(data_tx);
    drop(input_tx);

    let mut terminal = ratatui::init();
    let res = event_loop(
        &mut terminal,
        &theme,
        &view,
        &data,
        &mut input_rx,
        &mut data_rx,
        refresh,
    )
    .await;
    ratatui::restore(); // panic-safe restore: shell never left corrupted
    res
}

async fn event_loop(
    terminal: &mut ratatui::DefaultTerminal,
    theme: &theme::Theme,
    view: &Shared<ViewState>,
    data: &Shared<Option<Snapshot>>,
    input_rx: &mut tokio::sync::mpsc::UnboundedReceiver<KeyCode>,
    data_rx: &mut tokio::sync::mpsc::UnboundedReceiver<Snapshot>,
    refresh: Arc<tokio::sync::Notify>,
) -> KestrelResult<()> {
    // 250 ms heartbeat: TTL countdown + flash expiry redraw between scans.
    let mut heartbeat = tokio::time::interval(Duration::from_millis(250));
    heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    draw_frame(terminal, view, data, theme)?;

    loop {
        tokio::select! {
            Some(code) = input_rx.recv() => {
                match handle_key(view, data, code) {
                    Action::Quit => return Ok(()),
                    Action::None => {}
                    Action::Refresh => refresh.notify_one(),
                    Action::Load(tag) => {
                        let view = view.clone();
                        let refresh = refresh.clone();
                        tokio::task::spawn_blocking(move || {
                            let cfg = crate::config::Config::load();
                            let rt = match tokio::runtime::Runtime::new() {
                                Ok(r) => r,
                                Err(e) => {
                                    view.lock().unwrap().flash_err(format!("load: {e}"));
                                    return;
                                }
                            };
                            match rt.block_on(crate::ops::lifecycle::load_model(
                                &cfg, None, &tag, None, None,
                            )) {
                                Ok(msg) => view.lock().unwrap().flash_ok(msg),
                                Err(e) => view.lock().unwrap().flash_err(format!("load: {e}")),
                            }
                            refresh.notify_one();
                        });
                    }
                    Action::Unload(tag) => {
                        let view = view.clone();
                        let refresh = refresh.clone();
                        tokio::task::spawn_blocking(move || {
                            let cfg = crate::config::Config::load();
                            let rt = match tokio::runtime::Runtime::new() {
                                Ok(r) => r,
                                Err(e) => {
                                    view.lock().unwrap().flash_err(format!("unload: {e}"));
                                    return;
                                }
                            };
                            match rt.block_on(crate::ops::lifecycle::unload_model(&cfg, &tag, None)) {
                                Ok(n) => {
                                    let mut v = view.lock().unwrap();
                                    v.last_unloaded = Some(tag.clone());
                                    v.flash_ok(format!("unloaded {n} instance(s) of `{tag}`"));
                                }
                                Err(e) => view.lock().unwrap().flash_err(format!("unload: {e}")),
                            }
                            refresh.notify_one();
                        });
                    }
                    Action::Delete(target) => {
                        let view = view.clone();
                        let refresh = refresh.clone();
                        tokio::task::spawn_blocking(move || {
                            let cfg = crate::config::Config::load();
                            let rt = match tokio::runtime::Runtime::new() {
                                Ok(r) => r,
                                Err(e) => {
                                    view.lock().unwrap().flash_err(format!("delete: {e}"));
                                    return;
                                }
                            };
                            match rt.block_on(crate::ops::lifecycle::delete_target(&cfg, &target))
                            {
                                Ok(msg) => view.lock().unwrap().flash_ok(msg),
                                Err(e) => view.lock().unwrap().flash_err(format!("delete: {e}")),
                            }
                            refresh.notify_one();
                        });
                    }
                    Action::Pull(tag) => {
                        let view = view.clone();
                        let refresh = refresh.clone();
                        tokio::task::spawn_blocking(move || {
                            let cfg = crate::config::Config::load();
                            let rt = match tokio::runtime::Runtime::new() {
                                Ok(r) => r,
                                Err(e) => {
                                    view.lock().unwrap().flash_err(format!("pull: {e}"));
                                    return;
                                }
                            };
                            // Progress lands in the flash line; the final
                            // message replaces it.
                            let reporter_view = view.clone();
                            let tag_for_progress = tag.clone();
                            let report = move |line: String| {
                                reporter_view
                                    .lock()
                                    .unwrap()
                                    .flash_ok(format!("pull `{tag_for_progress}`: {line}"));
                            };
                            match rt.block_on(crate::ops::lifecycle::pull_ollama_progress(
                                &cfg, &tag, &report,
                            )) {
                                Ok(total) => view.lock().unwrap().flash_ok(format!(
                                    "pulled `{tag}` ({})",
                                    crate::ops::storage::human_bytes(total)
                                )),
                                Err(e) => view.lock().unwrap().flash_err(format!("pull: {e}")),
                            }
                            refresh.notify_one();
                        });
                    }
                    Action::Free => {
                        let view = view.clone();
                        let refresh = refresh.clone();
                        tokio::task::spawn_blocking(move || {
                            let rt = match tokio::runtime::Runtime::new() {
                                Ok(r) => r,
                                Err(e) => {
                                    view.lock().unwrap().flash_err(format!("free: {e}"));
                                    return;
                                }
                            };
                            match rt.block_on(crate::ops::lifecycle::free_reclaim(None)) {
                                Ok((vram, n, elapsed)) => view.lock().unwrap().flash_ok(format!(
                                    "Reclaimed ~{:.1} GB VRAM in {:.1}s ({n} evicted)",
                                    vram as f64 / 1e9,
                                    elapsed.as_secs_f64()
                                )),
                                Err(e) => view.lock().unwrap().flash_err(format!("free: {e}")),
                            }
                            refresh.notify_one();
                        });
                    }
                }
            }
            Some(snap) = data_rx.recv() => {
                *data.lock().unwrap() = Some(snap);
            }
            _ = heartbeat.tick() => {} // redraw for TTL/flash freshness
            _ = tokio::signal::ctrl_c() => return Ok(()),
        }
        draw_frame(terminal, view, data, theme)?;
    }
}

fn draw_frame(
    terminal: &mut ratatui::DefaultTerminal,
    view: &Shared<ViewState>,
    data: &Shared<Option<Snapshot>>,
    theme: &theme::Theme,
) -> KestrelResult<()> {
    let view_guard = view.lock().unwrap();
    let snap_guard = data.lock().unwrap();
    if let Some(snap) = snap_guard.as_ref() {
        terminal.draw(|frame| {
            render::draw(frame, snap, theme, &view_guard, Utc::now());
        })?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Key dispatch
// ---------------------------------------------------------------------------

/// Key dispatch. Pure/sync — async side effects come back as `Action`s.
fn handle_key(view: &Shared<ViewState>, data: &Shared<Option<Snapshot>>, code: KeyCode) -> Action {
    use KeyCode as K;

    let mut view = view_arc_lock(view);
    // A pending confirmation swallows every key except its answers — even
    // `q` (an accidental quit behind a modal would lose the TUI) and `/`.
    if view.confirm.is_some() {
        return match code {
            K::Char('y') | K::Enter => match view.confirm.take() {
                Some(c) => c.action,
                None => Action::None,
            },
            K::Char('n') | K::Esc => {
                view.confirm = None;
                Action::None
            }
            _ => Action::None,
        };
    }
    if view.filtering {
        return match code {
            K::Enter | K::Esc => {
                view.filtering = false;
                Action::None
            }
            K::Backspace => {
                view.filter.pop();
                Action::None
            }
            K::Char(c) => {
                view.filter.push(c);
                Action::None
            }
            _ => Action::None,
        };
    }

    let snap = data.lock().unwrap();
    let snap = snap.as_ref();
    // Two displayed lists; which owns j/k + `l`/`u` depends on focus/tab.
    let list: Vec<crate::model::LoadedInstance> = match snap {
        Some(s) => render::display_list(s, &view),
        None => Vec::new(),
    };
    let inventory: Vec<crate::model::ModelAsset> = match snap {
        Some(s) => render::display_inventory(s, &view),
        None => Vec::new(),
    };
    // Inventory AND Storage & Dupes share the asset selection (observed bug:
    // on the storage tab, j/k/arrows moved the hidden models selection
    // instead, so the highlighted row never moved).
    let inventory_focus = view.focus == Focus::Tabs && view.tab <= 1;

    match code {
        K::Char('q') | K::Esc => Action::Quit,
        K::Char('j') | K::Down => {
            if inventory_focus {
                view.inv_selected += 1;
            } else {
                view.selected += 1;
            }
            clamp_selection(&mut view, list.len(), inventory.len(), inventory_focus);
            Action::None
        }
        K::Char('k') | K::Up => {
            if inventory_focus {
                view.inv_selected = view.inv_selected.saturating_sub(1);
            } else {
                view.selected = view.selected.saturating_sub(1);
            }
            Action::None
        }
        K::Char('g') | K::Home => {
            if inventory_focus {
                view.inv_selected = 0;
            } else {
                view.selected = 0;
            }
            Action::None
        }
        K::Char('G') | K::End => {
            if inventory_focus {
                view.inv_selected = inventory.len().saturating_sub(1);
            } else {
                view.selected = list.len().saturating_sub(1);
            }
            Action::None
        }
        K::Char('m') => {
            view.focus = Focus::Models;
            Action::None
        }
        K::Tab => {
            view.focus = match view.focus {
                Focus::Header => Focus::Models,
                Focus::Models => Focus::Tabs,
                Focus::Tabs => Focus::Header,
            };
            Action::None
        }
        K::Enter | K::Char('d') => {
            view.drawer_open = !view.drawer_open;
            Action::None
        }
        K::Char('/') => {
            view.filtering = true;
            Action::None
        }
        K::Char('s') => {
            view.sort = match view.sort {
                render::SortKey::Name => render::SortKey::Vram,
                render::SortKey::Vram => render::SortKey::Tps,
                render::SortKey::Tps => render::SortKey::Name,
            };
            view.selected = 0;
            Action::None
        }
        K::Char(c @ '1'..='5') => {
            view.tab = (c as u8 - b'1') as usize;
            view.focus = Focus::Tabs;
            Action::None
        }
        K::Char('r') => Action::Refresh,
        K::Char('c') => {
            if let Some(inst) = list.get(view.selected) {
                let id = ollama_tag(inst).unwrap_or_else(|| inst.instance_id.clone());
                // OSC 52: clipboard write without any external dependency.
                print!("\x1b]52;c;{}\x07", widgets::osc52_copy(&id));
                let _ = std::io::Write::flush(&mut std::io::stdout());
                view.flash_ok(format!("copied `{id}` to clipboard"));
            }
            Action::None
        }
        // `l`/`u` operate on the Active selection OR the Inventory selection —
        // unloaded models are only reachable through Inventory (tab 1).
        K::Char('l') => {
            // Active selection first; if that row is gone (just unloaded) or
            // the list is empty, fall back to the Inventory selection so `l`
            // directly re-loads what was just unloaded.
            let target = if inventory_focus {
                inventory.get(view.inv_selected).and_then(|a| {
                    ollama_tag_of_asset(a).or_else(|| llama_path_of_asset(a))
                })
            } else {
                list.get(view.selected)
                    .and_then(|inst| {
                        ollama_tag(inst).or_else(|| {
                            inst.instance_id.strip_prefix("path:").map(str::to_string)
                        })
                    })
                    .or_else(|| view.last_unloaded.clone())
                    .or_else(|| {
                        inventory.get(view.inv_selected).and_then(|a| {
                            ollama_tag_of_asset(a).or_else(|| llama_path_of_asset(a))
                        })
                    })
            };
            match target {
                Some(tag) => {
                    view.ask(Action::Load(tag.clone()), format!("Load `{tag}`?"), false);
                    Action::None
                }
                None => {
                    view.flash_err("load: selection has no ollama tag or llama.cpp path");
                    Action::None
                }
            }
        }
        K::Char('u') => {
            let target = if inventory_focus {
                inventory.get(view.inv_selected).and_then(|a| {
                    ollama_tag_of_asset(a).or_else(|| llama_path_of_asset(a))
                })
            } else {
                list.get(view.selected)
                    .and_then(|inst| {
                        ollama_tag(inst).or_else(|| {
                            inst.instance_id.strip_prefix("path:").map(str::to_string)
                        })
                    })
                    .or_else(|| {
                        inventory.get(view.inv_selected).and_then(|a| {
                            ollama_tag_of_asset(a).or_else(|| llama_path_of_asset(a))
                        })
                    })
            };
            match target {
                Some(tag) => {
                    let what = if tag.starts_with('/') {
                        "Stop server + unload".to_string()
                    } else {
                        "Unload".to_string()
                    };
                    view.ask(Action::Unload(tag.clone()), format!("{what} `{tag}`?"), false);
                    Action::None
                }
                None => {
                    view.flash_err("unload: selection has no ollama tag or llama.cpp path");
                    Action::None
                }
            }
        }
        K::Char('E') => {
            view.ask(
                Action::Free,
                "Evict ALL loaded models to free VRAM?".to_string(),
                false,
            );
            Action::None
        }
        // `D` delete — modal confirmation (irreversible).
        K::Char('D') => {
            let Some(target) = inventory_focus
                .then(|| inventory.get(view.inv_selected))
                .flatten()
                .and_then(delete_target_of)
            else {
                view.flash_err("delete: select a model on the Inventory tab first");
                return Action::None;
            };
            // Never delete weights a running instance holds.
            if list.iter().any(|i| i.instance_id == format!("path:{target}")) {
                view.flash_err("delete: this model is loaded — unload it first");
                return Action::None;
            }
            view.ask(
                Action::Delete(target.clone()),
                format!("Permanently delete `{target}` from disk?"),
                true,
            );
            Action::None
        }
        // `P` pull/update — ollama tags only (GGUF files are already on disk).
        K::Char('P') => {
            let Some(asset) = inventory_focus
                .then(|| inventory.get(view.inv_selected))
                .flatten()
            else {
                view.flash_err("pull: select a model on the Inventory tab first");
                return Action::None;
            };
            match ollama_tag_of_asset(asset) {
                Some(tag) => {
                    view.ask(
                        Action::Pull(tag.clone()),
                        format!("Pull/update `{tag}`? (downloads from the registry)"),
                        false,
                    );
                    Action::None
                }
                None => {
                    view.flash_err("pull: only ollama models can be pulled (loose GGUFs are already on disk)");
                    Action::None
                }
            }
        }
        K::Char('p') => {
            if let Some(snap) = snap {
                let summary = snap
                    .providers
                    .iter()
                    .map(|p| format!("{} {}", p.id, format!("{:?}", p.status).to_lowercase()))
                    .collect::<Vec<_>>()
                    .join(" · ");
                let degraded = snap
                    .providers
                    .iter()
                    .any(|p| p.status != crate::model::ProviderStatus::Running);
                if degraded {
                    view.flash_err(format!("ping: {summary}"));
                } else {
                    view.flash_ok(format!("ping: {summary}"));
                }
            }
            Action::None
        }
        _ => Action::None,
    }
}

fn view_arc_lock(view: &Shared<ViewState>) -> std::sync::MutexGuard<'_, ViewState> {
    view.lock().unwrap()
}

/// Clamp whichever selection the current focus owns.
fn clamp_selection(
    view: &mut ViewState,
    list_len: usize,
    inv_len: usize,
    inventory_focus: bool,
) {
    if inventory_focus {
        if inv_len == 0 {
            view.inv_selected = 0;
        } else {
            view.inv_selected = view.inv_selected.min(inv_len - 1);
        }
    } else if list_len == 0 {
        view.selected = 0;
    } else {
        view.selected = view.selected.min(list_len - 1);
    }
}

/// Ollama tag from an instance id (`ollama:qwen2.5:0.5b#<hash>` → the tag).
fn ollama_tag(inst: &crate::model::LoadedInstance) -> Option<String> {
    let rest = inst.instance_id.strip_prefix("ollama:")?;
    Some(match rest.split_once('#') {
        Some((tag, _)) => tag.to_string(),
        None => rest.to_string(),
    })
}

/// Ollama tag for a disk asset (from its provider refs) — used by the
/// Inventory tab, which is how unloaded models become loadable.
fn ollama_tag_of_asset(asset: &crate::model::ModelAsset) -> Option<String> {
    asset
        .provider_refs
        .iter()
        .find(|r| r.kind == crate::model::ProviderKind::Ollama)
        .map(|r| r.local_ref.clone())
}

/// What `D` should delete for the selected asset: its ollama tag (first
/// ollama ref) or its GGUF path on disk.
fn delete_target_of(asset: &crate::model::ModelAsset) -> Option<String> {
    ollama_tag_of_asset(asset).or_else(|| llama_path_of_asset(asset))
}

/// llama.cpp GGUF path from an asset's provider refs or its own paths.
fn llama_path_of_asset(asset: &crate::model::ModelAsset) -> Option<String> {    if let Some(r) = asset
        .provider_refs
        .iter()
        .find(|r| r.kind == crate::model::ProviderKind::LlamaCpp)
    {
        return Some(r.local_ref.clone());
    }
    asset
        .storage_paths
        .iter()
        .find(|p| p.extension().is_some_and(|e| e == "gguf"))
        .map(|p| p.to_string_lossy().into_owned())
}

/// Provider-side scan only (used by the slow refresher cadence).
async fn scan_providers() -> (
    Vec<crate::model::Provider>,
    Vec<crate::model::ModelAsset>,
    Vec<crate::model::LoadedInstance>,
    Vec<String>,
) {
    let cfg = crate::config::Config::load();
    let mut providers_out = Vec::new();
    let mut models = Vec::new();
    let mut loaded = Vec::new();
    let mut warnings = Vec::new();
    for adapter in crate::providers::registry(&cfg) {
        match adapter.scan().await {
            Ok(scan) => {
                if let Some(p) = scan.provider {
                    providers_out.push(p);
                }
                models.extend(scan.assets);
                loaded.extend(scan.loaded);
            }
            Err(e) => warnings.push(format!("{}: {e}", adapter.id())),
        }
    }
    let report = crate::reconcile::reconcile(models, loaded);
    (providers_out, report.models, report.loaded, warnings)
}
