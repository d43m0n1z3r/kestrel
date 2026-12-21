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
//! Keymap: `j/k` move · `/` filter (models/inventory/hub) · `s` sort ·
//! `l`/`u` load·unload · `D` delete · `P` pull · `E` free-all · `p` ping ·
//! `c` copy · `r` refresh · `m` focus models · `1-6` tabs · `Tab` focus ·
//! `q` quit. On [4] Servers: `S` start · `x` stop · `R` restart. On [6] Hub:
//! `→/←` tags⇄list · `⏎` fetch tags · `[`/`]` tag. Mouse: left click
//! selects rows/tabs, wheel scrolls the list under the cursor.

pub mod format;
pub mod render;
pub mod theme;
pub mod widgets;

use crate::error::KestrelResult;use crate::model::Snapshot;
use chrono::{DateTime, Utc};
use ratatui::crossterm::event::{KeyCode, KeyEventKind, MouseButton, MouseEventKind};
use render::Focus;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Hardware refresh cadence in ms — shared refresher ⇄ `H` key handler.
pub static HW_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1000);

/// One input event from the reader thread — keyboard OR mouse.
#[derive(Debug, Clone, Copy)]
pub enum InputEvent {
    /// Full key event: backspace on some terminals arrives as Ctrl+H, so
    /// modifiers must survive to the handler.
    Key(ratatui::crossterm::event::KeyEvent),
    /// (column, row, kind) for the events kestrel acts on: left click and wheel.
    Mouse(u16, u16, MouseEventKind),
}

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
    /// Transient footer message: (text, is_error, shown-until).
    pub flash: Option<(String, bool, DateTime<Utc>)>,
    /// Last unloaded target (ollama tag or llama.cpp path) — `l` prefers it so
    /// "unload then re-load the same thing" is a single keypress.
    pub last_unloaded: Option<String>,
    /// Modal confirmation awaiting y/n — set by `l`/`u`/`D`/`P`/`E`.
    pub confirm: Option<Confirm>,
    /// Selected row in the [4] Servers table.
    pub srv_selected: usize,
    /// Pending sudo password entry (typed by the user, masked, never logged).
    pub password: Option<PasswordCtx>,
    /// Hub tab ([6]): fetched catalog + selection + tag state.
    pub hub_models: Option<crate::ops::hub::HubCatalog>,
    pub hub_selected: usize,
    pub hub_loading: bool,
    pub hub_page: Option<(String, crate::ops::hub::ModelPage)>,
    pub hub_tag_selected: usize,
    /// Which half of the Hub owns j/k: the model list or the tag list.
    pub hub_side: HubSide,
    /// Hub's own search box (`\`): applied query + input-mode flag + buffer.
    pub hub_search: String,
    pub hub_searching: bool,
    pub hub_input: String,
    /// First visible row of the Hub list (manual viewport: the wheel scrolls
    /// the content and the highlight keeps its screen position; j/k move the
    /// highlight and scroll only when it hits an edge).
    pub hub_window: usize,
    /// Hub sub-mode: Browse (registry) vs For You (machine suggestions).
    pub hub_mode: HubMode,
    /// Hub source: ollama registry vs huggingface.
    pub hub_source: crate::ops::hub::Source,
    /// HF: fetched file tree for the selected repo (gguf weights).
    pub hf_files: Option<(String, Vec<crate::ops::hub::TagInfo>)>,
    /// Saved machine evaluation ("For You") — computed once, kept for
    /// navigation, re-runnable.
    pub hub_suggest: Option<crate::ops::hub::SuggestReport>,
    /// Current hardware refresh cadence (ms) — `H` cycles + saves.
    pub hw_ms: u64,
    pub hub_suggest_loading: bool,
    pub sug_selected: usize,
    pub sug_window: usize,
}

/// Hub sub-modes: browse the registry, or ranked suggestions for this machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HubMode {
    #[default]
    Browse,
    Suggest,
}

/// Hub internal focus: ← list, → tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HubSide {
    #[default]
    List,
    Tags,
}

/// A sudo prompt: what to run once the password is submitted.
#[derive(Debug, Clone)]
pub struct PasswordCtx {
    pub prompt: String,
    pub buffer: String,
    pub provider: String,
    pub unit: String,
    pub verb: String,
}

impl ViewState {
    /// Arm a modal: stash the action until the user answers y/n.
    pub fn ask(&mut self, action: Action, text: String, danger: bool) {
        self.confirm = Some(Confirm { action, text, danger });
    }
}
impl ViewState {
    fn new(hw_ms: u64) -> Self {
        Self {
            focus: Focus::Models,
            tab: 0,
            filtering: false,
            filter: String::new(),
            selected: 0,
            inv_selected: 0,
            sort: render::SortKey::Vram,
            flash: None,
            last_unloaded: None,
            confirm: None,
            srv_selected: 0,
            password: None,
            hub_models: None,
            hub_selected: 0,
            hub_loading: false,
            hub_page: None,
            hub_tag_selected: 0,
            hub_side: HubSide::List,
            hub_search: String::new(),
            hub_searching: false,
            hub_input: String::new(),
            hub_window: 0,
            hub_mode: HubMode::Browse,
            hub_source: crate::ops::hub::Source::Ollama,
            hf_files: None,
            hub_suggest: None,
            hub_suggest_loading: false,
            hw_ms,
            sug_selected: 0,
            sug_window: 0,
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
    /// systemd service action on a provider unit (verb: start/stop/restart).
    Service { provider: String, verb: String },
    /// Same, with the user-typed sudo password.
    ServiceSudo {
        provider: String,
        verb: String,
        password: String,
    },
    /// Hub: (re)search the directory with the current filter.
    HubSearch,
    /// Hub: fetch tag variants for one model name.
    HubTags(String),
    /// Hub: pull a remote model (`name` or `name:tag`) via the ollama API.
    HubPull(String),
    /// Hub: (re)run the machine-based suggestion evaluation.
    HubSuggest,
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
    // Hardware refresh cadence (250/500/1000/2000 ms, `H` cycles + saves).
    let prefs = crate::config::TuiPrefs::load();
    HW_MS.store(prefs.hw_interval_ms, std::sync::atomic::Ordering::Relaxed);
    let no_color = std::env::var_os("NO_COLOR").is_some();
    let theme = theme::Theme::detect(no_color);

    use std::io::IsTerminal;
    if !std::io::stdout().is_terminal() {
        return Err(crate::error::KestrelError::Runtime(
            "`top` requires an interactive terminal (stdout is not a TTY)".into(),
        ));
    }

    let data: Shared<Option<Snapshot>> = Arc::new(Mutex::new(None));
    let view: Shared<ViewState> = Arc::new(Mutex::new(ViewState::new(prefs.hw_interval_ms)));

    let (data_tx, mut data_rx) = tokio::sync::mpsc::unbounded_channel::<Snapshot>();
    let (input_tx, mut input_rx) = tokio::sync::mpsc::unbounded_channel::<InputEvent>();
    let refresh = Arc::new(tokio::sync::Notify::new());

    // ── Input thread: 30 ms crossterm poll → instant keystrokes ──────────
    {
        let tx = input_tx.clone();
        std::thread::spawn(move || loop {
            let ok = ratatui::crossterm::event::poll(Duration::from_millis(30)).unwrap_or(false);
            if ok {
                match ratatui::crossterm::event::read() {
                    Ok(ratatui::crossterm::event::Event::Key(k)) => {
                        if k.kind == KeyEventKind::Press && tx.send(InputEvent::Key(k)).is_err() {
                            break; // receiver dropped → TUI exiting
                        }
                    }
                    Ok(ratatui::crossterm::event::Event::Mouse(m)) => match m.kind {
                        MouseEventKind::Down(MouseButton::Left) => {
                            if tx.send(InputEvent::Mouse(m.column, m.row, m.kind)).is_err() {
                                break;
                            }
                        }
                        MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => {
                            if tx.send(InputEvent::Mouse(m.column, m.row, m.kind)).is_err() {
                                break;
                            }
                        }
                        _ => {} // drags/moves/right-click: ignored
                    },
                    _ => {}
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
            let mut last_hw_scan = Instant::now();
            loop {
                // Hardware rides its own configurable cadence (`H` cycles it).
                let hw_due = forced || last_hw_scan.elapsed().as_millis() as u64
                    >= HW_MS.load(std::sync::atomic::Ordering::Relaxed);
                if hw_due {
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
                    last_hw_scan = Instant::now();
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
                // Tick no slower than the hardware cadence so `H`=250ms is
                // actually honored.
                let tick = interval
                    .min(Duration::from_millis(HW_MS.load(std::sync::atomic::Ordering::Relaxed)))
                    .max(Duration::from_millis(100));
                forced = tokio::select! {
                    _ = refresh.notified() => true,
                    _ = tokio::time::sleep(tick) => false,
                };
            }
        });
    }
    drop(data_tx);
    drop(input_tx);

    let mut terminal = ratatui::init();
    // Mouse reporting: click-to-select, wheel-to-scroll (restored on exit).
    use ratatui::crossterm::execute;
    let _ = execute!(
        std::io::stdout(),
        ratatui::crossterm::event::EnableMouseCapture
    );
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
    let _ = execute!(
        std::io::stdout(),
        ratatui::crossterm::event::DisableMouseCapture
    );
    ratatui::restore(); // panic-safe restore: shell never left corrupted
    res
}

async fn event_loop(
    terminal: &mut ratatui::DefaultTerminal,
    theme: &theme::Theme,
    view: &Shared<ViewState>,
    data: &Shared<Option<Snapshot>>,
    input_rx: &mut tokio::sync::mpsc::UnboundedReceiver<InputEvent>,
    data_rx: &mut tokio::sync::mpsc::UnboundedReceiver<Snapshot>,
    refresh: Arc<tokio::sync::Notify>,
) -> KestrelResult<()> {
    // 250 ms heartbeat: TTL countdown + flash expiry redraw between scans.
    let mut heartbeat = tokio::time::interval(Duration::from_millis(250));
    heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    draw_frame(terminal, view, data, theme)?;

    loop {
        tokio::select! {
            Some(input) = input_rx.recv() => {
                let action = match input {
                    InputEvent::Key(key) => {
                        log_key_event(&key);
                        handle_key(view, data, key)
                    }
                    InputEvent::Mouse(x, y, kind) => handle_mouse(view, data, x, y, kind),
                };
                match action {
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
                    Action::Service { provider, verb } => {
                        let view = view.clone();
                        let refresh = refresh.clone();
                        tokio::task::spawn_blocking(move || {
                            if provider == "llama_cpp" {
                                // Unprivileged: SIGTERM the spawned servers.
                                match crate::ops::service::stop_llama_cpp_servers() {
                                    Ok(n) => view.lock().unwrap().flash_ok(format!(
                                        "stopped {n} llama.cpp server(s)"
                                    )),
                                    Err(e) => {
                                        view.lock().unwrap().flash_err(format!("service: {e}"))
                                    }
                                }
                                refresh.notify_one();
                                return;
                            }
                            let Some(unit) = crate::ops::service::unit_for(&provider) else {
                                view.lock().unwrap().flash_err(format!(
                                    "no known service unit for `{provider}`"
                                ));
                                return;
                            };
                            // Try unprivileged first; on failure ask for a
                            // sudo password (modal) and retry there.
                            match crate::ops::service::perform(unit, &verb, None) {
                                Ok(msg) => view.lock().unwrap().flash_ok(msg),
                                Err(_) => {
                                    let mut v = view.lock().unwrap();
                                    v.password = Some(crate::ui::PasswordCtx {
                                        prompt: format!(
                                            "sudo password for `systemctl {verb} {unit}`:"
                                        ),
                                        buffer: String::new(),
                                        provider,
                                        unit: unit.to_string(),
                                        verb,
                                    });
                                }
                            }
                            refresh.notify_one();
                        });
                    }
                    Action::ServiceSudo {
                        provider,
                        verb,
                        password,
                    } => {
                        let view = view.clone();
                        let refresh = refresh.clone();
                        tokio::task::spawn_blocking(move || {
                            let Some(unit) = crate::ops::service::unit_for(&provider) else {
                                return;
                            };
                            match crate::ops::service::perform(unit, &verb, Some(&password)) {
                                Ok(msg) => view.lock().unwrap().flash_ok(msg),
                                Err(e) => view.lock().unwrap().flash_err(format!("service: {e}")),
                            }
                            refresh.notify_one();
                        });
                    }
                    Action::HubSearch => {
                        let view = view.clone();
                        tokio::spawn(async move {
                            let (query, source) = {
                                let v = view.lock().unwrap();
                                (v.hub_search.clone(), v.hub_source)
                            };
                            match crate::ops::hub::search_cached(&query, source).await {
                                Ok(cat) => {
                                    let first = {
                                        let mut v = view.lock().unwrap();
                                        v.hub_models = Some(cat);
                                        v.hub_selected = 0;
                                        v.hub_window = 0;
                                        v.hub_page = None;
                                        v.hf_files = None;
                                        v.hub_tag_selected = 0;
                                        v.hub_side = HubSide::List;
                                        render::display_hub(&v)
                                            .first()
                                            .map(|e| e.name.clone())
                                    };
                                    view.lock().unwrap().hub_loading = false;
                                    // Prime the details for the first entry so
                                    // → /tags work right after a source switch.
                                    if let Some(name) = first {
                                        let view2 = view.clone();
                                        let _ = tokio::spawn(async move {
                                            match source {
                                                crate::ops::hub::Source::Ollama => {
                                                    if let Ok(page) =
                                                        crate::ops::hub::model_page_cached(&name)
                                                            .await
                                                    {
                                                        let mut v = view2.lock().unwrap();
                                                        v.hub_page = Some((name, page));
                                                    }
                                                }
                                                crate::ops::hub::Source::HuggingFace => {
                                                    if let Ok(files) =
                                                        crate::ops::hub::hf_files_cached(&name)
                                                            .await
                                                    {
                                                        let mut v = view2.lock().unwrap();
                                                        v.hf_files = Some((name, files));
                                                    }
                                                }
                                            }
                                        });
                                    }
                                }
                                Err(e) => {
                                    let mut v = view.lock().unwrap();
                                    v.hub_loading = false;
                                    v.flash_err(format!("hub: {e}"));
                                }
                            }
                        });
                    }
                    Action::HubTags(name) => {
                        let view = view.clone();
                        let source = view.lock().unwrap().hub_source;
                        tokio::spawn(async move {
                            match source {
                                crate::ops::hub::Source::Ollama => {
                                    match crate::ops::hub::model_page_cached(&name).await {
                                        Ok(page) => {
                                            let mut v = view.lock().unwrap();
                                            v.hub_page = Some((name.clone(), page));
                                            v.hub_tag_selected = 0;
                                            v.hub_loading = false;
                                        }
                                        Err(e) => {
                                            let mut v = view.lock().unwrap();
                                            v.hub_loading = false;
                                            v.flash_err(format!("hub: {e}"));
                                        }
                                    }
                                }
                                crate::ops::hub::Source::HuggingFace => {
                                    match crate::ops::hub::hf_files_cached(&name).await {
                                        Ok(files) => {
                                            let mut v = view.lock().unwrap();
                                            v.hf_files = Some((name.clone(), files));
                                            v.hub_tag_selected = 0;
                                            v.hub_loading = false;
                                        }
                                        Err(e) => {
                                            let mut v = view.lock().unwrap();
                                            v.hub_loading = false;
                                            v.flash_err(format!("hub: {e}"));
                                        }
                                    }
                                }
                            }
                        });
                    }
                    Action::HubPull(target) => {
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
                            let reporter_view = view.clone();
                            let target_for_progress = target.clone();
                            let report = move |line: String| {
                                reporter_view
                                    .lock()
                                    .unwrap()
                                    .flash_ok(format!("pull `{target_for_progress}`: {line}"));
                            };
                            match rt.block_on(crate::ops::lifecycle::pull_ollama_progress(
                                &cfg, &target, &report,
                            )) {
                                Ok(total) => {
                                    crate::ops::logs::log_event(
                                        "pull",
                                        &format!("hub `{target}` ({total} bytes)"),
                                    );
                                    view.lock().unwrap().flash_ok(format!(
                                        "pulled `{target}` ({})",
                                        crate::ops::storage::human_bytes(total)
                                    ));
                                }
                                Err(e) => view.lock().unwrap().flash_err(format!("pull: {e}")),
                            }
                            refresh.notify_one();
                        });
                    }
                    Action::HubSuggest => {
                        let view = view.clone();
                        let host = data
                            .lock()
                            .unwrap()
                            .as_ref()
                            .map(|s| s.host.clone())
                            .unwrap_or_default();
                        tokio::spawn(async move {
                            // Both sources participate: merge the ollama and
                            // HF catalogs (cached — instant if already fetched).
                            let mut entries: Vec<crate::ops::hub::HubEntry> = Vec::new();
                            if let Ok(cat) = crate::ops::hub::search_cached(
                                "",
                                crate::ops::hub::Source::Ollama,
                            )
                            .await
                            {
                                entries.extend(cat.entries);
                            }
                            if let Ok(cat) = crate::ops::hub::search_cached(
                                "",
                                crate::ops::hub::Source::HuggingFace,
                            )
                            .await
                            {
                                entries.extend(cat.entries);
                            }
                            if entries.is_empty() {
                                let mut v = view.lock().unwrap();
                                v.hub_suggest_loading = false;
                                v.flash_err("hub suggestions: offline — no catalog available");
                                return;
                            }
                            match crate::ops::hub::evaluate_suggestions(&entries, &host, 16).await {
                                Ok(report) => {
                                    let mut v = view.lock().unwrap();
                                    v.hub_suggest = Some(report);
                                    v.hub_suggest_loading = false;
                                    v.sug_selected = 0;
                                    v.sug_window = 0;
                                }
                                Err(e) => {
                                    let mut v = view.lock().unwrap();
                                    v.hub_suggest_loading = false;
                                    v.flash_err(format!("hub suggestions: {e}"));
                                }
                            }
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
fn handle_key(
    view: &Shared<ViewState>,
    data: &Shared<Option<Snapshot>>,
    key: ratatui::crossterm::event::KeyEvent,
) -> Action {
    use ratatui::crossterm::event::KeyModifiers as Mods;
    use KeyCode as K;

    let mut view = view_arc_lock(view);
    // Modifier chords have no bindings — three special cases:
    // - Ctrl+C quits.
    // - Terminals that send Backspace as 0x08 make crossterm parse it as
    //   `Char('h')` + CONTROL (crossterm has no 0x08→Backspace mapping) —
    //   map Ctrl+H back to Backspace (its historical byte value).
    // - Real Backspace with stray chords (Alt+Backspace) still deletes.
    let code = if key
        .modifiers
        .intersects(Mods::CONTROL | Mods::ALT | Mods::SUPER)
    {
        match (key.modifiers, key.code) {
            (Mods::CONTROL, K::Char('c')) => return Action::Quit,
            (Mods::CONTROL, K::Char('h')) => K::Backspace,
            (_, K::Backspace) => K::Backspace,
            _ => return Action::None,
        }
    } else {
        key.code
    };
    // Password prompt swallows everything but typing/backspace/submit/cancel.
    if view.password.is_some() {
        return match code {
            K::Char(c) => {
                if let Some(p) = view.password.as_mut() {
                    p.buffer.push(c);
                }
                Action::None
            }
            K::Backspace | K::Delete => {
                if let Some(p) = view.password.as_mut() {
                    p.buffer.pop();
                }
                Action::None
            }            K::Enter => match view.password.take() {
                Some(p) => Action::ServiceSudo {
                    provider: p.provider,
                    verb: p.verb,
                    password: p.buffer,
                },
                None => Action::None,
            },
            K::Esc => {
                view.password = None;
                Action::None
            }
            _ => Action::None,
        };
    }
    // Hub's own search box (`\`): swallows keys like the other modals.
    if view.hub_searching {
        return match code {
            K::Enter => {
                view.hub_searching = false;
                view.hub_search = view.hub_input.clone();
                view.hub_selected = 0;
                view.hub_window = 0;
                view.hub_page = None;
                view.hub_tag_selected = 0;
                view.hub_side = HubSide::List;
                view.hub_loading = true;
                Action::HubSearch
            }
            K::Esc => {
                view.hub_searching = false;
                view.hub_input = view.hub_search.clone();
                Action::None
            }
            // Some terminals send Backspace as the Delete sequence (CSI 3~);
            // in a single-line append-only input they are interchangeable.
            K::Backspace | K::Delete => {
                view.hub_input.pop();
                Action::None
            }
            K::Char(c) => {
                view.hub_input.push(c);
                Action::None
            }
            _ => Action::None,
        };
    }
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
            K::Backspace | K::Delete => {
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
    let servers_focus = view.focus == Focus::Tabs && view.tab == 3;
    let hub_focus = view.focus == Focus::Tabs && view.tab == 5;
    let _hub_len = render::display_hub(&view).len();

    match code {
        K::Char('q') | K::Esc => Action::Quit,
        K::Char('j') | K::Down => {
            if inventory_focus {
                view.inv_selected += 1;
            } else if servers_focus {
                view.srv_selected += 1;
                let n = snap.map(|s| s.providers.len()).unwrap_or(0);
                view.srv_selected = view.srv_selected.min(n.saturating_sub(1));
            } else if hub_focus && view.hub_mode == HubMode::Suggest {
                // For-You list: move the selection with edge-scrolling.
                let vis = hub_visible_rows().max(1);
                let len = view
                    .hub_suggest
                    .as_ref()
                    .map(|r| r.items.len())
                    .unwrap_or(0);
                let new = (view.sug_selected as i64 + 1).clamp(0, len.saturating_sub(1) as i64)
                    as usize;
                if new >= view.sug_window + vis {
                    view.sug_window = new + 1 - vis;
                }
                if new < view.sug_window {
                    view.sug_window = new;
                }
                view.sug_selected = new;
            } else if hub_focus && view.hub_side == HubSide::Tags {
                if let Some((_, page)) = &view.hub_page {
                    view.hub_tag_selected =
                        (view.hub_tag_selected + 1).min(page.tags.len().saturating_sub(1));
                }
            } else if hub_focus {
                hub_move_selection(&mut view, 1);
                if let Some(action) = hub_maybe_fetch_tags(&view) {
                    return action;
                }
            } else {
                view.selected += 1;
            }
            if !servers_focus {
                clamp_selection(&mut view, list.len(), inventory.len(), inventory_focus);
            }
            Action::None
        }
        K::Char('k') | K::Up => {
            if inventory_focus {
                view.inv_selected = view.inv_selected.saturating_sub(1);
            } else if servers_focus {
                view.srv_selected = view.srv_selected.saturating_sub(1);
            } else if hub_focus && view.hub_mode == HubMode::Suggest {
                let _len = view
                    .hub_suggest
                    .as_ref()
                    .map(|r| r.items.len())
                    .unwrap_or(0);
                let new = view.sug_selected.saturating_sub(1);
                if new < view.sug_window {
                    view.sug_window = new;
                }
                view.sug_selected = new;
            } else if hub_focus && view.hub_side == HubSide::Tags {
                view.hub_tag_selected = view.hub_tag_selected.saturating_sub(1);
            } else if hub_focus {
                hub_move_selection(&mut view, -1);
                if let Some(action) = hub_maybe_fetch_tags(&view) {
                    return action;
                }
            } else {
                view.selected = view.selected.saturating_sub(1);
            }
            Action::None
        }
        // Hub: → focuses the tag/file list, ← returns to the model list.
        K::Right if hub_focus => {
            let has_details = match view.hub_source {
                crate::ops::hub::Source::Ollama => view.hub_page.is_some(),
                crate::ops::hub::Source::HuggingFace => view.hf_files.is_some(),
            };
            if has_details {
                view.hub_side = HubSide::Tags;
            } else {
                view.flash_err("hub: press ⏎ first to fetch tag variants");
            }
            Action::None
        }
        K::Left if hub_focus => {
            view.hub_side = HubSide::List;
            Action::None
        }
        K::Char('[') if hub_focus => {
            view.hub_tag_selected = view.hub_tag_selected.saturating_sub(1);
            Action::None
        }
        K::Char(']') if hub_focus => {
            if let Some((_, page)) = &view.hub_page {
                view.hub_tag_selected =
                    (view.hub_tag_selected + 1).min(page.tags.len().saturating_sub(1));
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
        K::Enter if hub_focus => {
            let Some(name) = hub_selected_name(&view) else {
                view.flash_err("hub: nothing selected");
                return Action::None;
            };
            view.hub_loading = true;
            view.hub_side = HubSide::List;
            Action::HubTags(name)
        }
        // `/` filters only where a filterable list exists — Hub has its own
        // `\` search box instead.
        K::Char('/') => {
            let filterable = matches!(view.focus, Focus::Models) || inventory_focus;
            if filterable {
                view.filtering = true;
            } else if hub_focus {
                view.flash_err("filter: use \\ for the hub search box");
            } else {
                view.flash_err("filter: nothing to filter on this tab");
            }
            Action::None
        }
        K::Char('\\') if hub_focus => {
            view.hub_searching = true;
            view.hub_input = view.hub_search.clone();
            Action::None
        }
        // Hub sub-modes: b browse · f for-you (suggestions) · e re-evaluate.
        K::Char('b') if hub_focus => {
            view.hub_mode = HubMode::Browse;
            Action::None
        }
        // Hub source: o ollama registry · h huggingface (fetch on switch).
        K::Char('o') if hub_focus => {
            view.hub_source = crate::ops::hub::Source::Ollama;
            view.hub_selected = 0;
            view.hub_window = 0;
            view.hub_page = None;
            view.hf_files = None;
            view.hub_tag_selected = 0;
            view.hub_side = HubSide::List;
            view.hub_loading = true;
            Action::HubSearch
        }
        K::Char('h') if hub_focus => {
            view.hub_source = crate::ops::hub::Source::HuggingFace;
            view.hub_selected = 0;
            view.hub_window = 0;
            view.hub_page = None;
            view.hf_files = None;
            view.hub_tag_selected = 0;
            view.hub_side = HubSide::List;
            view.hub_loading = true;
            Action::HubSearch
        }
        K::Char('f') if hub_focus => {
            view.hub_mode = HubMode::Suggest;
            if view.hub_suggest.is_none() && !view.hub_suggest_loading {
                view.hub_suggest_loading = true;
                return Action::HubSuggest;
            }
            Action::None
        }
        K::Char('e') if hub_focus => {
            if view.hub_mode == HubMode::Suggest {
                view.hub_suggest_loading = true;
                view.sug_selected = 0;
                view.sug_window = 0;
                return Action::HubSuggest;
            }
            Action::None
        }
        K::Char('s') if !servers_focus => {
            view.sort = match view.sort {
                render::SortKey::Name => render::SortKey::Vram,
                render::SortKey::Vram => render::SortKey::Tps,
                render::SortKey::Tps => render::SortKey::Name,
            };
            view.selected = 0;
            Action::None
        }
        K::Char(c @ '1'..='6') => {
            view.tab = (c as u8 - b'1') as usize;
            view.focus = Focus::Tabs;
            // Entering the Hub tab triggers the catalog fetch (cached).
            if view.tab == 5 && view.hub_models.is_none() && !view.hub_loading {
                view.hub_loading = true;
                view.hub_window = 0;
                return Action::HubSearch;
            }
            Action::None
        }
        K::Char('r') => {
            if hub_focus {
                view.hub_loading = true;
                Action::HubSearch
            } else {
                Action::Refresh
            }
        }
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
        K::Char('H') => {
            let mut prefs = crate::config::TuiPrefs::load();
            prefs.cycle_hw_interval();
            let ms = prefs.hw_interval_ms;
            HW_MS.store(ms, std::sync::atomic::Ordering::Relaxed);
            view.hw_ms = ms;
            match prefs.save() {
                Ok(()) => view.flash_ok(format!("hardware refresh: {ms} ms (saved)")),
                Err(e) => view.flash_err(format!("hw: {ms} ms (save failed: {e})")),
            }
            Action::None
        }
        K::Char('E') => {
            view.ask(
                Action::Free,
                "Evict ALL loaded models to free VRAM?".to_string(),
                false,
            );
            Action::None
        }
        // [4] Servers management: S start · x stop · R restart. Capital `S`
        // avoids colliding with the global `s` (sort).
        K::Char('S') | K::Char('x') | K::Char('R') if servers_focus => {
            let Some(provider) = snap.and_then(|s| s.providers.get(view.srv_selected)) else {
                view.flash_err("service: no provider row selected");
                return Action::None;
            };
            let pid_str = provider.id.clone();
            let verb = match code {
                K::Char('S') => "start",
                K::Char('x') => "stop",
                _ => "restart",
            };
            match crate::ops::service::unit_for(&provider.id) {
                Some(unit) => {
                    view.ask(
                        Action::Service {
                            provider: pid_str,
                            verb: verb.into(),
                        },
                        format!("{verb} {unit} service?"),
                        verb == "stop" || verb == "restart",
                    );
                    Action::None
                }
                None if provider.id == "llama_cpp" && verb == "stop" => {
                    Action::Service {
                        provider: pid_str,
                        verb: verb.into(),
                    }
                }
                None if provider.id == "llama_cpp" => {
                    view.flash_err(
                        "llama.cpp has no service — start it by loading a model ([1], `l`)",
                    );
                    Action::None
                }
                None => {
                    view.flash_err(format!("no known service unit for `{}`", provider.id));
                    Action::None
                }
            }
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
        K::Char('P') if hub_focus && view.hub_mode == HubMode::Suggest => {
            let target = view
                .hub_suggest
                .as_ref()
                .and_then(|r| r.items.get(view.sug_selected))
                .map(|s| s.model.clone());
            let Some(target) = target else {
                view.flash_err("hub: nothing selected");
                return Action::None;
            };
            view.ask(
                Action::HubPull(target.clone()),
                format!("Pull `{target}` from the ollama registry?"),
                false,
            );
            Action::None
        }
        K::Char('P') if hub_focus => {
            let Some(name) = hub_selected_name(&view) else {
                view.flash_err("hub: nothing selected");
                return Action::None;
            };
            // HF pulls use `hf.co/<repo>:<file>` (ollama's direct-GGUF form).
            let target = if view.hub_source == crate::ops::hub::Source::HuggingFace {
                match &view.hf_files {
                    Some((n, files)) if n == &name => {
                        match files.get(view.hub_tag_selected) {
                            Some(f) => format!("hf.co/{name}:{}", f.tag),
                            None => format!("hf.co/{name}"),
                        }
                    }
                    _ => format!("hf.co/{name}"),
                }
            } else {
                match &view.hub_page {
                    Some((n, page)) if n == &name => {
                        match page.tags.get(view.hub_tag_selected) {
                            Some(t) => format!("{name}:{}", t.tag),
                            None => name,
                        }
                    }
                    _ => name,
                }
            };
            view.ask(
                Action::HubPull(target.clone()),
                format!("Pull `{target}` from the ollama registry?"),
                false,
            );
            Action::None
        }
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

/// Key-event diagnostics: `KESTREL_KEY_DEBUG=1 kestrel top` appends every
/// key event to `<state dir>/keys.log` — used to identify terminal-specific
/// encodings (e.g. a Backspace that arrives as a Delete/CSI sequence).
fn log_key_event(key: &ratatui::crossterm::event::KeyEvent) {
    if std::env::var_os("KESTREL_KEY_DEBUG").is_none() {
        return;
    }
    crate::ops::logs::log_event(
        "key",
        &format!("{:?} code={:?} mods={:?}", key.kind, key.code, key.modifiers),
    );
}

/// Name of the currently selected Hub entry (None when the list is empty).
fn hub_selected_name(view: &ViewState) -> Option<String> {
    render::display_hub(view)
        .get(view.hub_selected)
        .map(|e| e.name.clone())
}

/// After a hub-list selection change: fetch the model's tags unless they're
/// already loaded for it — so a click (or j/k) populates the details pane
/// without an extra ⏎.
fn hub_maybe_fetch_tags(view: &ViewState) -> Option<Action> {
    let name = hub_selected_name(view)?;
    let need_fetch = match view.hub_source {
        crate::ops::hub::Source::Ollama => view
            .hub_page
            .as_ref()
            .map(|(n, _)| n != &name)
            .unwrap_or(true),
        crate::ops::hub::Source::HuggingFace => view
            .hf_files
            .as_ref()
            .map(|(n, _)| n != &name)
            .unwrap_or(true),
    };
    need_fetch.then(|| Action::HubTags(name))
}

/// Visible row count of the Hub list (1 short on the first frame).
fn hub_visible_rows() -> usize {
    render::geometry()
        .hub
        .map(|r| r.h.saturating_sub(1) as usize)
        .filter(|v| *v > 0)
        .unwrap_or(10)
}

/// j/k on the Hub list: move the highlight; scroll the window only when the
/// highlight would leave it.
fn hub_move_selection(view: &mut ViewState, delta: i64) {
    let len = render::display_hub(view).len();
    if len == 0 {
        return;
    }
    let vis = hub_visible_rows().max(1);
    let new = (view.hub_selected as i64 + delta)
        .clamp(0, len.saturating_sub(1) as i64) as usize;
    if new >= view.hub_window + vis {
        view.hub_window = new + 1 - vis;
    }
    if new < view.hub_window {
        view.hub_window = new;
    }
    view.hub_selected = new;
}

/// Wheel on the For-You list: scroll the content, highlight holds its
/// screen position (same semantics as the browse list).
fn sug_scroll(view: &mut ViewState, delta: i64) {
    let len = view
        .hub_suggest
        .as_ref()
        .map(|r| r.items.len())
        .unwrap_or(0);
    if len == 0 {
        return;
    }
    let vis = hub_visible_rows().max(1);
    let max_window = len.saturating_sub(vis);
    view.sug_window = (view.sug_window as i64 + delta).clamp(0, max_window as i64) as usize;
    if view.sug_selected < view.sug_window {
        view.sug_selected = view.sug_window;
    }
    if view.sug_selected >= view.sug_window + vis {
        view.sug_selected = view.sug_window + vis - 1;
    }
}

/// Wheel on the Hub list: scroll the CONTENT; the highlight keeps its screen
/// position (like a web page with a sticky cursor) — it only moves when it
/// would fall out of view. This kills the old asymmetry where scrolling up
/// left the indicator pinned at the bottom edge.
fn hub_scroll(view: &mut ViewState, delta: i64) {
    let len = render::display_hub(view).len();
    if len == 0 {
        return;
    }
    let vis = hub_visible_rows().max(1);
    let max_window = len.saturating_sub(vis);
    let new_window = (view.hub_window as i64 + delta).clamp(0, max_window as i64) as usize;
    view.hub_window = new_window;
    // Drag the highlight only if it fell out of the visible window.
    if view.hub_selected < view.hub_window {
        view.hub_selected = view.hub_window;
    }
    if view.hub_selected >= view.hub_window + vis {
        view.hub_selected = view.hub_window + vis - 1;
    }
}

/// Mouse handling: left click selects (row/tab), wheel scrolls the list under
/// the cursor. Modals are keyboard-only — the mouse is swallowed there.
fn handle_mouse(
    view: &Shared<ViewState>,
    data: &Shared<Option<Snapshot>>,
    x: u16,
    y: u16,
    kind: MouseEventKind,
) -> Action {
    if let MouseEventKind::Down(MouseButton::Left) = kind {
        // Hub title controls ([b]/[f]/e/[o]/[h]) map to their key
        // equivalents — checked before any lock is taken.
        let geo = render::geometry();
        if y == geo.hub_title_y {
            for (x0, x1, c) in &geo.hub_title {
                if x >= *x0 && x <= *x1 {
                    return handle_key(
                        view,
                        data,
                        ratatui::crossterm::event::KeyEvent::new(
                            ratatui::crossterm::event::KeyCode::Char(*c),
                            ratatui::crossterm::event::KeyModifiers::empty(),
                        ),
                    );
                }
            }
        }
    }
    let mut view = view_arc_lock(view);
    if view.confirm.is_some() || view.password.is_some() {
        return Action::None; // modals are keyboard-only
    }
    // A click dismisses the / filter or the hub search box, then the click
    // itself is processed normally (select the row you clicked, etc.).
    if matches!(kind, MouseEventKind::Down(MouseButton::Left))
        && (view.filtering || view.hub_searching)
    {
        view.filtering = false;
        view.hub_searching = false;
    }
    let geo = render::geometry();
    let scroll = matches!(kind, MouseEventKind::ScrollUp | MouseEventKind::ScrollDown);
    let delta: i64 = match kind {
        MouseEventKind::ScrollUp => -1,
        MouseEventKind::ScrollDown => 1,
        _ => 0,
    };

    // Tab titles: click switches tabs (top border row of the tabs zone).
    if !scroll && y == geo.tabs_y {
        for (i, (x0, x1)) in geo.tabs.iter().enumerate() {
            if x >= *x0 && x <= *x1 {
                view.tab = i;
                view.focus = Focus::Tabs;
                if i == 5 && view.hub_models.is_none() && !view.hub_loading {
                    view.hub_loading = true;
                    return Action::HubSearch;
                }
                return Action::None;
            }
        }
        return Action::None;
    }

    let in_rect = |r: &render::PaneRect| {
        x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h
    };
    let clicked_row = |r: &render::PaneRect| -> Option<usize> {
        if in_rect(r) && y > r.y {
            Some((y - r.y - 1 + r.offset as u16) as usize)
        } else {
            None
        }
    };
    let scrolled_row = |_r: &render::PaneRect, current: usize, max: usize| -> usize {
        let new = current as i64 + delta;
        new.clamp(0, max.saturating_sub(1) as i64) as usize
    };

    // Hub tag lines live in the details pane (right column).
    if view.focus == Focus::Tabs && view.tab == 5 {
        if let Some((tx, ty, count)) = geo.hub_tags {
            if x >= tx && y >= ty && (y - ty) < count {
                if !scroll {
                    view.hub_tag_selected = (y - ty) as usize;
                    view.hub_side = HubSide::Tags;
                }
                return Action::None;
            }
        }
        if let Some(r) = &geo.hub {
            if in_rect(r) {
                view.focus = Focus::Tabs;
                view.tab = 5;
                if scroll {
                    if view.hub_mode == HubMode::Suggest {
                        sug_scroll(&mut view, delta);
                    } else {
                        hub_scroll(&mut view, delta);
                        return hub_maybe_fetch_tags(&view).unwrap_or(Action::None);
                    }
                    return Action::None;
                }
                if let Some(idx) = clicked_row(r) {
                    if view.hub_mode == HubMode::Suggest {
                        // For-You: clicks move the suggestion selection.
                        if idx < view
                            .hub_suggest
                            .as_ref()
                            .map(|rep| rep.items.len())
                            .unwrap_or(0)
                        {
                            view.sug_selected = idx;
                            view.hub_side = HubSide::List;
                        }
                        return Action::None;
                    }
                    // geometry offset == hub_window: clicked_row already
                    // yields the absolute entry index.
                    if idx < render::display_hub(&view).len() {
                        view.hub_selected = idx;
                        view.hub_side = HubSide::List;
                        return hub_maybe_fetch_tags(&view).unwrap_or(Action::None);
                    }
                }
                return Action::None;
            }
        }
        return Action::None;
    }

    if let Some(r) = &geo.models {
        if in_rect(r) {
            view.focus = Focus::Models;
            if scroll {
                let len = data
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map(|s| render::display_list(s, &view).len())
                    .unwrap_or(0);
                view.selected = scrolled_row(r, view.selected, len);
            } else if let Some(idx) = clicked_row(r) {
                view.selected = idx;
            }
            return Action::None;
        }
    }
    if let Some(r) = &geo.inventory {
        if in_rect(r) && view.tab == 0 {
            view.focus = Focus::Tabs;
            view.tab = 0;
            if scroll {
                let len = data
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map(|s| render::display_inventory(s, &view).len())
                    .unwrap_or(0);
                view.inv_selected = scrolled_row(r, view.inv_selected, len);
            } else if let Some(idx) = clicked_row(r) {
                view.inv_selected = idx;
            }
            return Action::None;
        }
    }
    if let Some(r) = &geo.storage {
        if in_rect(r) && view.tab == 1 {
            view.focus = Focus::Tabs;
            view.tab = 1;
            if scroll {
                let len = data
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map(|s| render::display_inventory(s, &view).len())
                    .unwrap_or(0);
                view.inv_selected = scrolled_row(r, view.inv_selected, len);
            } else if let Some(idx) = clicked_row(r) {
                view.inv_selected = idx;
            }
            return Action::None;
        }
    }
    if let Some(r) = &geo.servers {
        if in_rect(r) {
            view.focus = Focus::Tabs;
            view.tab = 3;
            let len = data
                .lock()
                .unwrap()
                .as_ref()
                .map(|s| s.providers.len())
                .unwrap_or(0);
            if scroll {
                view.srv_selected = scrolled_row(r, view.srv_selected, len);
            } else if let Some(idx) = clicked_row(r) {
                view.srv_selected = idx.min(len.saturating_sub(1));
            }
            return Action::None;
        }
    }
    Action::None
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
