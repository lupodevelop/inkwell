//! A single terminal status line, owned by the REPL loop.
//!
//! Every "please wait" moment in the CLI — a model loading, the stretch
//! between submitting a prompt and the first streamed token — paints through
//! this one component instead of each call site rolling its own
//! `print!("\r...")`. There used to be two: North-Mini printed its own
//! `"thinking..."` and Inkling printed its own `"layer i/N"` line, with
//! slightly different look and clearing logic. This is the replacement,
//! model-agnostic.
//!
//! Claude-Code-style, time-driven: a background thread repaints the line
//! every ~100ms regardless of whether the caller has anything new to say, so
//! a slow Inkling prefill (dozens of layer callbacks over ~12s) still reads
//! as alive instead of frozen between them. The main word rotates through a
//! small, deterministic word list every ~2s (`SpinnerKind::words`); the
//! caller's [`Spinner::update`] only ever sets a small "detail" suffix (e.g.
//! Inkling's `"layer 12/49"`), which is a cheap mutex-protected string write,
//! not a repaint — the background thread does all the painting.
//!
//! [`Spinner::finish`] stops and *joins* the background thread before
//! returning, so by the time a call site's first `print!` for a streamed
//! token runs, the painting thread is provably done — no interleaving on the
//! shared sink is possible.

use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const FRAMES: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

/// How often the background thread repaints a tty spinner. Short in tests so
/// the "thread stops and joins on finish" test doesn't sit around for 100ms.
#[cfg(not(test))]
const PAINT_INTERVAL: Duration = Duration::from_millis(100);
#[cfg(test)]
const PAINT_INTERVAL: Duration = Duration::from_millis(20);

/// How long each rotating word stays on screen before the next one.
const WORD_INTERVAL_SECS: u64 = 2;

const GENERATION_WORDS: &[&str] = &[
    "thinking",
    "pondering",
    "routing experts",
    "consulting 256 experts",
    "streaming weights",
    "mixing tokens",
    "warming caches",
    "musing",
];

const LOADING_WORDS: &[&str] = &[
    "loading",
    "mapping shards",
    "indexing tensors",
    "declaring residents",
];

/// Which rotating word list a spinner draws from. `Generation` is the wait
/// between a prompt and the first streamed token; `Loading` is a model boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinnerKind {
    Generation,
    Loading,
}

impl SpinnerKind {
    fn words(self) -> &'static [&'static str] {
        match self {
            SpinnerKind::Generation => GENERATION_WORDS,
            SpinnerKind::Loading => LOADING_WORDS,
        }
    }
}

/// Picks the word for a given elapsed time, deterministically (no RNG in
/// std): `index = elapsed_secs / WORD_INTERVAL_SECS % words.len()`. A free
/// function so the rotation can be unit-tested without a real clock or a
/// background thread.
fn word_for<'a>(elapsed_secs: u64, words: &'a [&'a str]) -> &'a str {
    words[(elapsed_secs / WORD_INTERVAL_SECS) as usize % words.len()]
}

/// The bounded amount of state a repaint needs, shared between the owning
/// `Spinner` and its background thread via `Arc`.
struct SharedState {
    stop: AtomicBool,
    detail: Mutex<String>,
    started: Instant,
    last_width: AtomicUsize,
    kind: SpinnerKind,
}

impl SharedState {
    /// Paints one frame to `sink`. The single place that decides what a
    /// frame looks like — called from the background thread on its 100ms
    /// tick, from `Spinner::start`'s first synchronous frame, and directly
    /// from tests via `Spinner::paint_once`.
    fn paint<W: Write>(&self, sink: &Mutex<W>) {
        let elapsed_duration = self.started.elapsed();
        let elapsed = elapsed_duration.as_secs_f64();
        let tick = (elapsed_duration.as_millis() / 100) as usize;
        let frame = FRAMES[tick % FRAMES.len()];
        let word = word_for(elapsed_duration.as_secs(), self.kind.words());
        let detail = self.detail.lock().expect("detail mutex poisoned").clone();
        let line = if detail.is_empty() {
            format!("{frame} {word}… · {elapsed:.0}s")
        } else {
            format!("{frame} {word}… {detail} · {elapsed:.0}s")
        };
        let prev_width = self.last_width.swap(line.len(), Ordering::Relaxed);
        let pad = prev_width.saturating_sub(line.len());
        if let Ok(mut sink) = sink.lock() {
            let _ = write!(sink, "\r{line}{}", " ".repeat(pad));
            let _ = sink.flush();
        }
    }

    /// Blanks out the last painted line and returns the cursor to its start.
    fn clear<W: Write>(&self, sink: &Mutex<W>) {
        let width = self.last_width.load(Ordering::Relaxed);
        if let Ok(mut sink) = sink.lock() {
            let _ = write!(sink, "\r{}\r", " ".repeat(width));
            let _ = sink.flush();
        }
    }
}

/// One status line. `W` is the sink it paints to — real code uses
/// [`std::io::Stdout`], tests use a `Vec<u8>` to inspect exactly what was
/// written. Shared via `Arc<Mutex<_>>` because the background thread (tty
/// only) paints to it too.
pub struct Spinner<W: Write + Send + 'static> {
    sink: Arc<Mutex<W>>,
    state: Arc<SharedState>,
    thread: Option<JoinHandle<()>>,
    tty: bool,
    /// The non-tty single-line label; unused once past `start` in tty mode.
    label: String,
    finished: bool,
}

impl<W: Write + Send + 'static> Spinner<W> {
    /// Starts the spinner. On a tty this paints the first frame synchronously
    /// and spawns a background thread that repaints every ~100ms until
    /// [`Spinner::finish`]. On a non-tty sink it prints `label` once and
    /// spawns nothing, unchanged from the old static behavior.
    pub fn start(sink: W, tty: bool, kind: SpinnerKind, label: impl Into<String>) -> Self {
        let label = label.into();
        let sink = Arc::new(Mutex::new(sink));
        let state = Arc::new(SharedState {
            stop: AtomicBool::new(false),
            detail: Mutex::new(String::new()),
            started: Instant::now(),
            last_width: AtomicUsize::new(0),
            kind,
        });

        let mut spinner = Self {
            sink,
            state,
            thread: None,
            tty,
            label,
            finished: false,
        };

        if spinner.tty {
            spinner.paint_once();
            let state = Arc::clone(&spinner.state);
            let sink = Arc::clone(&spinner.sink);
            spinner.thread = Some(thread::spawn(move || {
                while !state.stop.load(Ordering::Relaxed) {
                    thread::sleep(PAINT_INTERVAL);
                    if state.stop.load(Ordering::Relaxed) {
                        break;
                    }
                    state.paint(&sink);
                }
            }));
        } else if let Ok(mut sink) = spinner.sink.lock() {
            let _ = writeln!(sink, "{}...", spinner.label);
        }

        spinner
    }

    /// Paints exactly one frame with the current elapsed time and detail.
    /// Exposed so tests can drive the state machine synchronously instead of
    /// racing the background thread.
    fn paint_once(&self) {
        self.state.paint(&self.sink);
    }

    /// Stores `detail` (e.g. Inkling's `"layer 12/49"`) for the next
    /// repaint. Cheap — a mutex-protected string write, no I/O. A no-op after
    /// [`Spinner::finish`].
    pub fn update(&mut self, detail: &str) {
        if self.finished {
            return;
        }
        if let Ok(mut current) = self.state.detail.lock() {
            current.clear();
            current.push_str(detail);
        }
    }

    /// Stops the background thread, *joins* it (so no repaint can race
    /// whatever the caller prints next), and clears the line (tty) — a no-op
    /// on non-tty, where the single label line printed by `start` simply
    /// stays. Idempotent — a second call does nothing.
    pub fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        self.state.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        if self.tty {
            self.state.clear(&self.sink);
        }
    }
}

/// Convenience for tests and any caller that wants the raw bytes written so
/// far without racing a live background thread (call after `finish`, or on a
/// non-tty spinner which never spawns one).
#[cfg(test)]
impl<W: Write + Send + 'static> Spinner<W> {
    fn sink_snapshot<T>(&self, read: impl FnOnce(&W) -> T) -> T {
        let sink = self.sink.lock().expect("sink mutex poisoned");
        read(&sink)
    }
}

#[cfg(test)]
mod tests {
    use super::{PAINT_INTERVAL, Spinner, SpinnerKind, word_for};
    use std::thread;

    fn text(bytes: &[u8]) -> String {
        String::from_utf8(bytes.to_vec()).expect("spinner only ever writes ASCII/UTF-8 text")
    }

    #[test]
    fn tty_start_paints_first_frame() {
        let sink: Vec<u8> = Vec::new();
        let spinner = Spinner::start(sink, true, SpinnerKind::Generation, "thinking");
        let out = spinner.sink_snapshot(|s| text(s));
        assert!(out.starts_with("\r⠋ thinking…"), "{out:?}");
        spinner_join(spinner);
    }

    #[test]
    fn tty_update_sets_detail_for_the_next_repaint() {
        let sink: Vec<u8> = Vec::new();
        let mut spinner = Spinner::start(sink, true, SpinnerKind::Loading, "loading northmini");
        spinner.update("layer 3/49");
        spinner.paint_once();
        let out = spinner.sink_snapshot(|s| text(s));
        assert!(out.contains("loading… layer 3/49"), "{out:?}");
        spinner_join(spinner);
    }

    #[test]
    fn tty_shorter_repaint_erases_the_longer_line_before_it() {
        let sink: Vec<u8> = Vec::new();
        let mut spinner = Spinner::start(sink, true, SpinnerKind::Generation, "thinking");
        spinner.update("a very long detail string that will shrink next");
        spinner.paint_once();
        let long_width = spinner
            .state
            .last_width
            .load(std::sync::atomic::Ordering::Relaxed);
        spinner.update("x");
        spinner.paint_once();
        let out = spinner.sink_snapshot(|s| text(s));
        let last_line = out.rsplit('\r').next().unwrap();
        // Enough trailing padding survived to blank out the previous frame.
        assert!(last_line.trim_end().len() < long_width);
        assert!(last_line.len() >= long_width);
        spinner_join(spinner);
    }

    #[test]
    fn tty_finish_clears_the_line() {
        let sink: Vec<u8> = Vec::new();
        let mut spinner = Spinner::start(sink, true, SpinnerKind::Generation, "thinking");
        spinner.update("layer 1/1");
        spinner.paint_once();
        let width_before = spinner
            .state
            .last_width
            .load(std::sync::atomic::Ordering::Relaxed);
        spinner.finish();
        let out = spinner.sink_snapshot(|s| text(s));
        let cleared = out.rsplit('\r').nth(1).unwrap(); // the segment finish() wrote
        assert_eq!(cleared.len(), width_before);
        assert!(cleared.chars().all(|c| c == ' '));
        assert!(out.ends_with('\r'));
    }

    #[test]
    fn finish_is_idempotent() {
        let sink: Vec<u8> = Vec::new();
        let mut spinner = Spinner::start(sink, true, SpinnerKind::Generation, "thinking");
        spinner.finish();
        let after_first = spinner.sink_snapshot(Clone::clone);
        spinner.finish();
        let after_second = spinner.sink_snapshot(Clone::clone);
        assert_eq!(
            after_first, after_second,
            "a second finish must write nothing more"
        );
    }

    #[test]
    fn update_after_finish_is_a_noop() {
        let sink: Vec<u8> = Vec::new();
        let mut spinner = Spinner::start(sink, true, SpinnerKind::Generation, "thinking");
        spinner.finish();
        let after_finish = spinner.sink_snapshot(Clone::clone);
        spinner.update("layer 5/9");
        let after_update = spinner.sink_snapshot(Clone::clone);
        assert_eq!(after_finish, after_update, "no repaint after finish");
    }

    #[test]
    fn non_tty_prints_the_label_once_and_never_repaints() {
        let sink: Vec<u8> = Vec::new();
        let mut spinner = Spinner::start(sink, false, SpinnerKind::Loading, "loading inkling");
        spinner.update("layer 1/49");
        spinner.update("layer 2/49");
        let out = spinner.sink_snapshot(|s| text(s));
        assert_eq!(out, "loading inkling...\n");
    }

    #[test]
    fn non_tty_finish_writes_nothing() {
        let sink: Vec<u8> = Vec::new();
        let mut spinner = Spinner::start(sink, false, SpinnerKind::Generation, "thinking");
        let before = spinner.sink_snapshot(Clone::clone);
        spinner.finish();
        let after = spinner.sink_snapshot(Clone::clone);
        assert_eq!(before, after);
    }

    #[test]
    fn non_tty_spawns_no_background_thread() {
        let sink: Vec<u8> = Vec::new();
        let spinner = Spinner::start(sink, false, SpinnerKind::Generation, "thinking");
        assert!(spinner.thread.is_none());
    }

    #[test]
    fn words_rotate_deterministically_with_elapsed_time() {
        let words = SpinnerKind::Generation.words();
        assert_eq!(word_for(0, words), "thinking");
        assert_eq!(word_for(1, words), "thinking");
        assert_eq!(word_for(2, words), "pondering");
        assert_eq!(word_for(3, words), "pondering");
        assert_eq!(word_for(4, words), "routing experts");
        // Wraps around after the list is exhausted.
        let wrapped = 2 * words.len() as u64;
        assert_eq!(word_for(wrapped, words), word_for(0, words));
    }

    #[test]
    fn loading_and_generation_word_lists_are_distinct() {
        assert_ne!(
            SpinnerKind::Loading.words(),
            SpinnerKind::Generation.words()
        );
        assert!(SpinnerKind::Loading.words().contains(&"loading"));
        assert!(SpinnerKind::Generation.words().contains(&"thinking"));
    }

    #[test]
    fn background_thread_stops_and_joins_on_finish_no_output_after() {
        let sink: Vec<u8> = Vec::new();
        let mut spinner = Spinner::start(sink, true, SpinnerKind::Generation, "thinking");
        // Let the background thread paint at least once on its own tick.
        thread::sleep(PAINT_INTERVAL * 3);
        spinner.finish();
        assert!(
            spinner.thread.is_none(),
            "finish must take the joined handle"
        );
        let after_finish = spinner.sink_snapshot(Clone::clone);
        // If the thread were still running, waiting past another tick would
        // pick up more painted output; it must not.
        thread::sleep(PAINT_INTERVAL * 3);
        let after_wait = spinner.sink_snapshot(Clone::clone);
        assert_eq!(
            after_finish, after_wait,
            "no output after finish joins the thread"
        );
    }

    /// `finish()` without assertions, just to stop the background thread so
    /// tests that don't care about the clear sequence don't leak it.
    fn spinner_join<W: std::io::Write + Send + 'static>(mut spinner: Spinner<W>) {
        spinner.finish();
    }
}
