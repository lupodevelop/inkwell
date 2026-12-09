//! The speculative route prediction, moved off the decode thread.
//!
//! **What was on the critical path.** At every sparse layer's entry the
//! forward pass ran a full router matvec on the layer-entry residual
//! (`[num_experts + shared, hidden]` `f32`, sequential per row) and then
//! resolved and queued the predicted experts' slices — a `stat` per slice —
//! before it dispatched a single byte of that layer's attention. Per-token
//! attribution put those two stages at 41 ms of a 610 ms token, all of it
//! CPU, all of it in front of the work it was supposed to overlap with.
//!
//! **Why it may be moved at all.** The prediction has no output-quality
//! constraint. It never routes anything: the real route is computed later,
//! from the post-attention residual, by [`crate::routing::route_normed_with`], and
//! every expert it names is served by the demand path whether it was
//! predicted or not. The prediction only decides which disk reads start
//! early. So it can be late, it can be dropped, it can be wrong — none of
//! those is a correctness question, they are all just bandwidth. That is not
//! true of the router itself, which is why only this side moves.
//!
//! **The shape.** One thread, one bounded FIFO queue. The decode thread
//! copies the 16 KB layer-entry row into the queue and returns; the worker
//! runs the same [`crate::predict_route_params`] and the same
//! [`crate::speculative_expert_keys`] against the same
//! [`ExpertPrefetcher`], so the requests it issues are the requests the
//! inline path issued.
//!
//! **Two rounds per layer.** Layer `L` submits two: the *early* round, its
//! own route from its entry residual, and the *lookahead* round, layer `L+1`'s
//! route from `L`'s post-attention residual (75.8% recall against the early
//! round's 83%, but a window of `L`'s routed reads plus `L`'s FFN plus `L+1`'s
//! attention instead of `L`'s attention alone, which M6-M8 shrank to ~0.4 ms).
//! They are the same machinery — same worker, same queue, same reader — and
//! differ only in which layer's [`RouterParams`] they run and which residual
//! they run them on.
//!
//! **Ordering.** A single worker draining a FIFO keeps rounds in submission
//! order, which is what [`ExpertPrefetcher::clear_landing_before`] needs.
//! Each round carries two numbers: the `tag` its reads land under (the round
//! number of the layer that will consume them) and the `clear_before` it
//! clears at (the round number of the layer executing when it was submitted).
//! Both are non-decreasing down the FIFO, so no round can clear a *later*
//! round's landing — which is exactly what a clear-all would do to the
//! lookahead round, and why the clearing had to become round-scoped before a
//! second round could exist. A worker running behind the decode thread cannot
//! clear a round that has not been queued yet either — it is behind, not
//! ahead — so the worst case is a round whose reads land after the layer that
//! wanted them, which a later round's clear drops.
//!
//! **Memory.** The queue holds at most [`QUEUE_DEPTH`] rows of `hidden_dim`
//! `f32` (16 KB each on the real model) and three `Arc`s to the layer's own
//! router tensors — no weights are copied. A submission into a full queue is
//! dropped rather than blocking, which is what keeps both the RAM and the
//! staleness bounded: blocking would put the decode thread back on the
//! critical path, and an unbounded queue would let predictions pile up
//! arbitrarily far behind the layer they describe.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};

use inkwell_core::ResidencyView;
use inkwell_gguf::{ExpertPrefetcher, GgufSplit};

use crate::{InklingConfig, RouterParams};

/// Rounds the queue may hold. Four is one layer's two rounds in flight plus
/// the next layer's two waiting: enough that a worker busy with a
/// `stat`-heavy round does not drop the next layer's predictions, small
/// enough that a worker falling behind stops accumulating stale rows instead
/// of growing. At `hidden_dim` `f32` a row (16 KB on the real model) the
/// whole queue is 64 KB.
const QUEUE_DEPTH: usize = 4;

/// One prediction round: the layer it is *for*, a residual to run that
/// layer's router against, and the weights to run.
///
/// `layer` is the target, not the layer that submitted it — the lookahead
/// round is submitted from layer `L` and describes layer `L+1`.
struct Round {
    layer: usize,
    x: Vec<f32>,
    params: RouterParams,
    /// The landing tag for everything this round fetches: the round number of
    /// the layer that will consume it.
    tag: u64,
    /// The round number of the layer executing when this was submitted.
    /// Everything older than it is spent and is dropped before this round
    /// queues its own reads.
    clear_before: u64,
}

enum Message {
    Predict(Round),
    /// Test/harness support: acknowledged once every round queued before it
    /// has been processed.
    Barrier(SyncSender<()>),
}

/// A background route predictor. Dropping it closes the queue, which ends
/// the worker thread.
pub(crate) struct RoutePredictor {
    queue: SyncSender<Message>,
    submitted: AtomicU64,
    dropped: AtomicU64,
}

impl RoutePredictor {
    /// Starts the worker. [`None`] if the thread cannot be spawned, which is
    /// not fatal anywhere: the caller then simply predicts nothing, and the
    /// demand path reads every expert as it always does.
    pub(crate) fn spawn(
        config: InklingConfig,
        split: Arc<GgufSplit>,
        prefetch: Arc<ExpertPrefetcher>,
        resident: Arc<ResidencyView>,
    ) -> Option<Self> {
        let (queue, rx) = sync_channel::<Message>(QUEUE_DEPTH);
        std::thread::Builder::new()
            .name("inkwell-route-predict".to_string())
            .spawn(move || {
                while let Ok(message) = rx.recv() {
                    match message {
                        Message::Predict(round) => {
                            let ctx = PredictCtx {
                                config: &config,
                                split: &split,
                                prefetch: &prefetch,
                                resident: &resident,
                            };
                            predict_and_queue(
                                &ctx,
                                round.layer,
                                &round.x,
                                &round.params,
                                round.tag,
                                round.clear_before,
                            );
                        }
                        Message::Barrier(ack) => {
                            let _ = ack.send(());
                        }
                    }
                }
            })
            .ok()?;
        Some(Self {
            queue,
            submitted: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
        })
    }

    /// Queues `layer`'s prediction. Never blocks: a full queue means the
    /// worker is behind, and a prediction it would only get to after the
    /// layer had run is worth less than the copy it would cost.
    pub(crate) fn submit(
        &self,
        layer: usize,
        x: &[f32],
        params: RouterParams,
        tag: u64,
        clear_before: u64,
    ) {
        let round = Round {
            layer,
            x: x.to_vec(),
            params,
            tag,
            clear_before,
        };
        match self.queue.try_send(Message::Predict(round)) {
            Ok(()) => {
                self.submitted.fetch_add(1, Ordering::Relaxed);
            }
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Blocks until every round queued so far has been processed.
    ///
    /// Deliberately *not* on the decode path — waiting for the predictor is
    /// exactly what this module exists to stop doing. It is here so a test
    /// or harness can compare the requests this predictor issued against the
    /// ones the inline path issues, without racing it.
    pub(crate) fn wait_idle(&self) {
        let (ack, done) = sync_channel::<()>(1);
        if self.queue.send(Message::Barrier(ack)).is_ok() {
            let _ = done.recv();
        }
    }

    /// `(rounds queued, rounds dropped because the worker was behind)`.
    pub(crate) fn counters(&self) -> (u64, u64) {
        (
            self.submitted.load(Ordering::Relaxed),
            self.dropped.load(Ordering::Relaxed),
        )
    }
}

/// The four things a round is resolved against, all of them the same for
/// every round of a run: the model's config, its tensor index, the reader the
/// reads go to, and the device-cache residency mirror. Grouped so a round's
/// own four values (layer, residual, router weights, round numbers) are what
/// a call site actually reads.
pub(crate) struct PredictCtx<'a> {
    pub(crate) config: &'a InklingConfig,
    pub(crate) split: &'a GgufSplit,
    pub(crate) prefetch: &'a ExpertPrefetcher,
    pub(crate) resident: &'a ResidencyView,
}

/// One round, on the worker thread: predict, then queue the reads the
/// prediction implies. Byte-for-byte the work
/// `InklingWeights::prefetch_routed` does inline, with the device-cache
/// residency read through the [`ResidencyView`] mirror instead of the cache
/// itself (which belongs to the decode thread).
pub(crate) fn predict_and_queue(
    ctx: &PredictCtx<'_>,
    layer: usize,
    x: &[f32],
    params: &RouterParams,
    tag: u64,
    clear_before: u64,
) {
    let PredictCtx {
        config,
        split,
        prefetch,
        resident,
    } = ctx;
    let Some(predicted) = crate::predict_route_params(config, params, x) else {
        return;
    };
    // Whatever is still sitting in the landing area for a layer that has
    // already run was not routed to — a mispredict. Dropped now, so the
    // landing area holds the live rounds' speculation and nothing else,
    // however badly the predictor does. Strictly `clear_before`, not
    // clear-all: with the lookahead round in flight the landing area also
    // holds the *next* layer's reads, which are not spent and whose whole
    // point is to be there before that layer asks. Safe from this thread
    // because rounds are processed in order, so `clear_before` is
    // non-decreasing.
    prefetch.clear_landing_before(clear_before);
    for (name, expert) in
        crate::speculative_expert_keys(layer, &predicted, &|key| resident.contains(key))
    {
        let Some(location) = split.expert_slice_location(&name, expert) else {
            continue;
        };
        prefetch.request_in_round(
            location.shard_index,
            tag,
            [((name, expert), location.offset, location.len)],
        );
    }
}
