//! Per-layer graph for one resident row. Input and scale uploads, the final
//! merge and its synchronous readback stay on the caller's stream.
use super::super::{dense::Dense, q8};
use super::{stage_input, Buffers, Experts, Routes, SharedBranch};
use candle::cuda::cudarc::driver::{sys, CudaGraph, CudaSlice, CudaStream};
use candle::quantized::{QMatMul, QTensor};
use candle::{bail, Error, Result, Tensor};
use std::sync::Arc;
use std::thread::{self, ThreadId};
use std::time::Instant;

// CUDA requires external serialization even for read-only graph APIs. Only
// the layer's locked Row owns the graph. Launch is also thread-affine, since
// Candle uses CU_STREAM_PER_THREAD. Destruction has exclusive ownership.
struct Executable(CudaGraph);
// SAFETY: no shared access, cloning or exposed handle. See above.
unsafe impl Send for Executable {}

struct Capture<'a>(Option<&'a Arc<CudaStream>>);

impl Drop for Capture<'_> {
    fn drop(&mut self) {
        // Even a failed or unwinding submission must leave capture mode.
        if let Some(stream) = self.0 {
            let _ = stream.end_capture(sys::CUgraphInstantiate_flags(0));
        }
    }
}

fn capture(stream: &Arc<CudaStream>, submit: impl FnOnce() -> Result<()>) -> Result<Executable> {
    stream
        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .map_err(Error::wrap)?;
    let mut active = Capture(Some(stream));
    submit()?;
    active.0 = None;
    let graph = stream
        .end_capture(sys::CUgraphInstantiate_flags(0))
        .map_err(Error::wrap)?
        .ok_or_else(|| Error::msg("qwen4 CUDA: empty expert graph"))?;
    Ok(Executable(graph))
}

// The routed matrices are immutable fields of the owning Experts. Retain
// the other allocations too, so address reuse cannot impersonate a binding.
struct Binding {
    thread: ThreadId,
    stream: Arc<CudaStream>,
    k: usize,
    router: Arc<CudaSlice<u8>>,
    weights: [Arc<QTensor>; 3],
}

impl Binding {
    fn check(
        &self,
        stream: &Arc<CudaStream>,
        router: &Dense,
        k: usize,
        shared: &SharedBranch<'_>,
    ) -> Result<()> {
        if self.thread != thread::current().id()
            || !Arc::ptr_eq(&self.stream, stream)
            || self.k != k
            || !Arc::ptr_eq(&self.router, &router.data)
            || !self
                .weights
                .iter()
                .zip(shared.weights)
                .all(|(w, m)| matches!(m, QMatMul::QTensor(q) if Arc::ptr_eq(w,q)))
        {
            bail!("qwen4 CUDA: expert graph binding changed")
        }
        Ok(())
    }
}

// Buffers are private to one fixed shape. Prefill cannot resize them. Each
// launch overwrites every live element, including the routed status word.
// No session, KV, host pointer or scale is embedded in the executable.
#[derive(Default)]
pub(super) struct Row {
    executable: Option<Executable>,
    binding: Option<Binding>,
    input: Option<CudaSlice<f32>>,
    pub(super) routed: Buffers,
    shared: q8::Buffers,
    session: u64,
    failed: bool,
}

impl Row {
    pub(super) fn run(
        &mut self,
        experts: &Experts,
        router: &Dense,
        k: usize,
        xs: &Tensor,
        branch: &SharedBranch<'_>,
        #[cfg(test)] observe: Option<super::ObserveRoute<'_>>,
    ) -> Result<Vec<f32>> {
        let session = experts
            .gpu
            .graph_session
            .load(std::sync::atomic::Ordering::Relaxed);
        if self.session != session {
            *self = Self {
                session,
                ..Self::default()
            };
        }
        if self.failed {
            bail!("qwen4 CUDA: failed expert graph cannot be reused")
        }
        self.failed = true;
        let gpu = &experts.gpu;
        let dev = gpu.device.as_cuda_device()?;
        let stream = dev.cuda_stream();
        if stream.cu_stream().is_null() || stream.context().is_in_multi_stream_mode() {
            bail!("qwen4 CUDA: expert graph requires a single non-legacy stream")
        }
        if let Some(binding) = &self.binding {
            binding.check(&stream, router, k, branch)?;
        }
        let x = stage_input(&mut self.input, dev, xs)?;
        let prime = self.binding.is_none();
        let replay = self.executable.is_some();
        let mut setup_us = 0;
        if !replay {
            let mut submit = || {
                experts.enqueue(
                    dev,
                    &x,
                    Routes::Device(router, k),
                    None,
                    1,
                    k,
                    &mut self.routed,
                )?;
                gpu.enqueue_shared(branch.weights, xs, &x, &mut self.shared)
            };
            if prime {
                // Warm functions and grow all scratch before beginning capture.
                submit()?;
                let [QMatMul::QTensor(a), QMatMul::QTensor(b), QMatMul::QTensor(c)] =
                    branch.weights
                else {
                    bail!("qwen4 CUDA: expert graph requires packed weights")
                };
                self.binding = Some(Binding {
                    thread: thread::current().id(),
                    stream: stream.clone(),
                    k,
                    router: router.data.clone(),
                    weights: [a.clone(), b.clone(), c.clone()],
                });
            } else {
                let start = Instant::now();
                self.executable = Some(capture(&stream, submit)?);
                setup_us = u64::try_from(start.elapsed().as_micros())?;
            }
        }
        if let Some(graph) = &self.executable {
            graph.0.launch().map_err(Error::wrap)?;
        }
        let values = experts.readback(
            xs,
            &x,
            &self.routed,
            Some(branch),
            Some(&mut self.shared),
            k,
            #[cfg(test)]
            observe,
        )?;
        let mut stats = gpu
            .graph_stats
            .as_ref()
            .ok_or_else(|| Error::msg("qwen4 CUDA: graph disabled"))?
            .lock()
            .map_err(|_| Error::msg("qwen4 CUDA: poisoned graph counters"))?;
        stats.primers += u64::from(prime);
        stats.captures += u64::from(!prime && !replay);
        stats.launches += u64::from(!prime);
        stats.replays += u64::from(replay);
        stats.setup_us += setup_us;
        self.failed = false;
        Ok(values)
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires a CUDA device"]
fn aborted_graph_capture_restores_stream() -> Result<()> {
    let device = candle::Device::new_cuda(0)?;
    let dev = device.as_cuda_device()?;
    let stream = dev.cuda_stream();
    let mut flag = dev.clone_htod(&[17u32])?;
    let result = capture(&stream, || {
        stream.memset_zeros(&mut flag).map_err(Error::wrap)?;
        bail!("deliberate abort")
    });
    assert!(matches!(result, Err(ref e) if e.to_string().contains("deliberate abort")));
    assert_eq!(
        stream.capture_status().map_err(Error::wrap)?,
        sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
    );
    assert_eq!(dev.clone_dtoh(&flag)?, [17]);
    Ok(())
}
