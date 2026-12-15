//! One authenticated model per process. Compare every short row to pinned
//! ggml, then stream long rows into a compact digest without retaining logits.
use super::*;
use sha2::{Digest, Sha256};

#[test]
#[ignore = "requires the frozen 480+32 CPU log, authenticated split and 5 GiB Windows Job"]
fn routed_expert_reuse() -> Result<()> {
    use crate::models::qwen4::gguf_moe::profile::capture;
    use std::time::Instant;

    let mode = std::env::var("QWEN4_PROFILE").map_err(Error::wrap)?;
    let pin = match mode.as_str() {
        "q4" => "78c7f5a7c28ca59a53908fbabdfccde4d239edf0aef101e6d274a434d3667f8c",
        "gsq" => "913775b920e9e6a219d931a0f5ae91ecb75edcd5661673dd8bcb45bc5b4842b6",
        _ => bail!("expected gsq or q4"),
    };
    assert_eq!(std::env::var("QWEN4_DEVICE").as_deref(), Ok("cpu"));
    assert_eq!(rayon::current_num_threads(), 8);
    let log = local_path("QWEN4_FROZEN_CAPTURE")?;
    assert!(fs::metadata(&log)?.len() <= 1 << 20);
    let raw = fs::read(log)?;
    assert_eq!(format!("{:x}", Sha256::digest(&raw)), pin);
    let frozen: serde_json::Value =
        serde_json::from_slice(raw.split(|&b| b == b'\n').next().unwrap()).map_err(Error::wrap)?;
    let prompt: Vec<u32> =
        serde_json::from_value(frozen["prompt_token_ids"].clone()).map_err(Error::wrap)?;
    assert_eq!(prompt.len(), 480);
    let assets = local_path("QWEN4_ASSETS")?;
    let limits = Limits {
        max_tokens: 512,
        max_chunk_tokens: 5,
        max_bytes: 5 << 30,
    };
    let mut model = if mode == "gsq" {
        Model::open_gsq_rco(&assets, limits)?
    } else {
        Model::open_released(&assets, limits)?
    };
    let required = model.memory_plan().required_bytes;
    assert_eq!(
        frozen["gguf_profile"]["memory_plan"]["required_bytes"],
        required
    );
    let mut session = model.start()?;
    let empty = cache_bits(&session.decoder)?;
    let mut baseline = None;
    for pass in ["first", "reset"] {
        let mut decisions = Vec::new();
        let mut prefill_ns = 0;
        let start = Instant::now();
        let ((generation, stats), samples, routes) = capture(|| {
            session.generate_observed_with_stats(&prompt, 32, |row| {
                if decisions.is_empty() {
                    prefill_ns = start.elapsed().as_nanos();
                }
                let values = row.to_vec1::<f32>()?;
                assert_eq!(values.len(), VOCAB);
                let mut hash = Sha256::new();
                for value in values {
                    hash.update(value.to_le_bytes());
                }
                decisions.push(format!("{:x}", hash.finalize()));
                Ok(())
            })
        })?;
        let elapsed_ns = start.elapsed().as_nanos();
        assert_eq!(session.position(), 511);
        assert_eq!(generation.stop_token, None);
        assert_eq!(generation.tokens.len(), 32);
        assert_eq!(
            frozen["generated_token_ids"],
            serde_json::json!(generation.tokens)
        );
        assert_eq!(frozen["logits_sha256"], serde_json::json!(decisions));
        assert_eq!(samples.len(), (96 + 31) * LAYERS);
        for (i, sample) in samples.iter().enumerate() {
            assert_eq!(sample.layer, i % LAYERS);
            let max = if i < 96 * LAYERS {
                5 * EXPERTS
            } else {
                EXPERTS
            };
            assert!((EXPERTS..=max).contains(&sample.selected.len()));
        }
        let (prefill, decode) = samples.split_at(96 * LAYERS);
        let reads = &frozen["gguf_profile"]["packed_expert_reads"];
        for (phase, rows, bytes) in [
            ("prefill_bytes", prefill, stats.expert_reads.prefill_bytes),
            ("decode_bytes", decode, stats.expert_reads.decode_bytes),
        ] {
            assert_eq!(reads[phase], bytes);
            assert_eq!(rows.iter().map(|s| s.bytes as u64).sum::<u64>(), bytes);
        }
        let state = cache_bits(&session.decoder)?;
        if let Some((previous, digest)) = &baseline {
            assert!(&state == previous);
            assert_eq!(&routes, digest);
        } else {
            baseline = Some((state, routes.clone()));
        }
        session.reset()?;
        assert!(cache_bits(&session.decoder)? == empty);
        println!("reuse profile={mode} pass={pass} required={required} prefill_ns={prefill_ns} elapsed_ns={elapsed_ns} routes={routes} exact=32");
        println!(
            "samples={}",
            serde_json::to_string(&samples).map_err(Error::wrap)?
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires authenticated GGUF, retained ggml rows and a bounded Windows Job"]
fn bounded_profile() -> Result<()> {
    let mode = std::env::var("QWEN4_PROFILE").map_err(Error::wrap)?;
    let gsq = match mode.as_str() {
        "gsq" => true,
        "q4" => false,
        _ => bail!("expected gsq or q4"),
    };
    let device = std::env::var("QWEN4_DEVICE").map_err(Error::wrap)?;
    let cached = std::env::var_os("QWEN4_EXPERT_CACHE").is_some();
    if cached
        && (gsq || device != "cpu" || std::env::var("QWEN4_EXPERT_CACHE").as_deref() != Ok("1"))
    {
        bail!("QWEN4_EXPERT_CACHE=1 requires Q4_K_M CPU")
    }
    let root = local_path("QWEN4_REFERENCE")?;
    let assets = local_path("QWEN4_ASSETS")?;
    let limits = Limits {
        max_tokens: 512,
        max_chunk_tokens: 5,
        max_bytes: 5 << 30,
    };
    let mut model = if cached {
        Model::open_released_cached(&assets, limits)?
    } else if gsq {
        Model::open_gsq_rco(&assets, limits)?
    } else {
        Model::open_released(&assets, limits)?
    };
    match device.as_str() {
        "cpu" => (),
        #[cfg(feature = "cuda")]
        "cuda" => model = model.into_hybrid_cuda(&candle::Device::new_cuda(0)?)?,
        #[cfg(feature = "cuda")]
        "resident" if gsq => model = model.into_resident_cuda(&candle::Device::new_cuda(0)?)?,
        #[cfg(feature = "cuda")]
        "stream" if gsq => {
            let gpu = candle::Device::new_cuda(0)?;
            let full = model.cuda_plan(&gpu, None)?;
            let (_, grids, slot) = model.prefix.stream_costs()?;
            let cap = full.fixed_bytes + full.cache_bytes + full.scratch_bytes + grids + slot;
            let (placed, plan) = model.into_streaming_cuda(&gpu, Some(cap))?;
            assert_eq!(plan.streamed_layers, LAYERS);
            assert_eq!(plan.routed_layers, 0);
            assert_eq!(plan.estimated_bytes, cap);
            assert_eq!(plan.stream_bytes, slot);
            model = placed;
        }
        _ => bail!("requested backend is unavailable"),
    }
    let mut session = model.start()?;
    let empty = cache_bits(&session.decoder)?;
    assert!(session.forward(&[u32::MAX]).is_err());
    assert!(cache_bits(&session.decoder)? == empty);
    for (label, schedule) in [
        ("control", &[5, 1][..]),
        ("split", &[3, 2, 1][..]),
        ("decision", &[5, 5, 5, 5, 5, 5][..]),
    ] {
        if !gsq && label == "split" {
            continue;
        }
        let name = if label == "split" { "control" } else { label };
        let reference = if gsq && name == "decision" {
            "decision-retry"
        } else {
            label
        };
        let dir = root.join(format!("reference-{reference}"));
        let ids = if gsq {
            root.join("tokens")
        } else {
            dir.clone()
        };
        let tokens = fs::read_to_string(ids.join(format!("{name}.ids")))?
            .split_whitespace()
            .map(|s| s.parse::<u32>().map_err(Error::wrap))
            .collect::<Result<Vec<_>>>()?;
        let rows = dir.join(if gsq {
            "logits.f32".to_owned()
        } else {
            format!("{name}.f32")
        });
        session.reset()?;
        let first = run_schedule(&mut session, &tokens, schedule, label == "control")?;
        for (data, path) in [
            (&first.logits, rows),
            (&first.expert_ids.concat(), dir.join("expert-ids.u32")),
            (
                &first.expert_weights.concat(),
                dir.join("expert-weights.f32"),
            ),
        ] {
            let expected = fs::read(&path)?;
            assert_eq!(data.len(), expected.len());
            if let Some(i) = data.iter().zip(expected).position(|(a, b)| *a != b) {
                bail!("{} differs at byte {i}", path.display())
            }
        }
        let state = cache_bits(&session.decoder)?;
        session.reset()?;
        assert!(cache_bits(&session.decoder)? == empty);
        let replay = run_schedule(&mut session, &tokens, schedule, false)?;
        assert!(first == replay && cache_bits(&session.decoder)? == state);
        assert_eq!(session.output_projection_stats().rows, tokens.len());
        if label == "control" {
            // The first five tokens must commit identical state whether or not
            // their last row was projected. A refused sixth row must not commit.
            session.reset()?;
            let mut observed = 0;
            session.generate_observed(&tokens[..5], 1, |row| {
                let bytes: Vec<_> = row
                    .to_vec1::<f32>()?
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                assert_eq!(bytes, first.logits[4 * VOCAB * 4..5 * VOCAB * 4]);
                observed += 1;
                Ok(())
            })?;
            assert_eq!(observed, 1);
            assert_eq!(session.output_projection_stats().rows, 1);
            let five = cache_bits(&session.decoder)?;
            session.reset()?;
            let error = session
                .generate_observed(&tokens, 1, |_| Err(Error::msg("decision observer refused")))
                .unwrap_err();
            assert!(error.to_string().contains("decision observer refused"));
            assert_eq!(session.position(), 5);
            assert!(cache_bits(&session.decoder)? == five);
            assert_eq!(
                session.output_projection_stats(),
                OutputProjectionStats::default()
            );
            println!("generation=one-row-exact refusal=rolled-back");
        }
        println!(
            "ggml={label} rows={} routes={} reset=exact",
            tokens.len(),
            tokens.len() * LAYERS
        );
    }
    session.reset()?;
    let tokens: Vec<u32> =
        serde_json::from_slice(&fs::read(local_path("QWEN4_LONG_IDS")?)?).map_err(Error::wrap)?;
    assert_eq!(tokens.len(), 512);
    let initial_reads = crate::models::qwen4::gguf_weight::read_attempts::snapshot()[1];
    let mut hash = Sha256::new();
    let mut pos = 0;
    for chunk in tokens[..480].chunks(5).chain(tokens[480..].chunks(1)) {
        let mut routes = [0; LAYERS];
        let logits = session.forward_observed(
            chunk,
            |layer, stage, value| {
                if !matches!(stage, "expert_ids" | "weights") {
                    return;
                }
                let values = value.flatten_all().unwrap();
                match stage {
                    "expert_ids" => {
                        assert_eq!(routes[layer], 0);
                        assert_eq!(values.elem_count(), chunk.len() * EXPERTS);
                        for id in values.to_vec1::<u32>().unwrap() {
                            hash.update(id.to_le_bytes());
                        }
                        routes[layer] = 1;
                    }
                    "weights" => {
                        assert_eq!(routes[layer], 1);
                        assert_eq!(values.elem_count(), chunk.len() * EXPERTS);
                        for w in values.to_vec1::<f32>().unwrap() {
                            hash.update(w.to_le_bytes());
                        }
                        routes[layer] = 2;
                    }
                    _ => (),
                }
            },
            |_, _| Ok(()),
        )?;
        assert_eq!(routes, [2; LAYERS]);
        assert_eq!(logits.dims(), [chunk.len(), VOCAB]);
        for x in logits.flatten_all()?.to_vec1::<f32>()? {
            hash.update(x.to_le_bytes());
        }
        pos += chunk.len();
        assert_eq!(session.position(), pos);
    }
    let full = cache_bits(&session.decoder)?;
    let projected = session.output_projection_stats();
    assert_eq!(projected.calls, 128);
    assert_eq!(projected.rows, 512);
    assert_eq!(
        projected.output_bytes,
        (512 * VOCAB * size_of::<f32>()) as u64
    );
    println!("trace={projected:?}");
    let reads = crate::models::qwen4::gguf_weight::read_attempts::snapshot();
    if cached {
        let stats = session.expert_cache_stats().unwrap();
        assert_eq!(reads[1] - initial_reads, 3 * stats.misses as usize);
        assert!(stats.hits > 0 && stats.evictions > 0);
        assert!(stats.resident_bytes <= 1 << 30);
        println!("cached={stats:?}");
    }
    assert!(session
        .forward(&[1])
        .unwrap_err()
        .to_string()
        .contains("context exceeds"));
    assert_eq!(
        reads,
        crate::models::qwen4::gguf_weight::read_attempts::snapshot()
    );
    assert!(cache_bits(&session.decoder)? == full);
    assert_eq!(session.output_projection_stats(), projected);
    session.reset()?;
    assert_eq!(
        session.output_projection_stats(),
        OutputProjectionStats::default()
    );
    assert!(cache_bits(&session.decoder)? == empty);
    #[cfg(feature = "cuda")]
    if matches!(device.as_str(), "cuda" | "resident" | "stream") {
        let stats = session.cuda_stats().unwrap();
        let heads = stats.q6_heads + stats.q8_heads;
        // GPU counters include the refused trace and decision. The five-token
        // and refused six-token generations use three chunks but only two heads.
        let full_chunks = 128 + 2 * (2 + 6 + if gsq { 3 } else { 0 }) + 1;
        let chunks = full_chunks + 3;
        assert_eq!(heads, full_chunks + 2);
        assert_eq!(stats.q8_heads, if gsq { 0 } else { heads });
        assert_eq!(stats.shared_projections, chunks * 3 * LAYERS as u64);
        assert_eq!(stats.shared_gate_up_uploads, chunks * LAYERS as u64);
        assert_eq!(stats.hashes, chunks);
        assert_eq!(stats.convolutions, chunks);
        if device == "stream" {
            assert_eq!(stats.streamed_batches, chunks * LAYERS as u64);
            assert_eq!(stats.streamed_batches, stats.routed_batches);
            assert!(stats.streamed_weight_bytes > 0);
            assert_eq!(stats.resident_grid_bytes, 33_792);
            assert_eq!(stats.resident_routed_bytes, 0);
            assert!(reads[1] > initial_reads);
        } else if device == "resident" {
            assert_eq!(stats.streamed_batches, 0);
            assert_eq!(stats.streamed_weight_bytes, 0);
            assert_eq!(reads[1], initial_reads);
            assert_eq!(stats.routed_batches, chunks * LAYERS as u64);
            assert_eq!(stats.resident_routed_bytes, 12_108_955_648);
            assert_eq!(stats.resident_grid_bytes, 33_792);
            assert_eq!(stats.resident_dense_bytes, 946_405_376);
            assert_eq!(stats.resident_packed_bytes, 13_805_625_344);
            assert_eq!(stats.resident_scalar_bytes, 163_840_000);
            assert_eq!(stats.residual_projections, 160 * chunks);
            assert_eq!(stats.gdn_convolutions, 30 * chunks);
            assert_eq!(stats.recurrent_scans, 30 * chunks);
            assert_eq!(stats.qsa_batches, 10 * chunks);
            assert_eq!(stats.dense_projections, 180 * chunks);
            assert!(stats.kv_upload_bytes > 0);
        } else {
            assert_eq!(stats.resident_routed_bytes, 0);
        }
        println!("dispatch={stats:?}");
    }
    println!(
        "profile={mode} device={device} positions={pos} logits_routes_sha256={:x}",
        hash.finalize()
    );
    Ok(())
}
