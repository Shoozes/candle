use super::*;
use crate::models::qwen4::gguf_prefix::tests::cache_bits;
use std::{fs, path::PathBuf};

const LAYERS: usize = 40;
const EXPERTS: usize = 8;
const VOCAB: usize = 248_320;

#[derive(PartialEq)]
struct Trace {
    logits: Vec<u8>,
    expert_ids: [Vec<u8>; LAYERS],
    expert_weights: [Vec<u8>; LAYERS],
    selected_expert_bytes: u64,
    ternary_route_rows: Vec<usize>,
    ternary_dispatches: Vec<usize>,
}

#[path = "gguf_profile_tests.rs"]
mod profile;

fn local_path(key: &str) -> Result<PathBuf> {
    std::env::var_os(key)
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg(format!("set {key} to the sealed local path")))
}

fn run_schedule(
    session: &mut Session<'_>,
    tokens: &[u32],
    schedule: &[usize],
    refuse_last: bool,
) -> Result<Trace> {
    let mut trace = Trace {
        logits: Vec::new(),
        expert_ids: std::array::from_fn(|_| Vec::new()),
        expert_weights: std::array::from_fn(|_| Vec::new()),
        selected_expert_bytes: 0,
        ternary_route_rows: Vec::new(),
        ternary_dispatches: Vec::new(),
    };
    let mut pos = 0;
    for &chunk in schedule {
        let end = pos + chunk;
        if refuse_last && end == tokens.len() {
            let cache = cache_bits(&session.decoder)?;
            let counts = (
                session.ternary_expert_route_rows(),
                session.ternary_expert_dispatches(),
            );
            let error = session
                .forward_observed(
                    &tokens[pos..end],
                    |_, _, _| {},
                    |_, _| Err(Error::msg("test refusal after packed execution")),
                )
                .unwrap_err();
            assert!(error
                .to_string()
                .contains("test refusal after packed execution"));
            assert_eq!(session.position(), pos);
            assert_eq!(
                (
                    session.ternary_expert_route_rows(),
                    session.ternary_expert_dispatches(),
                ),
                counts
            );
            assert!(cache_bits(&session.decoder)? == cache);
        }
        let logits = session.forward_observed(
            &tokens[pos..end],
            |layer, stage, value| {
                if stage == "expert_ids" {
                    assert_eq!(value.dims(), &[chunk, EXPERTS]);
                    trace.expert_ids[layer].extend(
                        value
                            .flatten_all()
                            .unwrap()
                            .to_vec1::<u32>()
                            .unwrap()
                            .into_iter()
                            .flat_map(u32::to_le_bytes),
                    );
                }
                if stage == "weights" {
                    assert_eq!(value.dims(), &[chunk, EXPERTS]);
                    trace.expert_weights[layer].extend(
                        value
                            .flatten_all()
                            .unwrap()
                            .to_vec1::<f32>()
                            .unwrap()
                            .into_iter()
                            .flat_map(f32::to_le_bytes),
                    );
                }
            },
            |_, _| Ok(()),
        )?;
        assert_eq!(logits.dims(), &[chunk, VOCAB]);
        let rows = logits.flatten_all()?.to_vec1::<f32>()?;
        assert!(rows.iter().all(|x| x.is_finite()));
        trace
            .ternary_route_rows
            .push(session.ternary_expert_route_rows());
        trace
            .logits
            .extend(rows.into_iter().flat_map(f32::to_le_bytes));
        trace.selected_expert_bytes = trace
            .selected_expert_bytes
            .checked_add(session.decoder.expert_read_bytes() as u64)
            .ok_or_else(|| Error::msg("GSQ-RCO parity: expert byte count overflow"))?;
        trace
            .ternary_dispatches
            .push(session.ternary_expert_dispatches());
        assert_eq!(session.position(), end);
        pos = end;
    }
    assert_eq!(pos, tokens.len());
    let row_bytes = pos * EXPERTS * size_of::<f32>();
    assert!(trace
        .expert_ids
        .iter()
        .chain(&trace.expert_weights)
        .all(|rows| rows.len() == row_bytes));
    Ok(trace)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires both pinned GSQ-RCO parts and the Windows GPU Job"]
fn resident_device_routes_and_tiles_match_pinned_ggml() -> Result<()> {
    use sha2::{Digest, Sha256};
    let assets = local_path("CANDLE_QWEN4_GSQ_ASSETS")?;
    let limits = Limits {
        max_tokens: 6144,
        max_chunk_tokens: 512,
        max_bytes: 8usize << 30,
    };
    let mut model = Model::open_gsq_rco(&assets, limits)?.into_resident_cuda_with(
        &candle::Device::new_cuda(0)?,
        ResidentOptions {
            gpu_routing: true,
            batched_iq: true,
            ..Default::default()
        },
    )?;
    let mut session = model.start()?;
    let empty = cache_bits(&session.decoder)?;
    // Retained ggml control and decision traces, layer-major for routing,
    // token-major over the full vocabulary for logits.
    let control = [17, 289, 248044, 23, 42, 248319];
    let decision = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198,
        46270, 78592, 5346, 7810, 26401, 4590, 13, 248046, 198, 248045, 74455, 198, 248068, 248069,
    ];
    for (tokens, schedules, expected) in [
        (
            control.as_slice(),
            [&[5, 1][..], &[3, 2, 1][..]],
            [
                "b7cee62419cca670d9bde0ff0b821dbdbf05125c63f0ce00cecb4d58efc00fd3",
                "6d58c09a77d0c10d37afcf4ff26208639442b31a98784a71aaf5543113624091",
                "51b8c317dd5e9a1330c4caa1917b5fe8ee99e4d4edb294f699615570afa62950",
            ],
        ),
        (
            decision.as_slice(),
            [&[30][..], &[17, 12, 1][..]],
            [
                "18a79cfa95f1be373459fdbd34142aaa9c51b1d76f2602b4a4372a3c07661a14",
                "0a84c22fc85296478961e53337e90124feaec61c6a7f7ce797a5d7a5419f4d87",
                "42a6794dede33fe6b0242320505ce20699370a0d1b83f68ad62d5a327378f12f",
            ],
        ),
    ] {
        for schedule in schedules {
            let trace = run_schedule(&mut session, tokens, schedule, true)?;
            for (name, bytes, pin) in [
                ("routes", trace.expert_ids.concat(), expected[0]),
                ("weights", trace.expert_weights.concat(), expected[1]),
                ("logits", trace.logits, expected[2]),
            ] {
                assert_eq!(
                    format!("{:x}", Sha256::digest(bytes)),
                    pin,
                    "{schedule:?} {name}"
                );
            }
            assert_eq!(trace.selected_expert_bytes, 0);
            session.reset()?;
            assert_eq!(session.position(), 0);
            assert!(cache_bits(&session.decoder)? == empty);
        }
    }
    let stats = session.cuda_stats().unwrap();
    // Each schedule includes a deliberately rejected last chunk.
    assert_eq!(stats.gpu_routing_batches, (3 + 4 + 2 + 4) * LAYERS as u64);
    assert_eq!(stats.batched_iq_projections, 4 * 3 * LAYERS as u64);
    Ok(())
}

#[test]
#[ignore = "requires the pinned GSQ-RCO pair, ternary sidecar and bounded Windows CPU Job"]
fn gsq_rco_ternary_expert_follows_natural_route() -> Result<()> {
    let assets = local_path("CANDLE_QWEN4_GSQ_ASSETS")?;
    let fixture = local_path("CANDLE_QWEN4_TERNARY_EXPERT_INPUTS")?;
    let limits = Limits {
        max_tokens: 6,
        max_chunk_tokens: 5,
        max_bytes: 5 * 1024 * 1024 * 1024,
    };
    let sidecar = fixture.join("expert.ptq1");
    for name in ["wrong-digest.ptq1", "truncated.ptq1"] {
        let error =
            Model::open_gsq_rco_with_ternary_expert(Path::new(""), &fixture.join(name), limits)
                .err()
                .expect("malformed sidecar must be rejected before opening the parent");
        assert!(error.to_string().contains("Qwen4 PTQ1_0 expert"), "{error}");
    }
    assert!(Model::open_gsq_rco_with_ternary_expert(
        Path::new(""),
        &sidecar,
        Limits {
            max_bytes: gguf_ternary::BYTES - 1,
            ..limits
        },
    )
    .err()
    .expect("insufficient sidecar budget")
    .to_string()
    .contains("memory budget"));
    let tokens = fs::read_to_string(fixture.join("control.ids"))?
        .split_whitespace()
        .map(|id| id.parse::<u32>().map_err(Error::wrap))
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(tokens.len(), 6);
    let mut model = Model::open_gsq_rco_with_ternary_expert(&assets, &sidecar, limits)?;
    let plan = model.memory_plan();
    assert!(plan.required_bytes <= limits.max_bytes);
    let startup = model.startup_read_bytes().unwrap();
    let mut session = model.start()?;
    let empty = cache_bits(&session.decoder)?;
    let first = run_schedule(&mut session, &tokens, &[5, 1], true)?;
    let expected_ids = fs::read(fixture.join("expert-ids.u32"))?;
    let expected_weights = fs::read(fixture.join("expert-weights.f32"))?;
    assert!(
        first.expert_ids.concat() == expected_ids,
        "the ordered routes changed"
    );
    assert!(
        first.expert_weights.concat() == expected_weights,
        "the exact router weights changed"
    );
    let layer = &first.expert_ids[gguf_ternary::LAYER];
    let hits: Vec<_> = layer
        .chunks_exact(EXPERTS * 4)
        .map(|row| {
            row.chunks_exact(4)
                .any(|id| id == gguf_ternary::EXPERT.to_le_bytes())
        })
        .collect();
    assert_eq!(hits, [false, false, false, false, false, true]);
    assert_eq!(first.ternary_route_rows, [0, 1]);
    assert_eq!(first.ternary_dispatches, [0, 1]);
    assert_eq!(
        first.selected_expert_bytes + gguf_ternary::PARENT_SLICE_BYTES,
        1_713_340_416
    );
    let base_logits = fs::read(fixture.join("logits.f32"))?;
    let split = 5 * VOCAB * 4;
    assert!(
        first.logits[..split] == base_logits[..split],
        "no-hit logits changed"
    );
    assert!(
        first.logits[split..] != base_logits[split..],
        "the selected replacement had no effect"
    );
    let final_state = cache_bits(&session.decoder)?;
    assert!(session.forward(&[0]).is_err());
    assert_eq!(session.position(), 6);
    assert_eq!(session.ternary_expert_route_rows(), 1);
    assert_eq!(session.ternary_expert_dispatches(), 1);
    assert!(cache_bits(&session.decoder)? == final_state);
    session.reset()?;
    assert_eq!(session.position(), 0);
    assert_eq!(session.ternary_expert_route_rows(), 0);
    assert_eq!(session.ternary_expert_dispatches(), 0);
    assert!(cache_bits(&session.decoder)? == empty);
    let second = run_schedule(&mut session, &tokens, &[5, 1], false)?;
    assert!(first == second && cache_bits(&session.decoder)? == final_state);
    println!("ptq1_natural_route layer=39 expert=90 tokens=6 routes_exact={} weights_exact={} route_rows={:?} dispatches={:?} no_hit_logits_exact={} hit_logits_changed=true reset=exact late_refusal=exact context_refusal=exact start_bytes={startup} selected_bytes={} resident_sidecar_bytes={} memory={plan:?}",
        LAYERS * 6, LAYERS * 6, first.ternary_route_rows, first.ternary_dispatches, 5 * VOCAB, first.selected_expert_bytes, gguf_ternary::BYTES);
    Ok(())
}

#[test]
#[ignore = "requires the two authenticated GSQ-RCO parts and a private Windows CPU Job"]
fn gsq_rco_cpu_logits_routing_and_exact_reset() -> Result<()> {
    let limits = Limits {
        max_tokens: 32,
        max_chunk_tokens: 5,
        max_bytes: 5 * 1024 * 1024 * 1024,
    };
    let root = local_path("CANDLE_QWEN4_GSQ_TRACE_OUT")?;
    let inputs = local_path("CANDLE_QWEN4_GSQ_TRACE_INPUTS")?;
    let assets = local_path("CANDLE_QWEN4_GSQ_ASSETS")?;
    fs::create_dir(&root)?;
    let mut model = Model::open_gsq_rco(&assets, limits)?;
    let plan = model.memory_plan();
    assert!(plan.required_bytes <= limits.max_bytes);
    println!(
        "GSQ-RCO authenticated: startup_read_bytes={:?} memory={plan:?}",
        model.startup_read_bytes()
    );
    let mut session = model.start()?;
    let empty = cache_bits(&session.decoder)?;
    assert_eq!(session.position(), 0);
    assert!(session.forward(&[0; 6]).is_err());
    assert!(cache_bits(&session.decoder)? == empty);
    for (label, input, schedule) in [
        ("control", "control.ids", &[5, 1][..]),
        ("split", "control.ids", &[3, 2, 1][..]),
        ("decision", "decision.ids", &[5, 5, 5, 5, 5, 5][..]),
    ] {
        let tokens = fs::read_to_string(inputs.join(input))?
            .split_whitespace()
            .map(|value| value.parse::<u32>().map_err(Error::wrap))
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(tokens.len(), schedule.iter().sum::<usize>());
        session.reset()?;
        assert_eq!(session.position(), 0);
        assert!(cache_bits(&session.decoder)? == empty);
        let first = run_schedule(&mut session, &tokens, schedule, false)?;
        let first_cache = cache_bits(&session.decoder)?;
        let dir = root.join(label);
        fs::create_dir(&dir)?;
        fs::write(dir.join("logits.f32"), &first.logits)?;
        fs::write(dir.join("expert-ids.u32"), first.expert_ids.concat())?;
        fs::write(
            dir.join("expert-weights.f32"),
            first.expert_weights.concat(),
        )?;
        if label == "decision" {
            assert!(session.forward(&[0; 3]).is_err());
            assert_eq!(session.position(), 30);
            assert!(cache_bits(&session.decoder)? == first_cache);
        }
        session.reset()?;
        assert_eq!(session.position(), 0);
        assert!(cache_bits(&session.decoder)? == empty);
        let second = run_schedule(&mut session, &tokens, schedule, false)?;
        assert!(
            first == second,
            "{label}: replay changed logits, routing or expert reads"
        );
        assert!(
            cache_bits(&session.decoder)? == first_cache,
            "{label}: replay changed the cache"
        );
        println!("{label}: schedule={schedule:?} logits={} routes={} reset=exact selected_expert_bytes={}",
            tokens.len() * VOCAB, tokens.len() * LAYERS, first.selected_expert_bytes);
    }
    Ok(())
}
