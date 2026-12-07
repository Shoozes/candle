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
}

fn local_path(key: &str) -> Result<PathBuf> {
    std::env::var_os(key)
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg(format!("set {key} to the sealed local path")))
}

fn run_schedule(session: &mut Session<'_>, tokens: &[u32], schedule: &[usize]) -> Result<Trace> {
    let mut trace = Trace {
        logits: Vec::new(),
        expert_ids: std::array::from_fn(|_| Vec::new()),
        expert_weights: std::array::from_fn(|_| Vec::new()),
        selected_expert_bytes: 0,
    };
    let mut pos = 0;
    for &chunk in schedule {
        let end = pos + chunk;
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
            .logits
            .extend(rows.into_iter().flat_map(f32::to_le_bytes));
        trace.selected_expert_bytes = trace
            .selected_expert_bytes
            .checked_add(session.decoder.expert_read_bytes() as u64)
            .ok_or_else(|| Error::msg("GSQ-RCO parity: expert byte count overflow"))?;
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
        let first = run_schedule(&mut session, &tokens, schedule)?;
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
        let second = run_schedule(&mut session, &tokens, schedule)?;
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
