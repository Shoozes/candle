//! One authenticated model per process. Compare every short row to pinned
//! ggml, then stream long rows into a compact digest without retaining logits.
use super::*;
use sha2::{Digest, Sha256};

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
    let root = local_path("QWEN4_REFERENCE")?;
    let assets = local_path("QWEN4_ASSETS")?;
    let limits = Limits {
        max_tokens: 512,
        max_chunk_tokens: 5,
        max_bytes: 5 << 30,
    };
    let mut model = if gsq {
        Model::open_gsq_rco(&assets, limits)?
    } else {
        Model::open_released(&assets, limits)?
    };
    match device.as_str() {
        "cpu" => (),
        #[cfg(feature = "cuda")]
        "cuda" => model = model.into_hybrid_cuda(&candle::Device::new_cuda(0)?)?,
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
    let reads = crate::models::qwen4::gguf_weight::read_attempts::snapshot();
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
    session.reset()?;
    assert!(cache_bits(&session.decoder)? == empty);
    #[cfg(feature = "cuda")]
    if device == "cuda" {
        let stats = session.cuda_stats().unwrap();
        let heads = stats.q6_heads + stats.q8_heads;
        assert_eq!(heads, 128 + 2 * (2 + 6 + if gsq { 3 } else { 0 }) + 1);
        assert_eq!(stats.q8_heads, if gsq { 0 } else { heads });
        assert_eq!(stats.shared_projections, heads * 3 * LAYERS as u64);
        assert_eq!(stats.hashes, heads);
        assert_eq!(stats.convolutions, heads);
        println!("dispatch={stats:?}");
    }
    println!(
        "profile={mode} device={device} positions={pos} logits_routes_sha256={:x}",
        hash.finalize()
    );
    Ok(())
}
