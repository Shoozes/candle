use super::*;
use candle::quantized::{ggml_file::qtensor_from_ggml, QMatMul};

const IQ3: &[u8; 5044] = include_bytes!("../../../../tests/fixtures/qwen4/iq3_xxs_core.bin");
const ROUTED: &[u8; 20880] = include_bytes!("../../../../tests/fixtures/qwen4/iq_routed_core.bin");

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

#[test]
#[ignore = "requires a CUDA device"]
fn resident_encode_matches_serial_bytes_with_ties_and_partial_warps() -> Result<()> {
    let gpu = Hybrid::new(&Device::new_cuda(0)?)?;
    let dev = gpu.device.as_cuda_device()?;
    let blocks = 19u32;
    let mut input = vec![0.0f32; blocks as usize * 256];
    for (index, row) in input.chunks_exact_mut(256).enumerate().skip(1) {
        for (i, v) in row.iter_mut().enumerate() {
            *v = ((i * 113 + index * 13) % 213) as f32 - 106.5;
        }
        row[31] = if index & 1 == 1 { -127.0 } else { 127.0 };
        row[32] = -row[31];
        row[255] = row[32];
    }
    let src = dev.clone_htod(&input)?;
    let mut slot = Some(dev.clone_htod(&vec![0x5au8; (blocks as usize + 2) * 292])?);
    let parallel = encode(dev, &src.as_view(), &mut slot)?;
    let mut control = dev.alloc_zeros::<u8>(blocks as usize * 292)?;
    let kernel = dev.get_or_load_func("qwen4_encode", &kernels::QWEN4)?;
    // The head's serial encoder is independent of the warp reduction.
    unsafe {
        kernel
            .builder()
            .arg(&src)
            .arg(&mut control)
            .arg(&blocks)
            .launch(LaunchConfig::for_num_elems(blocks))
            .map_err(Error::wrap)?;
    }
    assert_eq!(dev.clone_dtoh(&control)?, dev.clone_dtoh(&parallel)?);
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn pinned_routes_and_packed_dots() -> Result<()> {
    let gpu = Hybrid::new(&Device::new_cuda(0)?)?;
    let dev = gpu.device.as_cuda_device()?;
    let mut grids = Grids::new();
    for (dtype, base, width) in [
        (GgmlDType::Iq1M, 0, 2048),
        (GgmlDType::Iq2Xxs, 1508, 2048),
        (GgmlDType::Iq2Xs, 3096, 2048),
        (GgmlDType::Iq2S, 4748, 2048),
        (GgmlDType::Iq3S, 6464, 512),
        (GgmlDType::Iq3Xxs, 0, 512),
    ] {
        let n = width / 256 * dtype.type_size();
        let (raw, mut input, oracle) = if dtype == GgmlDType::Iq3Xxs {
            (&IQ3[..n], floats(&IQ3[1220..3268]), &IQ3[5020..5024])
        } else {
            let start = if width == 512 { 7720 } else { 10352 };
            let dot = base + n + 1024;
            (
                &ROUTED[base..base + n],
                floats(&ROUTED[start..start + width * 4]),
                &ROUTED[dot..dot + 4],
            )
        };
        let mut other = raw.to_vec();
        other.rotate_left(dtype.type_size());
        let bytes = [raw, &other].concat();
        let matrix = Matrix::upload(
            &gpu,
            &mut grids,
            qtensor_from_ggml(dtype, &bytes, vec![2, 1, width], &Device::Cpu)?,
        )?;
        assert_eq!(dev.clone_dtoh(matrix.packed.as_ref().unwrap())?, bytes);
        input.resize(2 * width, 0.);
        input.extend((0..width).map(|i| ((i * 71) % 239) as f32 - 119.));
        input[2 * width..2 * width + 6].copy_from_slice(&[127., -127., 0.5, -1.5, 2.5, -3.5]);
        let mut encoded = None;
        let mut dst = None;
        let a = encode(dev, &dev.clone_htod(&input)?.as_view(), &mut encoded)?;
        let ids = dev.clone_htod(&[0u32, 1, 1, 0, 0, 1])?;
        let schedule = Schedule::new(dev, ids.as_view(), 2, None)?;
        let out = dev.clone_dtoh(
            &matrix
                .project(dev, &schedule, &a, 2, &mut dst, None)?
                .as_view(),
        )?;
        assert_eq!(out[0].to_le_bytes(), oracle, "{dtype:?} ggml row");
        let mut plan = None;
        let tiled = Schedule::new(dev, ids.as_view(), 2, Some(&mut plan))?;
        let result = matrix.project(dev, &tiled, &a, 2, &mut dst, None)?;
        assert_eq!(
            dev.clone_dtoh(&result.as_view())?
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "{dtype:?} batched columns"
        );
        let cpu = QMatMul::from_qtensor(qtensor_from_ggml(
            dtype,
            &bytes,
            vec![2, width],
            &Device::Cpu,
        )?)?;
        let mut expected = cpu
            .forward_ggml_q8_0(&Tensor::from_vec(input, (3, width), &Device::Cpu)?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        expected.swap(2, 3);
        assert!(
            expected
                .iter()
                .zip(out)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "{dtype:?} selected rows"
        );
        assert!(matrix
            .project(dev, &schedule, &a, 1, &mut dst, None)
            .is_err());
    }
    assert_eq!(grids.len(), 6);
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn batched_iq_reuses_weights_and_restores_sparse_route_order() -> Result<()> {
    let gpu = Hybrid::new(&Device::new_cuda(0)?)?;
    let dev = gpu.device.as_cuda_device()?;
    let mut grids = Grids::new();
    let mut plan = None;
    let mut dst = None;
    let mut encoded = None;
    for (dtype, base, data) in [
        (GgmlDType::Iq1M, 0, ROUTED.as_slice()),
        (GgmlDType::Iq2Xxs, 1508, ROUTED),
        (GgmlDType::Iq2Xs, 3096, ROUTED),
        (GgmlDType::Iq2S, 4748, ROUTED),
        (GgmlDType::Iq3S, 6464, ROUTED),
        (GgmlDType::Iq3Xxs, 0, IQ3),
    ] {
        let rows = 33;
        let experts = 17;
        let width = 512;
        let stride = dtype.type_size();
        let mut bytes = Vec::new();
        for j in 0..experts * rows {
            for offset in [j % 2, (j / rows + j) % 2] {
                let start = base + stride * offset;
                bytes.extend_from_slice(&data[start..start + stride]);
            }
        }
        let m = Matrix::upload(
            &gpu,
            &mut grids,
            qtensor_from_ggml(dtype, &bytes, vec![experts, rows, width], &Device::Cpu)?,
        )?;
        for (tokens, k, reuse) in [(129usize, 8, 8), (33, 8, 1), (7, 1, 1), (1, 1, 1)] {
            let count = tokens * k;
            let host: Vec<u32> = (0..count)
                .map(|i| ((3 * (i / k) % experts + i % k) % experts) as u32)
                .collect();
            let ids = dev.clone_htod(&host)?;
            let input: Vec<f32> = (0..count * width / reuse)
                .map(|i| ((53 * i % 337) as f32 - 168.) / 32.)
                .collect();
            let act = encode(dev, &dev.clone_htod(&input)?.as_view(), &mut encoded)?;
            let mut project = |schedule: &Schedule<'_>| -> Result<Vec<u32>> {
                let out = m.project(dev, schedule, &act, reuse as u32, &mut dst, None)?;
                Ok(dev
                    .clone_dtoh(&out.as_view())?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect())
            };
            let reference = project(&Schedule::new(dev, ids.as_view(), experts, None)?)?;
            let schedule = Schedule::new(dev, ids.as_view(), experts, Some(&mut plan))?;
            let map = dev.clone_dtoh(schedule.tiles.as_ref().unwrap())?;
            let mut seen = Vec::new();
            for group in map[1..1 + 4 * map[0] as usize].chunks_exact(4) {
                let expert = host[group[0] as usize];
                for &i in group.iter().filter(|&&i| i != u32::MAX) {
                    assert_eq!(host[i as usize], expert);
                    seen.push(i);
                }
            }
            seen.sort_unstable();
            assert!(seen.into_iter().eq(0..count as u32));
            let actual = project(&schedule)?;
            assert_eq!(actual.len(), reference.len());
            assert_eq!(
                actual.iter().zip(&reference).position(|(x, y)| x != y),
                None,
                "{dtype:?} {tokens}x{k} reuse {reuse}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn routed_chain_preserves_order_and_rejects_invalid_routes() -> Result<()> {
    use crate::models::qwen4::layer_math::gguf_silu;
    let gpu = Hybrid::new(&Device::new_cuda(0)?)?;
    let mut grids = Grids::new();
    let mut create = |dtype: GgmlDType, block: &[u8]| -> Result<_> {
        let rows = block.repeat(128);
        let mut swapped = rows.clone();
        swapped.rotate_left(dtype.type_size());
        let bytes = [rows.as_slice(), &swapped, &rows].concat();
        let q = qtensor_from_ggml(dtype, &bytes, vec![3, 256, 256], &Device::Cpu)?;
        let m = Matrix::upload(&gpu, &mut grids, q)?;
        let cpu = QMatMul::from_qtensor(qtensor_from_ggml(
            dtype,
            &bytes,
            vec![768, 256],
            &Device::Cpu,
        )?)?;
        Ok((m, cpu))
    };
    let (gate, g) = create(GgmlDType::Iq2S, &ROUTED[4748..4748 + 2 * 82])?;
    let (up, u) = create(GgmlDType::Iq2Xs, &ROUTED[3096..3096 + 2 * 74])?;
    let (down, d) = create(GgmlDType::Iq3S, &ROUTED[6464..6464 + 2 * 110])?;
    let e = Experts::new(gpu.clone(), gate, up, down)?;
    let x = Tensor::from_vec(floats(&ROUTED[10352..11376]), (1, 256), &Device::Cpu)?;
    let ids = [vec![1, 2, 0]];
    let weights = [vec![0.3125, 0.256, 0.4315]];
    let actual = e.forward(&x, &ids, &weights)?;
    let first = g.forward_ggml_q8_0(&x)?;
    let up = u.forward_ggml_q8_0(&x)?;
    let mut expected = vec![0f32; 256];
    for (&id, &w) in ids[0].iter().zip(&weights[0]) {
        let start = id as usize * 256;
        let mid = (gguf_silu(&first.narrow(1, start, 256)?)? * up.narrow(1, start, 256)?)?;
        let projected = d
            .forward_ggml_q8_0(&mid)?
            .narrow(1, start, 256)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (v, x) in expected.iter_mut().zip(projected) {
            *v += x * w;
        }
    }
    assert!(expected.iter().any(|&x| x != 0.0));
    assert_eq!(
        actual
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        expected.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    );
    let before = gpu.snapshot();
    assert!(e.forward(&x, &[vec![1, 3, 0]], &weights).is_err());
    assert!(e.forward(&x, &ids, &[vec![f32::NAN, 1., 0.]]).is_err());
    assert!(e.forward(&x, &ids, &[vec![1.]]).is_err());
    assert!(e.forward(&x, &[], &[]).is_err());
    assert_eq!(gpu.snapshot(), before);
    assert_eq!((before.routed_batches, before.routed_selections), (1, 3));
    // Decode from an offset view after a larger batch. A stale device
    // error flag and the unused tail of each slot must both be ignored.
    let larger = Tensor::cat(&[&x.zeros_like()?, &x], 0)?;
    e.forward(
        &larger,
        &[ids[0].clone(), ids[0].clone()],
        &[weights[0].clone(), weights[0].clone()],
    )?;
    let dev = gpu.device.as_cuda_device()?;
    gpu.routed
        .lock()
        .map_err(|_| Error::msg("expert workspace poisoned"))?
        .buffers
        .status = Some(dev.clone_htod(&[1u32])?);
    let short = e.forward(&larger.narrow(0, 1, 1)?, &ids, &weights)?;
    assert_eq!(short.to_vec2::<f32>()?, actual.to_vec2::<f32>()?);
    assert_eq!(gpu.snapshot().routed_selections, 12);
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn joined_shared_experts_match_separate_branches_and_save_transfers() -> Result<()> {
    joined_fixture(false)
}

#[test]
#[ignore = "requires a CUDA device"]
fn one_row_graph_replays_fresh_routes_and_rejects_rebinding() -> Result<()> {
    joined_fixture(true)
}

fn joined_fixture(graph: bool) -> Result<()> {
    use crate::models::qwen4::{bf16_projection::Projection, gguf_hybrid::ResidentOptions};
    let mut gpu = Hybrid::with_options(
        &Device::new_cuda(0)?,
        ResidentOptions {
            gpu_routing: true,
            batched_iq: true,
            ..Default::default()
        },
    )?;
    if graph {
        Hybrid::enable_expert_graph(&mut gpu)?;
    }
    let mut grids = Grids::new();
    let mut create = |dtype: GgmlDType, block: &[u8]| -> Result<_> {
        let rows = block.repeat(128);
        let mut swapped = rows.clone();
        swapped.rotate_left(dtype.type_size());
        let bytes = [rows.as_slice(), &swapped].concat().repeat(4);
        Matrix::upload(
            &gpu,
            &mut grids,
            qtensor_from_ggml(dtype, &bytes, vec![8, 256, 256], &Device::Cpu)?,
        )
    };
    let gate = create(GgmlDType::Iq2S, &ROUTED[4748..4748 + 2 * 82])?;
    let up = create(GgmlDType::Iq2Xs, &ROUTED[3096..3096 + 2 * 74])?;
    let down = create(GgmlDType::Iq3S, &ROUTED[6464..6464 + 2 * 110])?;
    let experts = Experts::new(gpu.clone(), gate, up, down)?;
    let data = |n: usize, seed: usize| {
        (0..n)
            .map(|i| ((i * seed % 251) as f32 - 125.) / 131.)
            .collect::<Vec<_>>()
    };
    let router = super::super::dense::Dense::router(
        &gpu,
        &Tensor::from_vec(data(8 * 256, 37), (8, 256), &Device::Cpu)?,
    )?;
    let weight = |shape: (usize, usize), seed: usize| -> Result<QMatMul> {
        let w = Tensor::from_vec(data(shape.0 * shape.1, seed), shape, &Device::Cpu)?;
        let mut p = Projection::gguf(QTensor::quantize(&w, GgmlDType::Q8_0)?);
        gpu.upload(&mut p, false)?;
        let Projection::Cuda(q, _, false) = p else {
            panic!("expected CUDA Q8_0 projection")
        };
        Ok(q)
    };
    let gate = weight((64, 256), 43)?;
    let up = weight((64, 256), 59)?;
    let down = weight((256, 64), 71)?;
    let weights = [&gate, &up, &down];
    let inputs = Tensor::from_vec(data(9 * 256, 53), (9, 256), &Device::Cpu)?;
    let bits = |tensor: &Tensor| -> Result<Vec<u32>> {
        Ok(tensor
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    };
    for input in [
        inputs.narrow(0, 1, 8)?,
        inputs.narrow(0, 2, 7)?,
        inputs.narrow(0, 8, 1)?,
    ] {
        let rows = input.dim(0)?;
        let scales = Tensor::from_vec(
            (0..rows)
                .map(|i| ((i + rows) % 5) as f32 / 4.)
                .collect::<Vec<_>>(),
            (rows, 1),
            &Device::Cpu,
        )?;
        let before = gpu.snapshot();
        let (routed, _) = experts.route_on_device(&input, &router, 2, &mut |_, _| {})?;
        let shared = gpu
            .shared(&gate, &up, &down, &input)?
            .broadcast_mul(&scales)?;
        let expected = (&routed + &shared)?;
        let separate = gpu.snapshot();
        let mut observed = Vec::new();
        let (joined, bytes) = experts.route_joined(
            &input,
            &router,
            2,
            SharedBranch {
                gpu: &gpu,
                weights,
                scales: &scales,
                mixed: None,
            },
            &mut |name, value| {
                if matches!(name, "routed" | "shared") {
                    observed.push((name, value.clone()));
                }
            },
        )?;
        assert_eq!(bytes, 0);
        assert_eq!(bits(&joined)?, bits(&expected)?);
        assert_eq!(observed.len(), 2);
        assert_eq!(observed[0].0, "routed");
        assert_eq!(observed[1].0, "shared");
        assert_eq!(bits(&observed[0].1)?, bits(&routed)?);
        assert_eq!(bits(&observed[1].1)?, bits(&shared)?);
        let after = gpu.snapshot();
        let payload = (rows * 256 * 4) as u64;
        assert_eq!(separate.upload_bytes - before.upload_bytes, 2 * payload);
        assert_eq!(
            after.upload_bytes - separate.upload_bytes,
            payload + rows as u64 * 4
        );
        assert_eq!(separate.download_bytes - before.download_bytes, 2 * payload);
        assert_eq!(after.download_bytes - separate.download_bytes, payload);
        assert_eq!(
            after.shared_gate_up_uploads,
            separate.shared_gate_up_uploads
        );
        assert_eq!(
            after.joined_expert_batches - separate.joined_expert_batches,
            1
        );
        assert_eq!(after.shared_projections - separate.shared_projections, 3);
        let dev = gpu.device.as_cuda_device()?;
        if graph && rows == 1 {
            // The first row primed the private allocations. Alternate the
            // route, scale and batch size around capture and subsequent replays.
            let mut first = None;
            let mut ids = Vec::new();
            for (offset, count, scale) in [(0, 1, 0.5f32), (2, 1, 0.25), (0, 9, 0.75), (0, 1, 0.5)]
            {
                let input = inputs.narrow(0, offset, count)?;
                let scales = Tensor::full(scale, (count, 1), &Device::Cpu)?;
                let mut eager = Vec::new();
                let (routed, _) = experts
                    .route_on_device(&input, &router, 2, &mut |_, t| eager.push(t.clone()))?;
                let shared = gpu
                    .shared(&gate, &up, &down, &input)?
                    .broadcast_mul(&scales)?;
                let expected = (&routed + &shared)?;
                if count == 1 {
                    let mut row = experts.graph.as_ref().unwrap().lock().unwrap();
                    let status = row.routed.status.as_mut().unwrap();
                    dev.memcpy_htod(&[1u32], status)?;
                }
                let mut seen = Vec::new();
                let (actual, sent) = experts.route_joined(
                    &input,
                    &router,
                    2,
                    SharedBranch {
                        gpu: &gpu,
                        weights,
                        scales: &scales,
                        mixed: None,
                    },
                    &mut |_, t| seen.push(t.clone()),
                )?;
                assert_eq!(sent, 0);
                assert_eq!(seen.len(), 4);
                assert_eq!(seen[0].to_vec2::<u32>()?, eager[0].to_vec2::<u32>()?);
                assert_eq!(bits(&seen[1])?, bits(&eager[1])?);
                assert_eq!(bits(&seen[2])?, bits(&routed)?);
                assert_eq!(bits(&seen[3])?, bits(&shared)?);
                assert_eq!(bits(&actual)?, bits(&expected)?);
                if count == 1 {
                    ids.push(seen[0].to_vec2::<u32>()?);
                    if offset == 0 {
                        assert_eq!(first.get_or_insert(bits(&actual)?), &bits(&actual)?);
                    }
                }
            }
            assert_ne!(ids[0], ids[1]);
            let stats = *gpu.graph_stats.as_ref().unwrap().lock().unwrap();
            assert_eq!(
                (stats.primers, stats.captures, stats.launches, stats.replays),
                (1, 1, 3, 2)
            );
            let changed = weight((64, 256), 43)?;
            let err = experts
                .route_joined(
                    &input,
                    &router,
                    2,
                    SharedBranch {
                        gpu: &gpu,
                        weights: [&changed, &up, &down],
                        scales: &scales,
                        mixed: None,
                    },
                    &mut |_, _| {},
                )
                .unwrap_err();
            assert!(err.to_string().contains("graph binding changed"));
            assert_eq!(*gpu.graph_stats.as_ref().unwrap().lock().unwrap(), stats);
            // A poisoned binding cannot run again within this session.
            let run = || {
                experts.route_joined(
                    &input,
                    &router,
                    2,
                    SharedBranch {
                        gpu: &gpu,
                        weights,
                        scales: &scales,
                        mixed: None,
                    },
                    &mut |_, _| {},
                )
            };
            assert!(run().unwrap_err().to_string().contains("cannot be reused"));
            gpu.start_graph_session()?;
            assert_eq!(bits(&run()?.0)?, bits(&expected)?);
            let fresh = *gpu.graph_stats.as_ref().unwrap().lock().unwrap();
            assert_eq!((fresh.primers, fresh.captures, fresh.launches), (1, 0, 0));
            continue;
        }
        let resident = dev.clone_htod(&input.flatten_all()?.to_vec1::<f32>()?)?;
        let (reused, _) = experts.route_joined(
            &input,
            &router,
            2,
            SharedBranch {
                gpu: &gpu,
                weights,
                scales: &scales,
                mixed: Some(&resident),
            },
            &mut |_, _| {},
        )?;
        assert_eq!(bits(&reused)?, bits(&expected)?);
        let reused_stats = gpu.snapshot();
        assert_eq!(
            reused_stats.upload_bytes - after.upload_bytes,
            rows as u64 * 4
        );
        assert_eq!(
            reused_stats.mixed_reuse_bytes - after.mixed_reuse_bytes,
            payload
        );
        assert_eq!(
            reused_stats.mixed_reuse_batches - after.mixed_reuse_batches,
            1
        );
        let bad = dev.alloc_zeros::<f32>(1)?;
        assert!(experts
            .route_joined(
                &input,
                &router,
                2,
                SharedBranch {
                    gpu: &gpu,
                    weights,
                    scales: &scales,
                    mixed: Some(&bad)
                },
                &mut |_, _| {},
            )
            .is_err());
    }
    Ok(())
}
