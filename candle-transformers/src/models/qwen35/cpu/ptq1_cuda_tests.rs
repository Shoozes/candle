use super::*;
use crate::models::qwen35::admission::AdmissionLimits;
use candle::{quantized::QStorage, Module};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

#[test]
#[ignore = "requires a CUDA device"]
fn ptq1_cuda_packed_components() -> Result<()> {
    let gpu = Device::new_cuda(0)?;
    let weights = (0..5 * 256)
        .map(|i| ((i * 17 + i / 31) % 53) as f32 / 19.0 - 1.2)
        .collect::<Vec<_>>();
    let packed = QTensor::quantize(
        &Tensor::from_vec(weights, (5, 256), &Device::Cpu)?,
        GgmlDType::PTQ1_0,
    )?;
    let cuda = QTensor::new(
        QStorage::from_data(packed.data()?, &gpu, GgmlDType::PTQ1_0)?,
        (5, 256),
    )?;
    assert_eq!(cuda.data()?.as_ref(), packed.data()?.as_ref());
    let ids = Tensor::from_slice(&[4u32, 0, 4, 2], 4, &Device::Cpu)?;
    assert_eq!(
        cuda.embedding(&ids)?.to_vec2::<f32>()?,
        packed.embedding(&ids)?.to_vec2::<f32>()?
    );
    let bad_ids = Tensor::from_slice(&[5u32], 1, &gpu)?;
    assert!(cuda.embedding(&bad_ids).is_err());
    let lhs = (0..4 * 256)
        .map(|i| ((i * 23 + i / 19) % 127) as f32 / 64.0 - 1.0)
        .collect::<Vec<_>>();
    let cpu_x = Tensor::from_vec(lhs, (2, 2, 256), &Device::Cpu)?;
    let gpu_x = cpu_x.to_device(&gpu)?;
    let cpu_mat = QMatMul::QTensor(Arc::new(packed));
    let cuda_mat = QMatMul::QTensor(Arc::new(cuda));
    let mixed = cpu_mat.forward(&gpu_x).unwrap_err();
    assert!(
        mixed.to_string().contains("requires CUDA weights"),
        "{mixed}"
    );
    assert!(cuda_mat.forward(&cpu_x).is_err());
    let other = Device::new_cuda(0)?;
    let other_x = cpu_x.to_device(&other)?;
    let mixed = cuda_mat.forward(&other_x).unwrap_err();
    assert!(
        mixed.to_string().contains("on the same CUDA device"),
        "{mixed}"
    );
    for (expected, actual) in [
        (cpu_mat.forward(&cpu_x)?, cuda_mat.forward(&gpu_x)?),
        (
            cpu_mat.forward_ggml_q8_0(&cpu_x)?,
            cuda_mat.forward_ggml_q8_0(&gpu_x)?,
        ),
    ] {
        assert_eq!(expected.dims(), actual.dims());
        let expected = expected.flatten_all()?.to_vec1::<f32>()?;
        let actual = actual.flatten_all()?.to_vec1::<f32>()?;
        assert!(expected
            .iter()
            .zip(actual)
            .all(|(a, b)| (a - b).abs() <= 1e-5));
    }
    println!(
        "ptq1_cuda packed lookup, index rejection, device admission and batched matmul passed"
    );
    Ok(())
}

const VOCAB: usize = 248_320;
const MODEL_BYTES: u64 = 429_183_456;
const MODEL_SHA256: &str = "36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa";
const CPU_LOGITS_SHA256: &str = "970084f843c42e0654617aa460f269d231fd30acbfc666b3a20f789d6efaa7b5";

fn packed_readback(model: &CpuModel, artifact: &mut Artifact) -> Result<()> {
    let QMatMul::QTensor(head) = &model.output.weight else {
        bail!("PTQ1_0 CUDA output head expanded to dense weights")
    };
    assert!(Arc::ptr_eq(head, &model.embedding));
    let mut tensors = BTreeMap::<String, &QTensor>::new();
    tensors.insert(hadamard::EMBEDDING.into(), &model.embedding);
    fn bind<'a>(
        tensors: &mut BTreeMap<String, &'a QTensor>,
        prefix: &str,
        projections: &[(&str, &'a Projection)],
    ) -> Result<()> {
        for (suffix, projection) in projections {
            let QMatMul::QTensor(tensor) = &projection.weight else {
                bail!("{prefix}.{suffix} expanded to dense weights")
            };
            assert!(projection.transform.is_some());
            assert!(tensors
                .insert(format!("{prefix}.{suffix}"), tensor)
                .is_none());
        }
        Ok(())
    }
    for (index, layer) in model.layers.iter().enumerate() {
        let prefix = format!("blk.{index}");
        bind(
            &mut tensors,
            &prefix,
            &[
                ("ffn_gate.weight", &layer.gate),
                ("ffn_up.weight", &layer.up),
                ("ffn_down.weight", &layer.down),
            ],
        )?;
        let mixer: &[(&str, &Projection)] = match &layer.mixer {
            Mixer::Recurrent(r) => &[
                ("attn_qkv.weight", &r.qkv),
                ("attn_gate.weight", &r.z),
                ("ssm_out.weight", &r.out),
            ],
            Mixer::Attention(a) => &[
                ("attn_q.weight", &a.q),
                ("attn_k.weight", &a.k),
                ("attn_v.weight", &a.v),
                ("attn_output.weight", &a.out),
            ],
        };
        bind(&mut tensors, &prefix, mixer)?;
    }
    assert_eq!(tensors.len(), 151);
    assert!(artifact
        .tensors
        .iter()
        .filter(|(_, info)| info.dtype == GgmlDType::PTQ1_0)
        .map(|(name, _)| name)
        .eq(tensors.keys()));
    let mut pointers = BTreeSet::new();
    let mut bytes = 0u64;
    let mut chunk = vec![0; 1024 * 1024];
    for (name, tensor) in tensors {
        let info = &artifact.tensors[&name];
        let (offset, len) = (info.byte_start, info.byte_len);
        assert_eq!(tensor.dtype(), GgmlDType::PTQ1_0, "{name}");
        assert!(
            tensor.device().same_device(&model.embedding.device()),
            "{name}"
        );
        assert!(tensor.device().is_cuda(), "{name}");
        assert_eq!(tensor.shape().dims(), info.shape, "{name}");
        assert_eq!(tensor.storage_size_in_bytes() as u64, len, "{name}");
        let pointer = tensor.device_ptr()? as usize;
        assert!(pointer != 0 && pointers.insert(pointer), "{name}");
        let data = tensor.data()?;
        let file = artifact.file();
        file.seek(SeekFrom::Start(offset))?;
        for observed in data.chunks(chunk.len()) {
            file.read_exact(&mut chunk[..observed.len()])?;
            assert!(
                observed == &chunk[..observed.len()],
                "{name} GPU payload differs"
            );
        }
        bytes += len;
    }
    assert_eq!(bytes, 411_271_168);
    println!(
        "packed_vram tensors={} bytes={bytes} one_tied_head=true readback_match=true",
        pointers.len()
    );
    Ok(())
}

fn trace(model: &mut HybridGpuModel) -> Result<[Vec<f32>; 3]> {
    assert_eq!(model.position(), 0);
    let prefill = model.prefill(&[791, 4058, 315, 9826])?;
    assert_eq!(model.position(), 4);
    let step1 = model.decode(374)?;
    let step2 = model.decode(220)?;
    assert_eq!(model.position(), 6);
    Ok([prefill, step1, step2])
}

fn compare(step: usize, actual: &[f32], cpu: &[f32]) {
    assert_eq!(actual.len(), VOCAB);
    assert!(actual.iter().chain(cpu).all(|v| v.is_finite()));
    let mut ids = (0..VOCAB).collect::<Vec<_>>();
    let score = |a: usize, b: usize| cpu[b].total_cmp(&cpu[a]).then(a.cmp(&b));
    ids.select_nth_unstable_by(10, |&a, &b| score(a, b));
    ids[..10].sort_unstable_by(|&a, &b| score(a, b));
    let actual_top = (0..VOCAB)
        .max_by(|&a, &b| actual[a].total_cmp(&actual[b]).then(b.cmp(&a)))
        .unwrap();
    let log_sum_exp = |row: &[f32], best: usize| {
        let max = f64::from(row[best]);
        max + row
            .iter()
            .map(|&val| (f64::from(val) - max).exp())
            .sum::<f64>()
            .ln()
    };
    let gap = log_sum_exp(actual, actual_top) - log_sum_exp(cpu, ids[0]);
    let top10 = ids[..10]
        .iter()
        .map(|&i| (f64::from(actual[i]) - f64::from(cpu[i]) - gap).abs())
        .fold(0.0_f64, f64::max);
    let raw_max = actual
        .iter()
        .zip(cpu)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    let exact = actual
        .iter()
        .zip(cpu)
        .filter(|(x, y)| x.to_bits() == y.to_bits())
        .count();
    println!("parity step={step} cpu_top={} cuda_top={actual_top} top10_logprob_max={top10:.9} raw_logit_max={raw_max:.9} bit_identical={exact}/{VOCAB}", ids[0]);
    assert!(actual_top == ids[0] && top10 <= 0.05);
}

#[test]
#[ignore = "requires pinned Bonsai 2 2B PTQ1_0, retained CPU logits and a bounded CUDA Job"]
fn pinned_bonsai2_cuda_parity_and_vram() -> Result<()> {
    let required = |key| {
        std::env::var(key)
            .map(PathBuf::from)
            .map_err(|err| candle::Error::Msg(format!("set {key}: {err}")))
    };
    let path = required("BONSAI_2_GGUF")?;
    let cpu = required("BONSAI_2_CUDA_CPU_LOGITS")?;
    assert_eq!(std::fs::metadata(&path)?.len(), MODEL_BYTES);
    assert_eq!(std::fs::metadata(&cpu)?.len(), (3 * VOCAB * 4) as u64);
    let cpu = std::fs::read(cpu)?;
    assert_eq!(format!("{:x}", Sha256::digest(&cpu)), CPU_LOGITS_SHA256);
    let mut artifact = Artifact::open(
        &path,
        MODEL_SHA256,
        AdmissionLimits {
            max_file_bytes: MODEL_BYTES,
            max_header_bytes: 12 * 1024 * 1024,
            max_tensors: 320,
            max_metadata: 128,
            max_string_bytes: 1024 * 1024,
            max_array_elements: 1024 * 1024,
            max_layers: 24,
            max_tensor_bytes: 112 * 1024 * 1024,
            max_total_tensor_bytes: MODEL_BYTES,
        },
    )?;
    let device = Device::new_cuda(0)?;
    let cuda = device.as_cuda_device()?;
    let free = || -> Result<usize> {
        device.synchronize()?;
        Ok(cuda
            .cuda_stream()
            .context()
            .mem_get_info()
            .map_err(candle::Error::wrap)?
            .0)
    };
    let before = free()?;
    let mut model = HybridGpuModel::load(&mut artifact, 32, 64 * 1024 * 1024, &device)?;
    let loaded = free()?;
    println!("vram_free before={before} loaded={loaded}");
    let first = trace(&mut model)?;
    model.reset();
    let replay = trace(&mut model)?;
    assert!(first
        .iter()
        .flatten()
        .zip(replay.iter().flatten())
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    println!("cuda_reset_exact=true steps=3");
    packed_readback(&model.inner, &mut artifact)?;
    for (step, logits) in cpu.chunks_exact(4 * VOCAB).enumerate() {
        let logits = logits
            .chunks_exact(4)
            .map(|value| f32::from_le_bytes(value.try_into().unwrap()))
            .collect::<Vec<_>>();
        compare(step, &first[step], &logits);
    }
    let after_replay = free()?;
    drop(model);
    println!(
        "vram_free after_replay={after_replay} after_drop={}",
        free()?
    );
    Ok(())
}
