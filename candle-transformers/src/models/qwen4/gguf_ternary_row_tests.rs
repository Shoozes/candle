use super::{Location, Projection};
use candle::quantized::{
    gguf_file::{self, ContentReadLimits, Directory},
    GgmlDType, QMatMul, QTensor,
};
use candle::{DType, Device, Error, Result, Tensor};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::Cursor,
    path::{Path, PathBuf},
    sync::Arc,
};

const NAME: &str = "blk.39.ffn_down_exps.weight";
const WIDTH: usize = 512;

fn row_packet() -> Result<PathBuf> {
    std::env::var_os("CANDLE_QWEN4_TERNARY_ROW")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("CANDLE_QWEN4_TERNARY_ROW is missing"))
}

fn open_row(path: &Path) -> Result<Vec<(File, Directory)>> {
    let mut file = File::open(path)?;
    let directory = Directory::read_with_limits(&mut file, ContentReadLimits::default())?;
    Ok(vec![(file, directory)])
}

#[test]
#[ignore = "needs the sealed one-row Qwen4 BF16/Prism PTQ1_0 oracle packet"]
fn qwen4_ternary_routed_down_row() -> Result<()> {
    let packet = row_packet()?;
    let read = |name| std::fs::read(packet.join(name)).map_err(Error::from);
    let weight_bytes = read("weight.bf16le")?;
    let activation_bytes = read("input.bf16le")?;
    assert_eq!(weight_bytes.len(), WIDTH * 2);
    assert_eq!(activation_bytes.len(), WIDTH * 2);
    let weight = Tensor::from_raw_buffer(&weight_bytes, DType::BF16, &[1, 1, WIDTH], &Device::Cpu)?;
    let activation =
        Tensor::from_raw_buffer(&activation_bytes, DType::BF16, &[1, WIDTH], &Device::Cpu)?
            .to_dtype(DType::F32)?;
    let q = QTensor::quantize(&weight.to_dtype(DType::F32)?, GgmlDType::PTQ1_0)?;
    let expected = read("expected.ptq1")?;
    assert_eq!(q.data()?.as_ref(), expected);
    assert_eq!(q.storage_size_in_bytes(), 112);
    let mut candidate = Cursor::new(Vec::new());
    gguf_file::write(&mut candidate, &[], &[(NAME, &q)])?;
    let candidate = candidate.into_inner();
    assert_eq!(candidate, read("row.gguf")?);

    let mut parts = open_row(&packet.join("row.gguf"))?;
    let location = Location::find(&parts, NAME.into(), GgmlDType::PTQ1_0, &[1, 1, WIDTH])?;
    assert!(location
        .read_routed(&mut parts, 0)
        .unwrap_err()
        .to_string()
        .contains("unsupported expert format"));
    assert!(location.read_routed_down(&mut parts, 1).is_err());
    let reopened = location.read_routed_down(&mut parts, 0)?;
    assert_eq!(reopened.data()?.as_ref(), expected);
    let dequant: Vec<_> = reopened
        .dequantize(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(dequant, read("expected.f32le")?);

    // Use exactly the variant the real routed down branch builds. It dispatches
    // QTensor's packed CPU op even when the generic dequantization flag is set.
    let projection = Projection::gguf(reopened);
    let Projection::Gguf(QMatMul::QTensor(native)) = &projection else {
        panic!("routed down did not select the packed QTensor CPU op");
    };
    assert!(native.device().is_cpu());
    assert_eq!(native.dtype(), GgmlDType::PTQ1_0);
    assert_eq!(native.storage_size_in_bytes(), 112);
    let value = projection.forward(&activation)?.to_vec2::<f32>()?[0][0];
    assert_eq!(value.to_le_bytes().as_slice(), read("dot.f32le")?);
    let dense = activation.matmul(&native.dequantize(&Device::Cpu)?.t()?)?;
    assert_ne!(dense.to_vec2::<f32>()?[0][0].to_bits(), value.to_bits());
    assert_eq!(native.data()?.as_ref(), expected);

    let mut broken = open_row(&packet.join("nonfinite-scale.gguf"))?;
    let location = Location::find(&broken, NAME.into(), GgmlDType::PTQ1_0, &[1, 1, WIDTH])?;
    assert!(location
        .read_routed_down(&mut broken, 0)
        .unwrap_err()
        .to_string()
        .contains("invalid PTQ1_0 data"));
    let baseline = QTensor::quantize(&weight.to_dtype(DType::F32)?, GgmlDType::BF16)?;
    let mut baseline_container = Cursor::new(Vec::new());
    gguf_file::write(&mut baseline_container, &[], &[(NAME, &baseline)])?;
    println!(
        "qwen4_ptq1 layer=39 expert=90 row=0 values={WIDTH} cpu_packed=true \
         bf16_payload_bytes={} ptq1_payload_bytes={} bf16_gguf_bytes={} ptq1_gguf_bytes={} \
         ptq1_sha256={:x} gguf_sha256={:x} dot_bits=0x{:08x}",
        baseline.storage_size_in_bytes(),
        expected.len(),
        baseline_container.position(),
        candidate.len(),
        Sha256::digest(&expected),
        Sha256::digest(&candidate),
        value.to_bits(),
    );
    Ok(())
}

#[test]
#[ignore = "needs the generated checked hard-trit PTQ1_0 row"]
fn qwen4_ternary_routed_down_row_selected() -> Result<()> {
    let packet = row_packet()?.join("selected");
    let read = |name| std::fs::read(packet.join(name)).map_err(Error::from);
    let mut parts = open_row(&packet.join("row.gguf"))?;
    let location = Location::find(&parts, NAME.into(), GgmlDType::PTQ1_0, &[1, 1, WIDTH])?;
    let weight = location.read_routed_down(&mut parts, 0)?;
    let expected = read("expected.ptq1")?;
    assert_eq!(weight.storage_size_in_bytes(), 112);
    assert_eq!(weight.data()?.as_ref(), expected);
    let decoded: Vec<_> = weight
        .dequantize(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(decoded, read("expected.f32le")?);

    let input = read("input.f32le")?;
    let input = Tensor::from_raw_buffer(&input, DType::F32, &[1, WIDTH], &Device::Cpu)?;
    let nearest = Projection::gguf(location.read_routed_down(&mut parts, 0)?);
    assert!(matches!(nearest, Projection::Gguf(QMatMul::QTensor(_))));
    let weight = Arc::new(weight);
    let away = Projection::TernaryDown(Arc::clone(&weight));
    let mut dots = Vec::new();
    for projection in [nearest, away] {
        dots.extend(projection.forward(&input)?.to_vec2::<f32>()?[0][0].to_le_bytes());
    }
    assert_ne!(dots[..4], dots[4..]);
    assert_eq!(dots, read("dot.f32le")?);
    assert_eq!(weight.data()?.as_ref(), expected);

    // Isolate the reciprocal boundary so larger dot terms cannot absorb it.
    let mut parts = open_row(&packet.join("reciprocal.gguf"))?;
    let location = Location::find(&parts, NAME.into(), GgmlDType::PTQ1_0, &[1, 1, WIDTH])?;
    let nearest = Projection::gguf(location.read_routed_down(&mut parts, 0)?);
    let away = Projection::TernaryDown(Arc::new(location.read_routed_down(&mut parts, 0)?));
    let input = read("reciprocal-input.f32le")?;
    let input = Tensor::from_raw_buffer(&input, DType::F32, &[1, WIDTH], &Device::Cpu)?;
    let nearest_value = nearest.forward(&input)?.to_vec2::<f32>()?[0][0];
    let away_value = away.forward(&input)?.to_vec2::<f32>()?[0][0];
    assert_eq!(
        [nearest_value.to_bits(), away_value.to_bits()],
        [0, 0x3b1ac000]
    );
    assert_eq!(
        [nearest_value.to_le_bytes(), away_value.to_le_bytes()].concat(),
        read("reciprocal-dot.f32le")?
    );
    println!(
        "qwen4_ptq1_reciprocal nearest=0x{:08x} ordinary=0x{:08x}",
        nearest_value.to_bits(),
        away_value.to_bits()
    );
    println!(
        "qwen4_ptq1_selected values={WIDTH} packed_bytes={} ptq1_sha256={:x} dot_le={dots:02x?}",
        expected.len(),
        Sha256::digest(&expected),
    );
    Ok(())
}
