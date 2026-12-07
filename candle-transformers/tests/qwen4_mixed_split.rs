use candle::quantized::{ggml_file::qtensor_from_ggml, gguf_file, GgmlDType, QMatMul, QTensor};
use candle::{Device, Result, Tensor};
use candle_transformers::models::qwen4::gguf_mixed::{
    ExpertBank, ExpertProjection, Limits, PartPin, Profile, RoutedProfile, Weights,
};
use gguf_file::Value;
use sha2::{Digest, Sha256};
use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

const IQ3: &[u8; 5044] = include_bytes!("../../tests/fixtures/qwen4/iq3_xxs_core.bin");
const IQ4: &[u8; 1308] = include_bytes!("../../tests/fixtures/qwen4/iq4_xs_core.bin");
const ROUTED: &[u8; 20880] = include_bytes!("../../tests/fixtures/qwen4/iq_routed_core.bin");
const PLE: &str = "per_layer_token_embd.weight";
const MTP: &str = "blk.1.nextn.enorm.weight";
const LIMITS: Limits = Limits {
    file_bytes: 64 * 1024,
    startup_bytes: 128 * 1024,
    decoded_row_bytes: 8 * 1024,
    packed_weight_bytes: 4 * 1024,
};
const PROFILE: Profile = Profile {
    text_blocks: 1,
    projection_block: 0,
    token: [2, 512],
    ple: [3, 4],
    ple_logical_rows: 2,
    qkv: [1, 512],
    experts: [2, 1, 512],
};

// This test binary has only one test. The sum of all requested heap bytes in
// the measured interval is a conservative upper bound on live buffers.
struct AllocationMeter;
static COUNT: AtomicBool = AtomicBool::new(false);
static BYTES: AtomicUsize = AtomicUsize::new(0);

fn record(size: usize) {
    if COUNT.load(Relaxed) {
        BYTES.fetch_add(size, Relaxed);
    }
}

// SAFETY: all allocations and releases are forwarded to the same allocator
// with their original layout. Counting neither changes layout nor allocates.
unsafe impl GlobalAlloc for AllocationMeter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: AllocationMeter = AllocationMeter;

struct Measure;

impl Measure {
    fn start() -> Self {
        BYTES.store(0, Relaxed);
        COUNT.store(true, Relaxed);
        Self
    }
}

impl Drop for Measure {
    fn drop(&mut self) {
        COUNT.store(false, Relaxed);
    }
}

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> std::io::Result<Self> {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(std::io::Error::other)?
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("candle-mixed-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&dir)?;
        Ok(Self(dir))
    }

    fn store(&self, main: &[u8], ple: &[u8]) -> std::io::Result<[PartPin; 2]> {
        let write = |name, bytes: &[u8]| -> std::io::Result<PartPin> {
            let path = self.0.join(name);
            std::fs::write(&path, bytes)?;
            Ok(PartPin {
                path,
                bytes: bytes.len() as u64,
                sha256: Sha256::digest(bytes).into(),
            })
        };
        Ok([write("text.gguf", main)?, write("ple.gguf", ple)?])
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        for leaf in ["text.gguf", "ple.gguf", "text.retained", "ple.retained"] {
            let _ = std::fs::remove_file(self.0.join(leaf));
        }
        let _ = std::fs::remove_dir(&self.0);
    }
}

#[derive(Clone, Copy)]
struct Witness {
    dtype: GgmlDType,
    width: usize,
    offset: usize,
}

impl Witness {
    fn weights(self) -> &'static [u8] {
        &ROUTED[self.offset..self.offset + self.width / 256 * self.dtype.type_size()]
    }

    fn oracle(self) -> (&'static [u8], &'static [u8]) {
        let start = self.offset + self.weights().len();
        let end = start + 1024;
        (
            &ROUTED[start..end],
            &ROUTED[end..end + 4 * (1 + self.width / 256)],
        )
    }

    fn inputs(self) -> Vec<f32> {
        let start = if self.width == 512 { 7720 } else { 10352 };
        ROUTED[start..start + 4 * self.width]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect()
    }

    fn bank(self) -> ExpertBank {
        ExpertBank {
            shape: [2, 1, self.width],
            dtype: self.dtype,
        }
    }
}

const IQ1_M: Witness = Witness {
    dtype: GgmlDType::Iq1M,
    width: 2048,
    offset: 0,
};
const IQ2_XXS: Witness = Witness {
    dtype: GgmlDType::Iq2Xxs,
    width: 2048,
    offset: 1508,
};
const IQ2_XS: Witness = Witness {
    dtype: GgmlDType::Iq2Xs,
    width: 2048,
    offset: 3096,
};
const IQ2_S: Witness = Witness {
    dtype: GgmlDType::Iq2S,
    width: 2048,
    offset: 4748,
};
const IQ3_S: Witness = Witness {
    dtype: GgmlDType::Iq3S,
    width: 512,
    offset: 6464,
};

fn part(index: u16, total: i32, weights: &[(&str, &QTensor)]) -> Result<Vec<u8>> {
    let index = Value::U16(index);
    let count = Value::U16(2);
    let total = Value::I32(total);
    let arch = Value::String("qwen4exp".into());
    let blocks = Value::U32(2);
    let nextn = Value::U32(1);
    let mut bytes = Cursor::new(Vec::new());
    gguf_file::write(
        &mut bytes,
        &[
            ("split.no", &index),
            ("split.count", &count),
            ("split.tensors.count", &total),
            ("general.architecture", &arch),
            ("qwen4exp.block_count", &blocks),
            ("qwen4exp.nextn_predict_layers", &nextn),
        ],
        weights,
    )?;
    Ok(bytes.into_inner())
}

fn fixture_parts(routed: Option<[Witness; 3]>) -> Result<(Vec<u8>, Vec<u8>)> {
    let token0 = [0x3f80u16, 0xc000, 0x3e80, 0x8000];
    let token1 = [0x4180u16, 0xbf00, 0x3fc0, 0];
    let expected_bf16 = |values: &[u16]| {
        values
            .iter()
            .flat_map(|&value| value.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let token = [token0.repeat(128), token1.repeat(128)].concat();
    let ple = [token0, token1, [0x7f80; 4]].concat();
    let from = |dtype, bytes: &[u8], shape: &[usize]| {
        qtensor_from_ggml(dtype, bytes, shape.to_vec(), &Device::Cpu)
    };
    let token = from(GgmlDType::BF16, &expected_bf16(&token), &PROFILE.token)?;
    let ple = from(GgmlDType::BF16, &expected_bf16(&ple), &PROFILE.ple)?;
    let mut block = [0u8; 210];
    block[..128].fill(0x99);
    block[128..192].fill(0xaa);
    block[192..208].fill(1);
    block[208..].copy_from_slice(&[0, 0x20]);
    let head = from(GgmlDType::Q6K, &block.repeat(4), &PROFILE.token)?;
    let qkv = from(GgmlDType::Iq4Xs, &IQ4[..272], &PROFILE.qkv)?;
    let mut expert = [0u8; 392];
    expert[196..].copy_from_slice(&IQ3[..196]);
    // Expert zero's nonfinite scale would fail a whole-bank import.
    expert[1] = 0x7c;
    // Write the valid packed bank, then insert an invalid scale
    // in its unused region. Split admission must never decode that region.
    let bank = |w: Witness| {
        let packed = w.weights();
        let mut data = vec![0; packed.len()];
        data.extend_from_slice(packed);
        from(w.dtype, &data, &w.bank().shape)
    };
    let down = if let Some([_, _, down]) = routed {
        bank(down)?
    } else {
        from(
            GgmlDType::Iq3Xxs,
            &[&IQ3[..196], &IQ3[..196]].concat(),
            &PROFILE.experts,
        )?
    };
    let mtp_bytes = vec![0xff; 512 * 4];
    let mtp = from(GgmlDType::F32, &mtp_bytes, &[512])?;
    let common = [
        ("token_embd.weight", &token),
        ("output.weight", &head),
        ("blk.0.attn_qkv_gate.weight", &qkv),
        ("blk.0.ffn_down_exps.weight", &down),
        (MTP, &mtp),
    ];
    if let Some([gate, up, _]) = routed {
        let gate = bank(gate)?;
        let up = bank(up)?;
        let mut tensors = common.to_vec();
        tensors.extend([
            ("blk.0.ffn_gate_exps.weight", &gate),
            ("blk.0.ffn_up_exps.weight", &up),
        ]);
        return Ok((part(0, 8, &tensors)?, part(1, 8, &[(PLE, &ple)])?));
    }
    let mut text = part(0, 6, &common)?;
    let directory = gguf_file::Directory::read_with_limits(
        &mut Cursor::new(&text),
        gguf_file::ContentReadLimits::default(),
    )?;
    let offset = (directory.tensor_data_offset
        + directory.tensor_infos["blk.0.ffn_down_exps.weight"].offset) as usize;
    text[offset..offset + expert.len()].copy_from_slice(&expert);
    Ok((text, part(1, 6, &[(PLE, &ple)])?))
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn check_packed_row(weight: QTensor, witness: Witness) -> Result<()> {
    let packed = witness.weights();
    assert_eq!(weight.dtype(), witness.dtype);
    assert_eq!(weight.data()?.as_ref(), packed);
    let (decode, dots) = witness.oracle();
    let words = |data: &[u8]| {
        data.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect::<Vec<_>>()
    };
    let decoded = weight
        .dequantize(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(
        bits(&decoded[..256]),
        words(decode),
        "{:?} block decode",
        witness.dtype
    );
    let cpu = &Device::Cpu;
    let x = Tensor::from_vec(witness.inputs(), (1, witness.width), cpu)?;
    let expect = words(dots);
    let matmul = QMatMul::from_qtensor(weight)?;
    assert!(matches!(matmul, QMatMul::QTensor(_)));
    let full = matmul
        .forward_ggml_q8_0(&x)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(bits(&full), expect[..1], "{:?} full row", witness.dtype);
    for (i, block) in packed.chunks_exact(witness.dtype.type_size()).enumerate() {
        let q = qtensor_from_ggml(witness.dtype, block, vec![1, 256], cpu)?;
        let out = QMatMul::from_qtensor(q)?
            .forward_ggml_q8_0(&x.narrow(1, i * 256, 256)?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(
            bits(&out),
            expect[i + 1..i + 2],
            "{:?} block {i}",
            witness.dtype
        );
    }
    assert!(qtensor_from_ggml(
        witness.dtype,
        &packed[..packed.len() - 1],
        vec![1, witness.width],
        cpu
    )
    .is_err());
    let err = QTensor::quantize(&x, witness.dtype).expect_err("import-only IQ");
    assert!(err.to_string().contains("encoding is unsupported"));
    Ok(())
}

fn check_routed_split(fixture: &Fixture, witnesses: [Witness; 3], text_digest: &str) -> Result<()> {
    let [gate, up, down] = witnesses;
    let profile = Profile {
        experts: down.bank().shape,
        ..PROFILE
    };
    let routed = RoutedProfile {
        gate: gate.bank(),
        up: up.bank(),
        down_dtype: down.dtype,
    };
    let (text, ple) = fixture_parts(Some(witnesses))?;
    assert_eq!(format!("{:x}", Sha256::digest(&text)), text_digest);
    assert_eq!(
        format!("{:x}", Sha256::digest(&ple)),
        "c92314bd0ad98417037e60f0f1b6ffa68ae86d796b2cb01bcf0daaa15505a80b"
    );
    let pins = fixture.store(&text, &ple)?;
    let disk = pins.iter().map(|p| p.bytes).sum::<u64>();
    let measure = Measure::start();
    let mut loaded = Weights::open_routed(&pins, profile, routed, LIMITS)?;
    let admission = loaded.read_counts();
    assert_eq!(admission.experts, 0);
    assert!(loaded.routed_expert(ExpertProjection::Gate, 2).is_err());
    assert_eq!(loaded.read_counts(), admission);
    for (role, witness) in [
        ExpertProjection::Gate,
        ExpertProjection::Up,
        ExpertProjection::Down,
    ]
    .into_iter()
    .zip(witnesses)
    {
        check_packed_row(loaded.routed_expert(role, 1)?, witness)?;
    }
    assert_eq!(loaded.read_counts().experts, 3);
    assert_eq!(loaded.read_counts().startup_bytes, admission.startup_bytes);
    drop(loaded);
    drop(measure);
    let heap = BYTES.load(Relaxed);
    assert!(disk <= LIMITS.file_bytes && admission.startup_bytes <= LIMITS.startup_bytes);
    assert!(heap <= 8 * 1024 * 1024, "{heap}");
    println!(
        "routed_roles={:?}/{:?}/{:?} disk={disk} startup={} cumulative_heap={heap}",
        gate.dtype, up.dtype, down.dtype, admission.startup_bytes
    );
    let wrong = RoutedProfile {
        gate: ExpertBank {
            dtype: GgmlDType::Iq3Xxs,
            ..routed.gate
        },
        ..routed
    };
    let error = Weights::open_routed(&pins, profile, wrong, LIMITS)
        .err()
        .expect("wrong role dtype");
    assert!(
        error.to_string().contains("ffn_gate_exps.weight"),
        "{error}"
    );
    // Fits the fixed head and QKV alone, but not the three selected banks as well.
    let tight = Limits {
        packed_weight_bytes: 1200,
        ..LIMITS
    };
    assert!(Weights::open_routed(&pins, profile, routed, tight).is_err());
    Ok(())
}

fn check_negative(fixture: &Fixture, text: &[u8], ple: &[u8], message: &str) -> Result<()> {
    let pins = fixture.store(text, ple)?;
    let error = Weights::open(&pins, PROFILE, LIMITS)
        .err()
        .expect("refused split");
    assert!(error.to_string().contains(message), "{error}");
    Ok(())
}

fn field(data: &[u8], name: &str) -> usize {
    data.windows(name.len())
        .position(|x| x == name.as_bytes())
        .expect("tensor field")
        + name.len()
}

#[test]
fn mixed_split_cpu_admission() -> Result<()> {
    let fixture = Fixture::new()?;
    let (text, ple) = fixture_parts(None)?;
    assert_eq!(
        format!("{:x}", Sha256::digest(&text)),
        "7b3d54572d092f96f58ee3e31865b1285f451bb9c6dd142f09706820970ea592"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(&ple)),
        "c96c8038ebab21c4bfaf87173949d63e50cebfbedd2e2bee720c563017032a3d"
    );
    let pins = fixture.store(&text, &ple)?;
    let disk = pins.iter().map(|p| p.bytes).sum::<u64>() + 2;
    assert!(disk <= LIMITS.file_bytes, "{disk}");

    let measure = Measure::start();
    let mut loaded = Weights::open(&pins, PROFILE, LIMITS)?;
    let startup = loaded.read_counts();
    assert!(startup.startup_bytes > disk - 2 && startup.startup_bytes <= LIMITS.startup_bytes);
    assert_eq!(
        (
            startup.token_rows,
            startup.ple_rows,
            startup.experts,
            startup.projections
        ),
        (0, 0, 0, 0)
    );
    for pin in &pins {
        std::fs::rename(&pin.path, pin.path.with_extension("retained"))?;
        std::fs::write(&pin.path, [0])?;
    }
    assert!(loaded.token_rows(&[0, 2]).is_err());
    assert!(loaded.ple_rows(&[0, 2]).is_err());
    assert!(loaded.expert(2).is_err());
    assert_eq!(loaded.read_counts(), startup);

    // Independently decoded BF16 bits from the pinned ggml to_float entry.
    let row0 = [0x3f800000, 0xc0000000, 0x3e800000, 0x80000000];
    let row1 = [0x41800000, 0xbf000000, 0x3fc00000, 0x00000000];
    assert_eq!(
        bits(&loaded.token_rows(&[1, 0, 1])?),
        [row1.repeat(128), row0.repeat(128), row1.repeat(128)].concat()
    );
    assert_eq!(
        bits(&loaded.ple_rows(&[1, 0, 1])?),
        [row1, row0, row1].concat()
    );

    let x = IQ3[1220..3268]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect::<Vec<_>>();
    let x = Tensor::from_vec(x, (1, 512), &Device::Cpu)?;
    let heads = [
        (
            loaded.output_head()?,
            GgmlDType::Q6K,
            vec![0xbe211c40, 0xbe211c40],
        ),
        (loaded.expert(1)?, GgmlDType::Iq3Xxs, vec![0xbdb11cd4]),
        (loaded.qkv_projection()?, GgmlDType::Iq4Xs, vec![0xbeca15ac]),
    ];
    for (weights, dtype, expected) in heads {
        assert_eq!(weights.dtype(), dtype);
        let projection = QMatMul::from_qtensor(weights)?;
        assert!(matches!(projection, QMatMul::QTensor(_)));
        let result = projection
            .forward_ggml_q8_0(&x)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(bits(&result), expected, "{dtype:?}");
    }
    let end = loaded.read_counts();
    assert_eq!(
        (end.token_rows, end.ple_rows, end.experts, end.projections),
        (3, 3, 1, 2)
    );
    assert_eq!(end.startup_bytes, startup.startup_bytes);
    drop(loaded);
    drop(measure);
    let allocated = BYTES.load(Relaxed);
    assert!(allocated <= 8 * 1024 * 1024, "{allocated}");
    println!(
        "fixture_disk_bytes={disk} startup_read_bytes={} cumulative_heap_bytes={allocated}",
        startup.startup_bytes
    );

    let mut pins = fixture.store(&text, &ple)?;
    pins[1].sha256[0] ^= 1;
    let error = Weights::open(&pins, PROFILE, LIMITS)
        .err()
        .expect("digest refusal");
    assert!(error.to_string().contains("SHA-256 mismatch"), "{error}");
    let mut wrong_dtype = text.clone();
    let token_type = field(&text, "token_embd.weight") + 4 + 16;
    wrong_dtype[token_type..token_type + 4].copy_from_slice(&1u32.to_le_bytes());
    check_negative(&fixture, &wrong_dtype, &ple, "requires BF16 and shape")?;
    let mut wrong_shape = text.clone();
    let token_width = field(&text, "token_embd.weight") + 4;
    wrong_shape[token_width..token_width + 8].copy_from_slice(&256u64.to_le_bytes());
    check_negative(&fixture, &wrong_shape, &ple, "requires BF16 and shape")?;
    let mut wrong_split = ple.clone();
    let split_value = field(&ple, "split.no") + 4;
    wrong_split[split_value..split_value + 2].copy_from_slice(&0u16.to_le_bytes());
    check_negative(&fixture, &text, &wrong_split, "unexpected split ordinal")?;
    let mut overlap = text.clone();
    let mtp_offset = field(&text, MTP) + 4 + 8 + 4;
    overlap[mtp_offset..mtp_offset + 8].copy_from_slice(&32u64.to_le_bytes());
    check_negative(&fixture, &overlap, &ple, MTP)?;
    check_negative(&fixture, &text[..text.len() - 1], &ple, MTP)?;
    let pins = fixture.store(&text, &ple)?;
    let tight = Limits {
        startup_bytes: pins[0].bytes + pins[1].bytes + 4,
        ..LIMITS
    };
    let error = Weights::open(&pins, PROFILE, tight)
        .err()
        .expect("I/O budget refusal");
    assert!(
        error.to_string().contains("startup read byte limit"),
        "{error}"
    );
    let tight = Limits {
        packed_weight_bytes: 195,
        ..LIMITS
    };
    let error = Weights::open(&pins, PROFILE, tight)
        .err()
        .expect("weight budget refusal");
    assert!(
        error.to_string().contains("packed weight byte limit"),
        "{error}"
    );
    check_routed_split(
        &fixture,
        [IQ1_M, IQ2_XXS, IQ3_S],
        "eb68511c25030fd274c7b72dcb2e256fe42317a18ad9751612c96d1aab0b2099",
    )?;
    check_routed_split(
        &fixture,
        [IQ2_XS, IQ2_S, IQ2_XXS],
        "4a4bbb80ab6ebadb2b85ac9d11777003f2f261c9a089e7dac7a2b831d2337769",
    )?;
    let root = fixture.0.clone();
    drop(fixture);
    assert!(!root.exists(), "scratch fixture was not released");
    Ok(())
}
