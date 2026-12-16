use super::*;
use candle::quantized::gguf_file::Directory;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, Cursor, Read, Seek, SeekFrom},
    path::PathBuf,
};

struct HeaderOnly {
    data: Cursor<Vec<u8>>,
    file_bytes: u64,
    read_bytes: u64,
}

impl Read for HeaderOnly {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let count = self.data.read(buf)?;
        self.read_bytes += count as u64;
        Ok(count)
    }
}

impl Seek for HeaderOnly {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        if let SeekFrom::End(delta) = from {
            let offset = self
                .file_bytes
                .checked_add_signed(delta)
                .ok_or_else(|| io::Error::other("bad fixture seek"))?;
            self.data.seek(SeekFrom::Start(offset))
        } else {
            self.data.seek(from)
        }
    }
}

#[test]
#[ignore = "requires two pinned headers; set CANDLE_QWEN4_GSQ_HEADER_DIR"]
fn gsq_rco_binds_complete_inventory_without_model_payloads() -> Result<()> {
    let directory = std::env::var_os("CANDLE_QWEN4_GSQ_HEADER_DIR")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("set CANDLE_QWEN4_GSQ_HEADER_DIR to the two retained headers"))?;
    let mut parts = Vec::new();
    let mut read_bytes = 0;
    let pins = gguf_gsq_rco::pins(&directory)?;
    for ((file, digest), pin) in [
        (
            "main.header",
            "c6cae00e0cb7e9beeebf26ef4a2594c0a865d6f9049b4c458a2c7b61900a0645",
        ),
        (
            "ple.header",
            "5a81afe35790442d5771a4440430edc8614cb3885cbf61c2213fb65753139759",
        ),
    ]
    .into_iter()
    .zip(&pins)
    {
        let path = directory.join(file);
        let data = std::fs::read(&path)?;
        assert_eq!(format!("{:x}", Sha256::digest(&data)), digest);
        let mut input = HeaderOnly {
            data: Cursor::new(data),
            file_bytes: pin.bytes,
            read_bytes: 0,
        };
        let header = Directory::read_with_limits(&mut input, gguf_split::DIRECTORY_LIMITS)?;
        assert_eq!(header.tensor_data_offset, input.data.get_ref().len() as u64);
        assert!(input.read_bytes <= header.tensor_data_offset);
        read_bytes += input.read_bytes;
        let mut spans = header.tensor_infos.values().collect::<Vec<_>>();
        spans.sort_unstable_by_key(|entry| entry.offset);
        let mut end = 0;
        for entry in spans {
            assert!(entry.offset >= end);
            end = entry
                .offset
                .checked_add(entry.packed_size()? as u64)
                .unwrap();
        }
        assert!(header.tensor_data_offset.checked_add(end).unwrap() <= pin.bytes);
        parts.push((File::open(path)?, header));
    }
    assert_eq!(
        parts
            .iter()
            .map(|(_, dir)| dir.tensor_infos.len())
            .sum::<usize>(),
        912
    );
    let startup = pins.iter().map(|pin| pin.bytes).sum::<u64>() + read_bytes;
    assert_eq!(gguf_gsq_rco::STARTUP_BYTES, 56_509_838_784);
    assert!(startup <= gguf_gsq_rco::STARTUP_BYTES);
    let mut parts = gguf_split::Parts::from_test_headers(parts);

    let required = "blk.0.ffn_down_exps.weight";
    let entry = parts[0].1.tensor_infos.remove(required).unwrap();
    assert!(parts.bind_gsq_rco().is_err());
    parts[0].1.tensor_infos.insert(required.into(), entry);
    let required = parts[0].1.tensor_infos.get_mut(required).unwrap();
    let original_type = std::mem::replace(&mut required.ggml_type, 12);
    assert!(parts.bind_gsq_rco().is_err());
    parts[0]
        .1
        .tensor_infos
        .get_mut("blk.0.ffn_down_exps.weight")
        .unwrap()
        .ggml_type = original_type;

    let mtp = "blk.40.nextn.hnorm.weight";
    let entry = parts[0].1.tensor_infos.get_mut(mtp).unwrap();
    let near_overflow = std::mem::replace(&mut entry.offset, u64::MAX - 31);
    assert!(parts.bind_gsq_rco().is_err());
    parts[0].1.tensor_infos.get_mut(mtp).unwrap().offset = near_overflow;
    assert!(!parts.is_gsq_rco());
    assert_eq!(parts.expert_staging_bytes(2_000_000), 2_000_000);
    let bindings = parts.bind_gsq_rco()?;
    assert_eq!(
        parts.expert_staging_bytes(2_000_000),
        bindings.largest_expert_bytes
    );
    assert_eq!(parts.expert_staging_bytes(128), 128);
    assert_eq!(bindings.blocks, 40);
    assert_eq!(bindings.largest_expert_bytes, 1_351_680);
    assert_eq!(bindings.layer_expert_bytes[..2], [991_232, 729_088]);
    assert_eq!(
        bindings.layer_expert_bytes.iter().copied().max(),
        Some(bindings.largest_expert_bytes)
    );

    let table_dir = &parts[1].1;
    let entry = &table_dir.tensor_infos[gguf_split::TABLE];
    let (rows, width) = entry.shape.dims2()?;
    let table = gguf_split::Table {
        part: 1,
        offset: table_dir.tensor_data_offset + entry.offset,
        rows,
        width,
        bf16: true,
    };
    #[cfg(target_pointer_width = "64")]
    check_long_context_plans(&mut parts, &table, &bindings)?;
    let limits = Limits {
        max_tokens: 128,
        max_chunk_tokens: 6,
        max_bytes: 5 * 1024 * 1024 * 1024,
    };
    let mut plan = SplitPlan::locate(&parts, &table, limits, Some(&bindings))?;
    assert!(plan
        .reserve_cache(cache::GSQ_RCO_BUDGET, Some(&bindings))
        .is_err());
    assert_eq!(plan.decoder.selected_expert_bytes, 6 * 8 * 1_351_680);
    assert_eq!(plan.rows.max_decoded_bytes, 6 * 16 * 128 * size_of::<f32>());
    let (memory, interval) = memory::admit(
        &parts,
        plan.decoder,
        plan.memory,
        &plan.hash,
        plan.hash_limits,
        &plan.rows,
        &plan.ple,
    )?;
    assert_eq!(interval, 4);
    let total = plan.head.total_memory(memory)?;
    assert!(total.required_bytes <= limits.max_bytes);
    assert!(memory::admit(
        &parts,
        plan.decoder,
        MemoryLimits {
            max_bytes: memory.required_bytes - 1,
            ..plan.memory
        },
        &plan.hash,
        plan.hash_limits,
        &plan.rows,
        &plan.ple
    )
    .is_err());
    let (reader, ()) = gguf_ple_rows::RowReader::from_split(
        &mut parts,
        Some(table),
        plan.hash,
        plan.hash_limits,
        plan.rows,
        |_, _| Ok(()),
    )?;
    assert_eq!(reader.layout().row_width(), 128);
    println!("verified required=882 mtp=30 blocks=40 header_bytes={read_bytes} projected_startup_bytes={startup} selected_expert_bytes={} memory={total:?}", plan.decoder.selected_expert_bytes);
    Ok(())
}

// This only reads directory metadata. A fitting plan still needs a bounded
// real prompt, and larger planning ceilings never allocate a session.
#[cfg(target_pointer_width = "64")]
fn check_long_context_plans(
    parts: &mut gguf_split::Parts,
    table: &gguf_split::Table,
    bindings: &gguf_gsq_rco::Bindings,
) -> Result<()> {
    for context in [32_768, 65_536, 131_072, 262_144] {
        for cached in [false, true] {
            // Only the ten QSA layers store 2 x 256 values per K and V.
            let saving = context * 10 * 2 * 2 * 256 * (size_of::<f32>() - size_of::<half::f16>());
            let estimate_at = |parts: &gguf_split::Parts,
                               max_bytes,
                               checkpoint,
                               max_tokens,
                               max_chunk_tokens|
             -> Result<usize> {
                let limits = Limits {
                    max_tokens,
                    max_chunk_tokens,
                    max_bytes,
                };
                limits.validate_generation(max_tokens - 32, 32)?;
                let mut plan = SplitPlan::locate(parts, table, limits, Some(bindings))?;
                let budget = if cached {
                    plan.reserve_cache(max_bytes, Some(bindings))?.1
                } else {
                    0
                };
                let (prefix, _) = memory::admit(
                    parts,
                    plan.decoder,
                    plan.memory,
                    &plan.hash,
                    plan.hash_limits,
                    &plan.rows,
                    &plan.ple,
                )?;
                let mut total = plan.head.total_memory(prefix)?;
                if checkpoint {
                    assert!(!cached);
                    total = checkpoint_memory(total, limits)?;
                }
                memory::sum(&[total.required_bytes, budget, budget])
            };
            let estimate = |parts: &gguf_split::Parts, budget, checkpoint| {
                estimate_at(parts, budget, checkpoint, context, 64)
            };
            parts.kv_storage = KvStorage::F32;
            if !cached && context == 32_768 {
                // The forced-resident comparison changes the work chunk, never the KV page.
                for chunk in [64, 128, 256, 512, MAX_CUDA_PREFILL] {
                    let bytes = estimate_at(parts, 8 << 30, false, 6144, chunk)?;
                    assert!(estimate_at(parts, bytes - 1, false, 6144, chunk).is_err());
                    println!("gsq_prefill context=6144 chunk={chunk} bytes={bytes}");
                }
            }
            let required = estimate(parts, 64 << 30, false)?;
            assert_eq!(estimate(parts, required, false)?, required);
            assert!(estimate(parts, required - 1, false).is_err());
            let fits = estimate(parts, 8 << 30, false).is_ok();
            assert_eq!(fits, required <= 8 << 30);
            assert_eq!(fits, context <= 65_536 || (!cached && context == 131_072));
            if !cached {
                let shared = estimate(parts, 64 << 30, true)?;
                assert!(shared > required);
                assert_eq!(estimate(parts, shared, true)?, shared);
                assert!(estimate(parts, shared - 1, true).is_err());
                assert_eq!(
                    estimate(parts, 8 << 30, true).is_ok(),
                    context <= MAX_RESIDENT_CONTEXT
                );
                println!("gsq_checkpoint context={context} bytes={shared}");
                parts.kv_storage = KvStorage::F16;
                let compact = shared - saving;
                assert_eq!(estimate(parts, compact, true)?, compact);
                assert!(estimate(parts, compact - 1, true).is_err());
                assert_eq!(
                    estimate(parts, 8 << 30, true).is_ok(),
                    context <= MAX_RESIDENT_CONTEXT
                );
                println!("gsq_f16_checkpoint context={context} bytes={compact}");
                parts.kv_storage = KvStorage::Q8_0;
                let packed = shared - context * 10 * 2 * 2 * (256 / 32) * (128 - 34);
                assert_eq!(estimate(parts, packed, true)?, packed);
                assert!(estimate(parts, packed - 1, true).is_err());
                assert_eq!(estimate(parts, 8 << 30, true)?, packed);
                println!("gsq_q8_checkpoint context={context} bytes={packed}");
            }
            parts.kv_storage = KvStorage::F16;
            let compact = required - saving;
            assert_eq!(estimate(parts, compact, false)?, compact);
            assert!(estimate(parts, compact - 1, false).is_err());
            assert_eq!(
                estimate(parts, 8 << 30, false).is_ok(),
                context <= MAX_RESIDENT_CONTEXT
            );
            parts.kv_storage = KvStorage::F32;
            println!("gsq_plan context={context} chunk=64 cached={cached} bytes={required} fits_8gib={fits}");
        }
    }
    Ok(())
}
