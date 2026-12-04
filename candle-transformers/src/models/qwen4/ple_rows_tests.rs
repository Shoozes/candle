use super::*;
use crate::models::qwen4::ngram;
use serde_json::json;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const PREFIX: &str = "layer.ple.ngram_embedding.";
const ROW_BYTES: usize = 4;

fn tiny_layout() -> Layout {
    Layout::new(
        ngram::Config {
            vocab_size: 32,
            eos_token_id: 1,
            ngram_size: 2,
            heads_per_ngram: 1,
            row_width: 2,
            padded_rows: 22,
            shard_count: 11,
        },
        ngram::Constants {
            multipliers: vec![3, 5],
            head_vocab_sizes: vec![21],
            head_offsets: vec![0],
        },
        ngram::Limits {
            max_ngram_size: 2,
            max_heads: 1,
            max_shards: 11,
            max_row_width: 2,
            max_chunk_tokens: 8,
            max_output_ids: 8,
        },
    )
    .unwrap()
}

fn limits() -> Limits {
    Limits {
        max_header_bytes: 1024,
        max_batch_bytes: 8 * ROW_BYTES,
    }
}

fn row(row: u16) -> [u8; ROW_BYTES] {
    let [a, b] = (0x7f81 + row).to_le_bytes();
    let [c, d] = (0x8000 + row).to_le_bytes();
    [a, b, c, d]
}

fn expected(rows: &[u64]) -> Vec<u8> {
    rows.iter().flat_map(|&index| row(index as u16)).collect()
}

struct Fixture {
    root: PathBuf,
    paths: [PathBuf; 3],
    alternate: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "candle-qwen4-rows-{}-{nonce}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let fixture = Self {
            paths: [
                root.join("part-z"),
                root.join("part-a"),
                root.join("part-m"),
            ],
            alternate: root.join("alternate"),
            root,
        };
        fixture.write_part(0, &[10, 1, 2]);
        fixture.write_part(1, &[6, 0, 9]);
        fixture.write_part(2, &[5, 4, 8, 3, 7]);
        fixture
    }

    fn write_part(&self, part: usize, indices: &[u16]) {
        let mut header = serde_json::Map::new();
        let mut payload = b"unrelated"[..8].to_vec();
        header.insert("__metadata__".to_owned(), json!({"fixture": "tiny PLE"}));
        header.insert(
            "other".to_owned(),
            json!({"dtype":"I64","shape":[1],"data_offsets":[0,8]}),
        );
        for &index in indices {
            let start = payload.len();
            payload.extend_from_slice(&row(index * 2));
            payload.extend_from_slice(&row(index * 2 + 1));
            header.insert(
                format!("{PREFIX}shard_{index}.weight"),
                json!({
                    "dtype": "BF16", "shape": [2, 2], "data_offsets": [start, payload.len()]
                }),
            );
        }
        let header = serde_json::to_vec(&header).unwrap();
        self.write_raw(part, &header, &payload);
    }

    fn write_raw(&self, part: usize, header: &[u8], payload: &[u8]) {
        let mut raw = (header.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(header);
        raw.extend_from_slice(payload);
        fs::write(&self.paths[part], raw).unwrap();
    }

    fn modify_header(&self, modify: impl FnOnce(&mut serde_json::Value)) {
        let raw = fs::read(&self.paths[0]).unwrap();
        let data_start = 8 + u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let mut header = serde_json::from_slice(&raw[8..data_start]).unwrap();
        modify(&mut header);
        self.write_raw(0, &serde_json::to_vec(&header).unwrap(), &raw[data_start..]);
    }

    fn open<'a>(&self, layout: &'a Layout) -> Result<RowReader<'a>> {
        RowReader::open(layout, PREFIX, &self.paths, limits())
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        for path in self.paths.iter().chain(std::iter::once(&self.alternate)) {
            if let Err(error) = fs::remove_file(path) {
                if error.kind() != io::ErrorKind::NotFound && !std::thread::panicking() {
                    panic!("fixture file {} did not close: {error}", path.display());
                }
            }
        }
        let result = fs::remove_dir(&self.root);
        if !std::thread::panicking() {
            result.unwrap();
        }
    }
}

#[test]
fn qwen4_rows_preserve_bf16_bits_and_request_order_across_numeric_shards() {
    let fixture = Fixture::new();
    let layout = tiny_layout();
    let mut reader = fixture.open(&layout).unwrap();
    // Last row of one shard, first of the next, a duplicate, and shard 10.
    let rows = [1, 2, 20, 4, 1, 3, 5];
    assert_eq!(reader.stats(), ReadStats::default());
    for repeat in 1..=2 {
        let result = reader.read_rows(&rows).unwrap();
        assert_eq!(result, expected(&rows));
        assert_eq!(result.len(), rows.len() * ROW_BYTES);
        assert_eq!(
            reader.stats(),
            ReadStats {
                row_reads: repeat * rows.len() as u64,
                payload_bytes: repeat * result.len() as u64,
            }
        );
    }
}

#[test]
fn qwen4_rows_reject_padding_and_overbudget_batches_before_io() {
    let fixture = Fixture::new();
    let layout = tiny_layout();
    let mut reader = fixture.open(&layout).unwrap();
    assert!(reader.read_rows(&[]).unwrap().is_empty());
    assert!(reader
        .read_rows(&[0, 21])
        .unwrap_err()
        .to_string()
        .contains("padding"));
    assert!(reader
        .read_rows(&[0; 9])
        .unwrap_err()
        .to_string()
        .contains("batch byte limit"));
    assert_eq!(reader.stats(), ReadStats::default());
    assert_eq!(reader.read_rows(&[2; 8]).unwrap(), expected(&[2; 8]));
}

#[test]
fn qwen4_rows_reject_incomplete_and_duplicate_shards() {
    let fixture = Fixture::new();
    let layout = tiny_layout();
    let error = RowReader::open(&layout, PREFIX, &fixture.paths[..2], limits()).unwrap_err();
    assert!(error.to_string().contains("missing shard 3"));
    fixture.write_part(2, &[5, 4, 8, 3, 1]);
    assert!(fixture
        .open(&layout)
        .unwrap_err()
        .to_string()
        .contains("duplicate shard 1"));
}

#[test]
fn qwen4_rows_reject_overlap_invalid_shape_and_duplicate_header_keys() {
    let fixture = Fixture::new();
    let layout = tiny_layout();
    let tensor = format!("{PREFIX}shard_10.weight");
    fixture.modify_header(|header| header[&tensor]["data_offsets"] = json!([0, 8]));
    assert!(fixture
        .open(&layout)
        .unwrap_err()
        .to_string()
        .contains("overlapping"));
    fixture.write_part(0, &[10, 1, 2]);
    fixture.modify_header(|header| {
        header[&tensor]["shape"] = json!([4, 1]);
    });
    assert!(fixture
        .open(&layout)
        .unwrap_err()
        .to_string()
        .contains("invalid BF16 tensor"));
    fixture.write_raw(0, br#"{"__metadata__":{},"__metadata__":{}}"#, &[]);
    assert!(fixture
        .open(&layout)
        .unwrap_err()
        .to_string()
        .contains("duplicate header key"));
}

#[test]
fn qwen4_rows_reject_truncated_inputs_and_bound_header_reads() {
    let fixture = Fixture::new();
    let layout = tiny_layout();
    let restrictive = Limits {
        max_header_bytes: 8,
        ..limits()
    };
    assert!(
        RowReader::open(&layout, PREFIX, &fixture.paths, restrictive)
            .unwrap_err()
            .to_string()
            .contains("header exceeds limits")
    );
    let raw = fs::read(&fixture.paths[0]).unwrap();
    fs::write(&fixture.paths[0], &raw[..raw.len() - 1]).unwrap();
    assert!(fixture
        .open(&layout)
        .unwrap_err()
        .to_string()
        .contains("truncated"));
    fs::write(&fixture.paths[0], &raw[..9]).unwrap();
    assert!(fixture
        .open(&layout)
        .unwrap_err()
        .to_string()
        .contains("truncated Safetensors header"));
}

#[cfg(windows)]
#[test]
fn qwen4_rows_windows_denies_truncation_and_replacement_while_admitted() {
    let fixture = Fixture::new();
    let layout = tiny_layout();
    let mut reader = fixture.open(&layout).unwrap();
    let original = fs::read(&fixture.paths[0]).unwrap();
    let error = OpenOptions::new()
        .write(true)
        .truncate(true)
        .open(&fixture.paths[0])
        .unwrap_err();
    assert_eq!(error.raw_os_error(), Some(32));
    assert!(fs::rename(&fixture.paths[0], &fixture.alternate).is_err());
    assert_eq!(fs::read(&fixture.paths[0]).unwrap(), original);
    assert_eq!(reader.read_rows(&[20]).unwrap(), expected(&[20]));
    drop(reader);
    fs::rename(&fixture.paths[0], &fixture.alternate).unwrap();
    fs::write(&fixture.paths[0], b"replaced").unwrap();
    assert!(fixture.open(&layout).is_err());
}

#[cfg(unix)]
#[test]
fn qwen4_rows_detects_replaced_checkpoint_path_before_io() {
    let fixture = Fixture::new();
    let layout = tiny_layout();
    let mut reader = fixture.open(&layout).unwrap();
    let original = fs::read(&fixture.paths[0]).unwrap();
    fs::rename(&fixture.paths[0], &fixture.alternate).unwrap();
    fs::write(&fixture.paths[0], original).unwrap();
    assert!(reader
        .read_rows(&[20])
        .unwrap_err()
        .to_string()
        .contains("changed or was replaced"));
    assert_eq!(reader.stats(), ReadStats::default());
}
