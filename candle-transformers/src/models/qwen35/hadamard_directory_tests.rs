use super::*;
use std::io::Cursor;

// A bounded directory replay needs the declared artifact length for GGUF
// extent checks. Read still ends at the verified end of the header bytes.
struct DirectoryOnly {
    header: Cursor<Vec<u8>>,
    artifact_len: u64,
}

impl Read for DirectoryOnly {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        self.header.read(out)
    }
}

impl Seek for DirectoryOnly {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        match position {
            SeekFrom::End(offset) => {
                let offset = self
                    .artifact_len
                    .checked_add_signed(offset)
                    .ok_or(std::io::ErrorKind::InvalidInput)?;
                self.header.seek(SeekFrom::Start(offset))
            }
            other => self.header.seek(other),
        }
    }
}

#[test]
#[ignore = "requires the two pinned GGUF header byte ranges named in the Bonsai receipt"]
fn pinned_bonsai_headers_are_admitted_without_weight_payloads() -> Result<()> {
    let root = std::env::var_os("CANDLE_BONSAI_HEADER_DIR")
        .map(std::path::PathBuf::from)
        .ok_or_else(|| {
            candle::Error::Msg("CANDLE_BONSAI_HEADER_DIR is required for header replay".into())
        })?;
    let limits = AdmissionLimits {
        max_file_bytes: 6_100_000_000,
        max_header_bytes: 12_000_000,
        max_tensors: 1024,
        max_metadata: 256,
        max_string_bytes: 1_000_000,
        max_array_elements: 500_000,
        max_layers: 64,
        max_tensor_bytes: 512_000_000,
        max_total_tensor_bytes: 6_100_000_000,
    };
    for (name, header_sha, bytes, tensors, tied) in [
        (
            "bonsai2-2b.header",
            "a9412af8015eb3919ce2724365688699d3eecca15c0a13a156dd2a494ff4786d",
            429_183_456,
            320,
            true,
        ),
        (
            "bonsai25-27b.header",
            "8e7e84c6dddd30fbf4517170228e3cc12fbf9f5d97663e77d73cc6dc141c0751",
            5_993_834_848,
            851,
            false,
        ),
    ] {
        let header = std::fs::read(root.join(name))?;
        assert_eq!(format!("{:x}", Sha256::digest(&header)), header_sha);
        let mut reader = DirectoryOnly {
            header: Cursor::new(header),
            artifact_len: bytes,
        };
        let mut content = Content::read_with_limits(
            &mut reader,
            ContentReadLimits {
                max_tensor_count: limits.max_tensors,
                max_metadata_count: limits.max_metadata,
                max_header_bytes: limits.max_header_bytes,
                max_string_length: limits.max_string_bytes,
                max_array_elements: limits.max_array_elements,
            },
        )?;
        assert_eq!(
            content.tensor_data_offset,
            reader.header.get_ref().len() as u64
        );
        let admitted = validate(&content, bytes, &limits)?;
        assert_eq!(admitted.tensors.len(), tensors);
        let plan = admitted.hadamard.unwrap();
        assert_eq!(plan.tied_output, tied);
        assert!(plan.embedding.is_some());
        assert_eq!(plan.forward("output.weight").is_none(), tied);
        let Some(Value::Array(names)) = content.metadata.get_mut("prism.hadamard.weight_names")
        else {
            panic!("pinned header must declare folded weights");
        };
        let name = names.pop().unwrap();
        let error = validate(&content, bytes, &limits).unwrap_err().to_string();
        assert!(error.contains(name.to_string()?) && error.contains("unsupported dtype"));
    }
    Ok(())
}
