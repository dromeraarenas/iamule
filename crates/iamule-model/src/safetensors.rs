//! The header of a safetensors file: where each tensor's bytes are. Only the header is
//! read here (8 bytes of length, then that many bytes of JSON); the data is fetched by
//! byte ranges.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

/// One tensor of a safetensors file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafeTensorInfo {
    pub name: String,
    /// As safetensors names it: `BF16`, `F32`...
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Absolute position in the file.
    pub offset: u64,
    pub len: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsHeader {
    /// Sorted by name.
    pub tensors: Vec<SafeTensorInfo>,
}

/// The length of the JSON of a file whose first 8 bytes are `prefix`.
pub fn json_len(prefix: [u8; 8]) -> u64 {
    u64::from_le_bytes(prefix)
}

impl SafetensorsHeader {
    /// `bytes` starts the file and holds at least the whole header. Returns the header
    /// and its length in bytes (8 + the JSON), which is where the tensor data starts.
    pub fn parse(bytes: &[u8]) -> Result<(Self, u64)> {
        let prefix: [u8; 8] = bytes
            .get(..8)
            .and_then(|b| b.try_into().ok())
            .context("a safetensors file starts with 8 bytes of header length")?;
        let n = json_len(prefix);
        let header_len = n.checked_add(8).context("header length overflows")?;
        let json = usize::try_from(header_len)
            .ok()
            .and_then(|end| bytes.get(8..end))
            .with_context(|| format!("header of {n} bytes is cut short"))?;
        let Value::Object(map) = serde_json::from_slice(json).context("header is not JSON")? else {
            bail!("header is not a JSON object");
        };
        let mut tensors = Vec::with_capacity(map.len());
        for (name, entry) in &map {
            if name == "__metadata__" {
                continue;
            }
            let dtype = entry["dtype"]
                .as_str()
                .with_context(|| format!("tensor {name}: no dtype"))?
                .to_string();
            let shape = entry["shape"]
                .as_array()
                .with_context(|| format!("tensor {name}: no shape"))?
                .iter()
                .map(|d| d.as_u64().map(|d| d as usize))
                .collect::<Option<Vec<_>>>()
                .with_context(|| format!("tensor {name}: bad shape"))?;
            let (start, end) = match entry["data_offsets"].as_array().map(Vec::as_slice) {
                Some([a, b]) => (a.as_u64(), b.as_u64()),
                _ => (None, None),
            };
            let (Some(start), Some(end)) = (start, end) else {
                bail!("tensor {name}: bad data_offsets");
            };
            ensure!(start <= end, "tensor {name}: data_offsets go backwards");
            let offset = header_len
                .checked_add(start)
                .with_context(|| format!("tensor {name}: offset overflows"))?;
            tensors.push(SafeTensorInfo {
                name: name.clone(),
                dtype,
                shape,
                offset,
                len: end - start,
            });
        }
        tensors.sort_by(|a, b| a.name.cmp(&b.name));
        Ok((Self { tensors }, header_len))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file with `a` (2x2 BF16) and `b` (3 BF16), listed out of order, plus metadata.
    fn synthetic() -> Vec<u8> {
        let json = r#"{"b":{"dtype":"BF16","shape":[3],"data_offsets":[8,14]},"__metadata__":{"format":"pt"},"a":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
        let mut file = (json.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(json.as_bytes());
        file.extend_from_slice(&[7u8; 14]);
        file
    }

    #[test]
    fn a_safetensors_header_gives_each_tensor_its_bytes() {
        let file = synthetic();
        let (h, header_len) = SafetensorsHeader::parse(&file).unwrap();
        assert_eq!(header_len, file.len() as u64 - 14);
        assert_eq!(h.tensors.len(), 2);
        let (a, b) = (&h.tensors[0], &h.tensors[1]);
        assert_eq!((a.name.as_str(), a.dtype.as_str()), ("a", "BF16"));
        assert_eq!(a.shape, [2, 2]);
        assert_eq!((a.offset, a.len), (header_len, 8));
        assert_eq!(b.name, "b");
        assert_eq!(b.shape, [3]);
        assert_eq!((b.offset, b.len), (header_len + 8, 6));
    }

    #[test]
    fn a_cut_or_malformed_header_is_refused() {
        let file = synthetic();
        let header_len = file.len() - 14;
        assert!(SafetensorsHeader::parse(&file[..header_len - 1]).is_err());
        assert!(SafetensorsHeader::parse(&file[..4]).is_err());
        let mut junk = 3u64.to_le_bytes().to_vec();
        junk.extend_from_slice(b"abc");
        assert!(SafetensorsHeader::parse(&junk).is_err());
    }
}
