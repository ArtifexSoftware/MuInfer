use super::*;

#[test]
#[ignore = "requires TABLE_PACKS and a C reference trace in TABLE_TRACE"]
fn c_trace() {
    use std::fs::File;
    use std::io::{BufReader, Read};
    use std::path::PathBuf;
    assert!(crate::cpu_supported());
    let root = PathBuf::from(std::env::var_os("TABLE_PACKS").unwrap());
    let mut reader = BufReader::new(File::open(std::env::var_os("TABLE_TRACE").unwrap()).unwrap());
    let mut read = |id: usize| {
        let mut header = [0u8; 8];
        reader.read_exact(&mut header).unwrap();
        assert_eq!(
            u32::from_le_bytes(header[..4].try_into().unwrap()) as usize,
            id
        );
        let len = u32::from_le_bytes(header[4..].try_into().unwrap()) as usize;
        let mut raw = vec![0u8; len * 4];
        reader.read_exact(&mut raw).unwrap();
        raw.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect::<Vec<_>>()
    };
    let data = std::fs::read(root.join("default.mupack")).unwrap();
    assert!(data.starts_with(b"MUPACK\x01\0"));
    let weights: Vec<_> = data[data.len() - 12_830_788..]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    let inputs: [Vec<f32>; 7] = std::array::from_fn(&mut read);
    let workers = Workers::new(4);
    for mode in [2, 3] {
        let mut count = 0;
        graph::State::default()
            .execute(
                &workers,
                Weights(&weights),
                mode,
                &inputs.each_ref().map(Vec::as_slice),
                |id, values| {
                    let c = read(id);
                    assert_eq!(c.len(), values.len());
                    for (i, (&v, &expected)) in values.iter().zip(&c).enumerate() {
                        assert_eq!(
                            v.to_bits(),
                            expected.to_bits(),
                            "mode {mode} tensor {id} index {i}, Rust {v} C {expected}"
                        );
                    }
                    count += 1;
                },
            )
            .unwrap();
        assert_eq!(count, 26);
    }
    assert_eq!(reader.read(&mut [0; 1]).unwrap(), 0);
}
