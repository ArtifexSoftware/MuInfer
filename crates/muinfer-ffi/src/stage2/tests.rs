use super::*;

#[test]
fn edge_contract() {
    assert!(paired(&[]));
    assert!(paired(&[0., 1., 1., 0.]));
    assert!(!paired(&[1., 0., 0., 1.]));
    assert!(!paired(&[0., 1., 1., 2.]));
    assert_eq!(plans::OFFSETS[90], 490624);
}

#[test]
#[ignore = "requires STAGE2_PACKS and a C reference trace in STAGE2_TRACE"]
fn c_trace() {
    use std::fs::File;
    use std::io::{BufReader, Read};
    use std::path::PathBuf;
    assert!(crate::cpu_supported());
    let root = PathBuf::from(std::env::var_os("STAGE2_PACKS").unwrap());
    let mut reader = BufReader::new(File::open(std::env::var_os("STAGE2_TRACE").unwrap()).unwrap());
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
    for (plan, file, bytes) in [
        (Plan::MediumGnn, "default.mupack", 12_830_788),
        (Plan::Sgc, "sgc.mupack", 1_989_508),
    ] {
        let data = std::fs::read(root.join(file)).unwrap();
        assert!(data.starts_with(b"MUPACK\x01\0"));
        let weights: Vec<_> = data[data.len() - bytes..]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let net = Network::new(plan, weights.as_ptr(), bytes, 4, true);
        let inputs: [Vec<f32>; 14] =
            std::array::from_fn(|i| if i < plan.counts().0 { read(i) } else { vec![] });
        let mut count = 0;
        net.state
            .lock()
            .unwrap()
            .execute(
                &net,
                &weights,
                &inputs.each_ref().map(Vec::as_slice),
                |id, values| {
                    let c = read(id);
                    assert_eq!(c.len(), values.len());
                    for (i, (&v, &expected)) in values.iter().zip(&c).enumerate() {
                        assert_eq!(
                            v.to_bits(),
                            expected.to_bits(),
                            "{file} tensor {id} index {i}, Rust {v} C {expected}"
                        );
                    }
                    count += 1;
                },
            )
            .unwrap();
        assert_eq!(count, 10);
    }
    assert_eq!(reader.read(&mut [0; 1]).unwrap(), 0);
}
