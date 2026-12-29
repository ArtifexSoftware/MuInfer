use super::*;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::PathBuf;

#[test]
fn dispatch() {
    assert_eq!(Kind::select(true, true, 200, 1), Kind::Direct);
    assert_eq!(Kind::select(true, true, 200, 64), Kind::F4);
    assert_eq!(Kind::select(true, true, 100, 128), Kind::F2);
    assert_eq!(Kind::select(true, true, 25, 64), Kind::F2);
    assert_eq!(Kind::select(false, true, 250, 64), Kind::F2);
    assert_eq!(Kind::select(false, true, 31, 64), Kind::Direct);
    assert_eq!(Kind::select(false, false, 250, 64), Kind::Direct);
    assert_eq!(plans::OFFSETS[200], 1_223_344);
}

#[test]
#[ignore = "requires STAGE1_PACKS and a C reference trace in STAGE1_TRACE"]
fn c_trace() {
    assert!(crate::cpu_supported());
    let root = PathBuf::from(std::env::var_os("STAGE1_PACKS").unwrap());
    let mut reader = BufReader::new(File::open(std::env::var_os("STAGE1_TRACE").unwrap()).unwrap());
    for (plan, file, side, bytes) in [
        (Plan::MediumCnn, "default.mupack", 250, 12_830_788),
        (Plan::SmallCnn, "small.mupack", 200, 4_902_336),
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
        let input: Vec<_> = (0..side * side)
            .map(|i| (((i * 17 + 13) % 251) as f32 - 125.) / 128.)
            .collect();
        let mut dst = plan.cnn_sizes().map(|n| vec![0.; n as usize]);
        let mut count = 0;
        net.execute(
            Weights(&weights),
            &input,
            side,
            &mut Scratch::default(),
            dst.each_mut().map(|v| Destination::initialized(v)),
            |id, values| {
                let mut header = [0u8; 8];
                reader.read_exact(&mut header).unwrap();
                assert_eq!(
                    u32::from_le_bytes(header[..4].try_into().unwrap()) as usize,
                    id
                );
                assert_eq!(
                    u32::from_le_bytes(header[4..].try_into().unwrap()) as usize,
                    values.len()
                );
                let mut raw = vec![0u8; 4 * values.len()];
                reader.read_exact(&mut raw).unwrap();
                for (i, (&v, b)) in values.iter().zip(raw.as_chunks::<4>().0).enumerate() {
                    let expected = f32::from_le_bytes(*b);
                    assert_eq!(
                        v.to_bits(),
                        expected.to_bits(),
                        "side {side} tensor {id} index {i}, rust {v} c {expected}"
                    );
                }
                count += 1;
            },
        );
        assert_eq!(count, 40);
    }
    assert_eq!(reader.read(&mut [0; 1]).unwrap(), 0);
}
