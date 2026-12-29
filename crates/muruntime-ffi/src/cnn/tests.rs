use super::*;
use std::fs::File;
use std::io::{BufReader, Read};

#[test]
fn checked_plans() {
    for (rec, steps) in [(false, OCR_DET), (true, OCR_REC)] {
        let mut shapes = vec![Shape {
            h: if rec { 48 } else { 96 },
            w: 160,
            c: 3,
        }];
        let mut last = vec![0; steps.len() + 1];
        for (i, s) in steps.iter().enumerate() {
            for &src in &s.src {
                assert!(src <= i);
                if src != 0 {
                    last[src] = i + 1;
                }
            }
            let x = shapes[s.src[0]];
            let y = s.shape(x);
            if matches!(s.op, Op::Dense | Op::Up | Op::Dw) {
                assert_eq!(s.channels, x.c);
                let len = if s.op == Op::Dw {
                    assert_eq!(s.act, Act::Linear);
                    assert_eq!(x.c, s.out);
                    x.c * s.kh * s.kw
                } else {
                    assert!(s.kh * s.kw * x.c <= 320);
                    assert!(s.chunk > 0);
                    let block = if s.out <= 8 { 8 } else { 16 };
                    s.out.next_multiple_of(block) * s.kh * s.kw * x.c
                };
                assert_eq!(s.weight + len, s.bias);
                assert!(s.bias + s.out.next_multiple_of(8) <= contract(rec).1 / 4);
            }
            shapes.push(y);
        }
        for (s, actual) in steps.iter().zip(&last[1..]) {
            assert_eq!(s.last, *actual);
        }
        assert_eq!(steps.len(), if rec { 53 } else { 136 });
    }
}

#[test]
fn rejects_bad_extents_before_running() {
    if !crate::cpu_supported() {
        return;
    }
    let network = Network::new(true, 1).unwrap();
    let weights = vec![0.; OCR_REC_BYTES / 4];
    assert_eq!(
        network.run(&[], [1, 48, 8], &[], &mut []),
        Err(Error::Model)
    );
    assert_eq!(
        network.run(&weights, [1, 48, 8], &[0.; 48 * 8 * 3], &mut []),
        Err(Error::Tensor)
    );
    assert_eq!(
        network.run(&weights, [1, 48, usize::MAX], &[], &mut []),
        Err(Error::Tensor)
    );
}

#[test]
#[ignore = "requires OCR packs in MUOCR_PACK_DIR and a C reference trace in MUOCR_C_TRACE"]
fn compare_c_layers() {
    let root = std::path::PathBuf::from(std::env::var_os("MUOCR_PACK_DIR").unwrap());
    let trace = std::env::var_os("MUOCR_C_TRACE").unwrap();
    for threads in [1, 4] {
        let mut reader = BufReader::new(File::open(&trace).unwrap());
        let mut read = || {
            let mut b = [0u8; 4];
            reader.read_exact(&mut b).unwrap();
            u32::from_le_bytes(b)
        };
        for (rec, dims) in [
            (false, [1, 96, 160]),
            (true, [5, 48, 104]),
            (false, [1, 256, 320]),
            (true, [6, 48, 320]),
        ] {
            let [batch, h, w] = dims;
            let net = Network::new(rec, threads).unwrap();
            let bytes = std::fs::read(root.join(if rec {
                "ocr_rec.mupack"
            } else {
                "ocr_det.mupack"
            }))
            .unwrap();
            assert!(bytes.starts_with(b"MUPACK\x01\0"));
            let weights: Vec<_> = bytes[bytes.len() - contract(rec).1..]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&x| f32::from_le_bytes(x))
                .collect();
            let src: Vec<_> = (0..batch * 3 * h * w)
                .map(|i| (((i * 17 + 13) % 251) as f32 - 125.) / 128.)
                .collect();
            let mut dst = vec![
                MaybeUninit::uninit();
                if rec {
                    batch * w / 8 * muocr::CLASSES
                } else {
                    h * w
                }
            ];
            net.execute(&weights, dims, &src, &mut dst, |id, map| {
                let Shape { h, w, c } = map.shape;
                assert_eq!(
                    [h, w, c],
                    [read() as usize, read() as usize, read() as usize]
                );
                let channels = if rec && id == OCR_REC.len() {
                    muocr::CLASSES
                } else {
                    c
                };
                for row in map.data[..batch * h * w * c].chunks_exact(c) {
                    for &v in &row[..channels] {
                        assert_eq!(
                            v.to_bits(),
                            read(),
                            "rec={rec}, {dims:?}, layer {id}, {threads} threads"
                        );
                    }
                }
            })
            .unwrap();
        }
        assert_eq!(reader.read(&mut [0]).unwrap(), 0);
    }
}
