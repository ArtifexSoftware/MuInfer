//! Greedy CTC token selection with first-index tie breaking.
use super::{Error, CLASSES};

// Interleave independent time steps to hide the latency of the maximum
// reduction. Keep the same eight lanes and comparison order within a row.
fn peaks<const N: usize>(rows: &[[f32; CLASSES]; N]) -> [(usize, f32); N] {
    const END: usize = CLASSES - 1;
    let mut maxima: [[f32; 8]; N] = std::array::from_fn(|i| [rows[i][END]; 8]);
    for j in (0..END).step_by(8) {
        for (row, lanes) in rows.iter().zip(&mut maxima) {
            for k in 0..8 {
                let (a, b) = (lanes[k], row[j + k]);
                lanes[k] = if a > b { a } else { b };
            }
        }
    }
    std::array::from_fn(|i| {
        let lanes = &maxima[i];
        let mut best = lanes[0];
        for &v in &lanes[1..] {
            if v > best {
                best = v;
            }
        }
        let index = rows[i].iter().position(|&v| v == best).unwrap_or(END);
        (index, best)
    })
}

pub(super) fn ctc(probs: &[f32]) -> Result<Vec<(usize, f32)>, Error> {
    let (steps, rest) = probs.as_chunks::<CLASSES>();
    if !rest.is_empty() || !(1..=160).contains(&steps.len()) {
        return Err(Error::Kernel);
    }
    let mut tokens = Vec::with_capacity(steps.len());
    let mut last = 0;
    let (groups, tail) = steps.as_chunks::<4>();
    for (id, value) in groups
        .iter()
        .flat_map(peaks)
        .chain(tail.iter().map(|row| peaks(std::array::from_ref(row))[0]))
    {
        if id != 0 && id != last {
            tokens.push((id, value));
        }
        last = id;
    }
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interleaved_steps_preserve_ties_and_blank_boundaries() {
        let mut p = vec![0.; CLASSES * 11];
        let ids = [12, 12, 0, 17, 17, 0, 23, 0, 23, 23, 71];
        for (i, row) in p.as_chunks_mut::<CLASSES>().0.iter_mut().enumerate() {
            row[ids[i]] = 1.;
            row[CLASSES - 1] = 1.;
        }
        let expected = [12, 17, 23, 23, 71];
        for n in 8..=11 {
            let got = ctc(&p[..n * CLASSES]).unwrap();
            assert_eq!(
                got,
                expected[..if n == 11 {
                    5
                } else if n == 8 {
                    3
                } else {
                    4
                }]
                    .iter()
                    .map(|&id| (id, 1.))
                    .collect::<Vec<_>>()
            );
        }
    }
    #[test]
    fn blanks_duplicates_space_and_ties() {
        let mut p = vec![0.; CLASSES * 7];
        for (row, id) in p
            .as_chunks_mut::<CLASSES>()
            .0
            .iter_mut()
            .zip([0, 7, 7, 0, 7, 3272, 0])
        {
            row[id] = 0.75;
        }
        p[CLASSES + 8] = 0.75;
        p[CLASSES + 3272] = 0.75;
        assert_eq!(ctc(&p).unwrap(), [(7, 0.75), (7, 0.75), (3272, 0.75)]);
        assert!(ctc(&p[1..]).is_err());
        assert!(ctc(&[]).is_err());
        assert!(ctc(&vec![0.; 161 * CLASSES]).is_err());
    }
}
