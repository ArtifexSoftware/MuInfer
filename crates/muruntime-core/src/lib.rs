//! Checked shapes for contiguous FP32 buffers passed to native CPU kernels.
#![forbid(unsafe_code)]

pub const MAX_RANK: usize = 6;
pub const MAX_ELEMENTS: usize = 1 << 28;

/// Match the signed count and intermediate size limits of the graph executor.
pub fn elements(shape: &[i32]) -> Option<usize> {
    if shape.len() > MAX_RANK {
        return None;
    }
    shape.iter().try_fold(1usize, |n, &dim| {
        n.checked_mul(usize::try_from(dim).ok()?)
            .filter(|&n| n <= MAX_ELEMENTS)
    })
}

pub fn cpu_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_elements() {
        assert_eq!(elements(&[0, 4]), Some(0));
        assert_eq!(elements(&[1, 3, 48, 1280]), Some(184320));
        assert_eq!(elements(&[0, -1]), None);
        assert_eq!(elements(&[1; 7]), None);
        assert_eq!(elements(&[i32::MAX, 0]), None);
        assert_eq!(elements(&[65536, 65536]), None);
    }
}
