//! Turning logits into a token id. Greedy argmax only; temperature and
//! top-k/top-p sampling are not implemented.

/// Index of the largest value in `row`.
///
/// Ties resolve to the lowest index, unlike `Iterator::max_by`, which
/// returns the last maximum.
///
/// # Panics
///
/// Panics if `row` is empty or contains a `NaN`, which would otherwise
/// silently select an arbitrary token.
#[must_use]
pub fn argmax(row: &[f32]) -> usize {
    assert!(!row.is_empty(), "argmax needs at least one logit");
    let mut best_i = 0;
    let mut best_v = row[0];
    assert!(!best_v.is_nan(), "logits must not be NaN");
    for (i, &v) in row.iter().enumerate().skip(1) {
        assert!(!v.is_nan(), "logits must not be NaN");
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// [`argmax`] over each row of a `[rows, vocab_size]` row-major `logits`,
/// returning one token id per row.
///
/// # Panics
///
/// Panics if `logits.len() != rows * vocab_size`, or under the same
/// conditions as [`argmax`] for any row.
#[must_use]
pub fn argmax_rows(logits: &[f32], rows: usize, vocab_size: usize) -> Vec<usize> {
    assert_eq!(
        logits.len(),
        rows * vocab_size,
        "logits must be rows*vocab_size"
    );
    (0..rows)
        .map(|r| argmax(&logits[r * vocab_size..(r + 1) * vocab_size]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_the_largest_value() {
        assert_eq!(argmax(&[0.1, 5.0, -3.0, 4.9]), 1);
    }

    #[test]
    fn picks_the_first_of_equal_maxima() {
        assert_eq!(argmax(&[2.0, 2.0, 1.0]), 0);
    }

    #[test]
    fn single_element_row_returns_zero() {
        assert_eq!(argmax(&[42.0]), 0);
    }

    #[test]
    #[should_panic(expected = "at least one logit")]
    fn empty_row_panics() {
        let _ = argmax(&[]);
    }

    #[test]
    #[should_panic(expected = "must not be NaN")]
    fn nan_logit_panics() {
        let _ = argmax(&[1.0, f32::NAN, 0.0]);
    }

    #[test]
    fn argmax_rows_picks_per_row_maximum() {
        let logits = [1.0, 5.0, 2.0, 9.0, 0.0, -1.0];
        assert_eq!(argmax_rows(&logits, 2, 3), vec![1, 0]);
    }
}
