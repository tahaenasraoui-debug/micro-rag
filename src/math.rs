use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum VectorError {
    #[error("Dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("Vector cannot be empty (zero dimensions)")]
    EmptyVector,
    #[error("Zero-magnitude vector encountered during normalization or cosine similarity")]
    ZeroMagnitudeVector,
    #[error("Vector contains non-finite value (NaN or infinity)")]
    NonFiniteValue,
    #[error("Invalid vector index configuration: {0}")]
    InvalidConfig(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Metric {
    Cosine,
    DotProduct,
    Euclidean,
}

impl Metric {
    /// Calculates similarity or negative distance between two vectors.
    /// Higher score always means "more similar" so all ranking uses max-score ordering.
    #[inline]
    pub fn score(&self, a: &[f32], b: &[f32]) -> Result<f32, VectorError> {
        match self {
            Metric::Cosine => cosine_similarity(a, b),
            Metric::DotProduct => dot_product(a, b),
            Metric::Euclidean => Ok(-euclidean_distance(a, b)?),
        }
    }

    #[inline]
    pub(crate) fn to_byte(self) -> u8 {
        match self {
            Metric::Cosine => 0,
            Metric::DotProduct => 1,
            Metric::Euclidean => 2,
        }
    }

    #[inline]
    pub(crate) fn from_byte(b: u8) -> Option<Self> {
        match b {
            0 => Some(Metric::Cosine),
            1 => Some(Metric::DotProduct),
            2 => Some(Metric::Euclidean),
            _ => None,
        }
    }
}

#[inline]
pub fn validate_dimensions(a: &[f32], b: &[f32]) -> Result<(), VectorError> {
    if a.is_empty() || b.is_empty() {
        return Err(VectorError::EmptyVector);
    }
    if a.len() != b.len() {
        return Err(VectorError::DimensionMismatch {
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(())
}

#[inline]
pub fn validate_finite(v: &[f32]) -> Result<(), VectorError> {
    if !v.iter().all(|x| x.is_finite()) {
        return Err(VectorError::NonFiniteValue);
    }
    Ok(())
}

/// 4-way unrolled `f64` sum of squares. Because `(f32::MAX as f64)^2` cannot overflow `f64`
/// and `(f32::from_bits(1) as f64)^2` cannot underflow `f64`, the result is non-finite iff at
/// least one element is `NaN` or `±inf`.
#[inline]
fn norm_sq_f64(v: &[f32]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;

    let (chunks, rem) = v.as_chunks::<4>();
    for c in chunks {
        let x0 = c[0] as f64;
        let x1 = c[1] as f64;
        let x2 = c[2] as f64;
        let x3 = c[3] as f64;
        s0 += x0 * x0;
        s1 += x1 * x1;
        s2 += x2 * x2;
        s3 += x3 * x3;
    }

    let mut total = (s0 + s1) + (s2 + s3);
    for &x in rem {
        let xf = x as f64;
        total += xf * xf;
    }
    total
}

/// Validates dimension equality, finiteness, and non-zero L2 norm in a single `f64` pass,
/// returning `norm_sq` so callers can normalize immediately without rescanning.
#[inline]
pub(crate) fn validate_nonzero_norm_sq(v: &[f32], expected_dim: usize) -> Result<f64, VectorError> {
    if expected_dim == 0 {
        return Err(VectorError::EmptyVector);
    }
    if v.len() != expected_dim {
        return Err(VectorError::DimensionMismatch {
            expected: expected_dim,
            actual: v.len(),
        });
    }
    let norm_sq = norm_sq_f64(v);
    if !norm_sq.is_finite() {
        return Err(VectorError::NonFiniteValue);
    }
    if norm_sq == 0.0 {
        return Err(VectorError::ZeroMagnitudeVector);
    }
    Ok(norm_sq)
}

#[inline]
pub(crate) fn scale_in_place(v: &mut [f32], inv_norm: f64) {
    for x in v.iter_mut() {
        *x = ((*x as f64) * inv_norm) as f32;
    }
}

#[inline]
pub(crate) fn scale_copy_into_vec(src: &[f32], inv_norm: f64, dst: &mut Vec<f32>) {
    dst.clear();
    dst.reserve(src.len());
    dst.extend(src.iter().map(|&x| ((x as f64) * inv_norm) as f32));
}

#[inline]
pub(crate) fn scale_append_into_vec(src: &[f32], inv_norm: f64, dst: &mut Vec<f32>) {
    dst.reserve(src.len());
    dst.extend(src.iter().map(|&x| ((x as f64) * inv_norm) as f32));
}

#[inline]
pub(crate) fn scale_copy_into_slice(src: &[f32], inv_norm: f64, dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    for (d, &x) in dst.iter_mut().zip(src.iter()) {
        *d = ((x as f64) * inv_norm) as f32;
    }
}

/// Validates dimension equality, finiteness, and optionally non-zero L2 norm in `f64` precision.
/// Using `f64` avoids rejecting legitimate small-magnitude vectors while avoiding `f32` overflow.
#[inline]
pub fn validate_vector(
    v: &[f32],
    expected_dim: usize,
    require_nonzero: bool,
) -> Result<(), VectorError> {
    if require_nonzero {
        return validate_nonzero_norm_sq(v, expected_dim).map(|_| ());
    }
    if expected_dim == 0 {
        return Err(VectorError::EmptyVector);
    }
    if v.len() != expected_dim {
        return Err(VectorError::DimensionMismatch {
            expected: expected_dim,
            actual: v.len(),
        });
    }
    validate_finite(v)
}

/// Unchecked 8-way unrolled inner product for pre-validated same-length slices.
#[inline]
pub(crate) fn dot_product_unchecked(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut s4 = 0.0_f32;
    let mut s5 = 0.0_f32;
    let mut s6 = 0.0_f32;
    let mut s7 = 0.0_f32;

    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        s0 += xa[0] * xb[0];
        s1 += xa[1] * xb[1];
        s2 += xa[2] * xb[2];
        s3 += xa[3] * xb[3];
        s4 += xa[4] * xb[4];
        s5 += xa[5] * xb[5];
        s6 += xa[6] * xb[6];
        s7 += xa[7] * xb[7];
    }

    let mut total = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (&x, &y) in ra.iter().zip(rb.iter()) {
        total += x * y;
    }
    total
}

/// Unchecked 8-way unrolled squared L2 distance for pre-validated same-length slices.
#[inline]
pub(crate) fn squared_euclidean_unchecked(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut s4 = 0.0_f32;
    let mut s5 = 0.0_f32;
    let mut s6 = 0.0_f32;
    let mut s7 = 0.0_f32;

    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        let d0 = xa[0] - xb[0];
        let d1 = xa[1] - xb[1];
        let d2 = xa[2] - xb[2];
        let d3 = xa[3] - xb[3];
        let d4 = xa[4] - xb[4];
        let d5 = xa[5] - xb[5];
        let d6 = xa[6] - xb[6];
        let d7 = xa[7] - xb[7];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        s4 += d4 * d4;
        s5 += d5 * d5;
        s6 += d6 * d6;
        s7 += d7 * d7;
    }

    let mut total = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (&x, &y) in ra.iter().zip(rb.iter()) {
        let d = x - y;
        total += d * d;
    }
    total
}

/// Cosine similarity between two pre-normalized unit vectors.
#[inline]
pub(crate) fn cosine_unit_unchecked(unit_a: &[f32], unit_b: &[f32]) -> f32 {
    dot_product_unchecked(unit_a, unit_b).clamp(-1.0, 1.0)
}

/// Computes the inner dot product of two validated slices.
#[inline]
pub fn dot_product(a: &[f32], b: &[f32]) -> Result<f32, VectorError> {
    validate_dimensions(a, b)?;
    validate_finite(a)?;
    validate_finite(b)?;
    Ok(dot_product_unchecked(a, b))
}

/// Computes the squared L2 (Euclidean) distance between two validated vectors.
#[inline]
pub fn squared_euclidean_distance(a: &[f32], b: &[f32]) -> Result<f32, VectorError> {
    validate_dimensions(a, b)?;
    validate_finite(a)?;
    validate_finite(b)?;
    Ok(squared_euclidean_unchecked(a, b))
}

/// Computes the exact L2 (Euclidean) distance between two validated vectors.
#[inline]
pub fn euclidean_distance(a: &[f32], b: &[f32]) -> Result<f32, VectorError> {
    Ok(squared_euclidean_distance(a, b)?.sqrt())
}

/// Computes the cosine similarity in `[-1.0, 1.0]` in a single 4-way unrolled `f64` pass.
#[inline]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32, VectorError> {
    validate_dimensions(a, b)?;

    let mut d0 = 0.0_f64;
    let mut d1 = 0.0_f64;
    let mut d2 = 0.0_f64;
    let mut d3 = 0.0_f64;
    let mut na0 = 0.0_f64;
    let mut na1 = 0.0_f64;
    let mut na2 = 0.0_f64;
    let mut na3 = 0.0_f64;
    let mut nb0 = 0.0_f64;
    let mut nb1 = 0.0_f64;
    let mut nb2 = 0.0_f64;
    let mut nb3 = 0.0_f64;

    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        let a0 = xa[0] as f64;
        let a1 = xa[1] as f64;
        let a2 = xa[2] as f64;
        let a3 = xa[3] as f64;
        let b0 = xb[0] as f64;
        let b1 = xb[1] as f64;
        let b2 = xb[2] as f64;
        let b3 = xb[3] as f64;
        d0 += a0 * b0;
        d1 += a1 * b1;
        d2 += a2 * b2;
        d3 += a3 * b3;
        na0 += a0 * a0;
        na1 += a1 * a1;
        na2 += a2 * a2;
        na3 += a3 * a3;
        nb0 += b0 * b0;
        nb1 += b1 * b1;
        nb2 += b2 * b2;
        nb3 += b3 * b3;
    }

    let mut dot = (d0 + d1) + (d2 + d3);
    let mut norm_a = (na0 + na1) + (na2 + na3);
    let mut norm_b = (nb0 + nb1) + (nb2 + nb3);
    for (&x, &y) in ra.iter().zip(rb.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }

    if !norm_a.is_finite() || !norm_b.is_finite() {
        return Err(VectorError::NonFiniteValue);
    }
    if norm_a == 0.0 || norm_b == 0.0 {
        return Err(VectorError::ZeroMagnitudeVector);
    }

    let similarity = (dot / (norm_a.sqrt() * norm_b.sqrt())) as f32;
    Ok(similarity.clamp(-1.0, 1.0))
}

/// Normalizes a vector in-place to unit L2 length using a single `f64` norm+finiteness pass.
pub fn l2_normalize(v: &mut [f32]) -> Result<(), VectorError> {
    if v.is_empty() {
        return Err(VectorError::EmptyVector);
    }
    let norm_sq = norm_sq_f64(v);
    if !norm_sq.is_finite() {
        return Err(VectorError::NonFiniteValue);
    }
    if norm_sq == 0.0 {
        return Err(VectorError::ZeroMagnitudeVector);
    }
    scale_in_place(v, 1.0 / norm_sq.sqrt());
    Ok(())
}

/// Returns a unit-L2-normalized copy of `v`.
pub fn l2_normalized_copy(v: &[f32]) -> Result<Vec<f32>, VectorError> {
    if v.is_empty() {
        return Err(VectorError::EmptyVector);
    }
    let norm_sq = norm_sq_f64(v);
    if !norm_sq.is_finite() {
        return Err(VectorError::NonFiniteValue);
    }
    if norm_sq == 0.0 {
        return Err(VectorError::ZeroMagnitudeVector);
    }
    let mut out = Vec::with_capacity(v.len());
    scale_copy_into_vec(v, 1.0 / norm_sq.sqrt(), &mut out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dot_product_exact_and_remainder() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0];
        let b = vec![11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let expected: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let res = dot_product(&a, &b).unwrap();
        assert!((res - expected).abs() < 1e-5);
        assert!((dot_product_unchecked(&a, &b) - res).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_orthogonal_and_collinear() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 5.0, 0.0];
        let c = vec![2.0, 0.0, 0.0];
        let d = vec![-3.0, 0.0, 0.0];

        assert!((cosine_similarity(&a, &b).unwrap() - 0.0).abs() < 1e-6);
        assert!((cosine_similarity(&a, &c).unwrap() - 1.0).abs() < 1e-6);
        assert!((cosine_similarity(&a, &d).unwrap() - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn test_small_and_large_magnitude_vectors_are_valid() {
        let tiny_a = vec![1e-4, 0.0, 0.0];
        let tiny_b = vec![1e-12, 0.0, 0.0];
        assert!(validate_vector(&tiny_a, 3, true).is_ok());
        assert!(validate_vector(&tiny_b, 3, true).is_ok());
        assert!((cosine_similarity(&tiny_a, &tiny_b).unwrap() - 1.0).abs() < 1e-6);

        let norm_tiny = l2_normalized_copy(&tiny_b).unwrap();
        assert!((norm_tiny[0] - 1.0).abs() < 1e-6);

        let huge_a = vec![1e20, 0.0, 0.0];
        let huge_b = vec![1e20, 1e20, 0.0];
        assert!(validate_vector(&huge_a, 3, true).is_ok());
        let cos = cosine_similarity(&huge_a, &huge_b).unwrap();
        assert!((cos - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
    }

    #[test]
    fn test_euclidean_distance_and_unchecked_parity() {
        let a = vec![0.0; 13];
        let mut b = vec![0.0; 13];
        b[0] = 3.0;
        b[12] = 4.0;
        assert!((euclidean_distance(&a, &b).unwrap() - 5.0).abs() < 1e-6);
        assert!(
            (squared_euclidean_distance(&a, &b).unwrap() - squared_euclidean_unchecked(&a, &b))
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn test_edge_cases_zero_vector_and_mismatch() {
        let zero = vec![0.0, 0.0, 0.0];
        let unit = vec![1.0, 0.0, 0.0];
        let short = vec![1.0, 2.0];
        let empty: Vec<f32> = vec![];

        assert_eq!(
            cosine_similarity(&zero, &unit),
            Err(VectorError::ZeroMagnitudeVector)
        );
        assert_eq!(
            validate_vector(&zero, 3, true),
            Err(VectorError::ZeroMagnitudeVector)
        );
        assert_eq!(
            dot_product(&unit, &short),
            Err(VectorError::DimensionMismatch {
                expected: 3,
                actual: 2
            })
        );
        assert_eq!(dot_product(&empty, &empty), Err(VectorError::EmptyVector));
        assert_eq!(
            validate_vector(&empty, 0, false),
            Err(VectorError::EmptyVector)
        );
    }

    #[test]
    fn test_rejects_nan_and_infinity() {
        let valid = vec![1.0, 2.0, 3.0];
        let invalid_cases = [
            vec![f32::NAN, 1.0, 0.0],
            vec![1.0, f32::INFINITY, 0.0],
            vec![0.0, 1.0, f32::NEG_INFINITY],
        ];

        for bad in &invalid_cases {
            assert_eq!(validate_finite(bad), Err(VectorError::NonFiniteValue));
            assert_eq!(
                validate_vector(bad, 3, true),
                Err(VectorError::NonFiniteValue)
            );
            assert_eq!(dot_product(bad, &valid), Err(VectorError::NonFiniteValue));
            assert_eq!(
                squared_euclidean_distance(bad, &valid),
                Err(VectorError::NonFiniteValue)
            );
            assert_eq!(
                cosine_similarity(bad, &valid),
                Err(VectorError::NonFiniteValue)
            );
            assert_eq!(
                Metric::Cosine.score(bad, &valid),
                Err(VectorError::NonFiniteValue)
            );
            assert_eq!(
                Metric::DotProduct.score(bad, &valid),
                Err(VectorError::NonFiniteValue)
            );
            assert_eq!(
                Metric::Euclidean.score(bad, &valid),
                Err(VectorError::NonFiniteValue)
            );

            let mut to_norm = bad.clone();
            assert_eq!(l2_normalize(&mut to_norm), Err(VectorError::NonFiniteValue));
        }
    }

    #[test]
    fn test_single_pass_norm_and_cosine_non_finite_lanes_and_extremes() {
        for len in [1usize, 3, 4, 5, 7, 8, 9, 13] {
            let valid = vec![1.0_f32; len];
            for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                for pos in 0..len {
                    let mut v = vec![0.5_f32; len];
                    v[pos] = bad_val;
                    assert_eq!(
                        validate_nonzero_norm_sq(&v, len),
                        Err(VectorError::NonFiniteValue),
                        "len={len}, pos={pos}, bad_val={bad_val}"
                    );
                    let mut to_norm = v.clone();
                    assert_eq!(l2_normalize(&mut to_norm), Err(VectorError::NonFiniteValue));
                    assert_eq!(l2_normalized_copy(&v), Err(VectorError::NonFiniteValue));
                    assert_eq!(
                        cosine_similarity(&v, &valid),
                        Err(VectorError::NonFiniteValue)
                    );
                    assert_eq!(
                        cosine_similarity(&valid, &v),
                        Err(VectorError::NonFiniteValue)
                    );
                }
            }
        }

        // NonFiniteValue must take precedence over ZeroMagnitudeVector.
        assert_eq!(
            cosine_similarity(&[0.0; 5], &[0.0, 0.0, 0.0, 0.0, f32::NAN]),
            Err(VectorError::NonFiniteValue)
        );
        assert_eq!(
            validate_nonzero_norm_sq(&[0.0, 0.0, 0.0, 0.0, f32::INFINITY], 5),
            Err(VectorError::NonFiniteValue)
        );

        // Extreme finite values (smallest positive subnormal and f32::MAX) stay finite and unit-normalize.
        let subnormal = vec![f32::from_bits(1), 0.0, 0.0, 0.0, f32::from_bits(1)];
        let ns_sub = validate_nonzero_norm_sq(&subnormal, 5).unwrap();
        assert!(ns_sub.is_finite() && ns_sub > 0.0);
        let unit_sub = l2_normalized_copy(&subnormal).unwrap();
        assert!((dot_product_unchecked(&unit_sub, &unit_sub) - 1.0).abs() < 1e-6);

        let max_vec = vec![f32::MAX, f32::MAX, 0.0, 0.0, f32::MAX];
        let ns_max = validate_nonzero_norm_sq(&max_vec, 5).unwrap();
        assert!(ns_max.is_finite() && ns_max > 0.0);
        let unit_max = l2_normalized_copy(&max_vec).unwrap();
        assert!((dot_product_unchecked(&unit_max, &unit_max) - 1.0).abs() < 1e-6);
    }
}
