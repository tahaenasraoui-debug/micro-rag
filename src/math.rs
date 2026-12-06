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

/// Validates dimension equality, finiteness, and optionally non-zero L2 norm in `f64` precision.
/// Using `f64` avoids rejecting legitimate small-magnitude vectors while avoiding `f32` overflow.
#[inline]
pub fn validate_vector(
    v: &[f32],
    expected_dim: usize,
    require_nonzero: bool,
) -> Result<(), VectorError> {
    if expected_dim == 0 {
        return Err(VectorError::EmptyVector);
    }
    if v.len() != expected_dim {
        return Err(VectorError::DimensionMismatch {
            expected: expected_dim,
            actual: v.len(),
        });
    }
    validate_finite(v)?;
    if require_nonzero {
        let norm_sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
        if norm_sq == 0.0 || !norm_sq.is_finite() {
            return Err(VectorError::ZeroMagnitudeVector);
        }
    }
    Ok(())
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

/// Computes the cosine similarity in `[-1.0, 1.0]` using `f64` norm accumulation.
#[inline]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32, VectorError> {
    validate_dimensions(a, b)?;
    validate_finite(a)?;
    validate_finite(b)?;

    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }

    if norm_a == 0.0 || norm_b == 0.0 || !norm_a.is_finite() || !norm_b.is_finite() {
        return Err(VectorError::ZeroMagnitudeVector);
    }

    let similarity = (dot / (norm_a.sqrt() * norm_b.sqrt())) as f32;
    Ok(similarity.clamp(-1.0, 1.0))
}

/// Normalizes a vector in-place to unit L2 length using `f64` norm accumulation.
pub fn l2_normalize(v: &mut [f32]) -> Result<(), VectorError> {
    if v.is_empty() {
        return Err(VectorError::EmptyVector);
    }
    validate_finite(v)?;
    let norm_sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    if norm_sq == 0.0 || !norm_sq.is_finite() {
        return Err(VectorError::ZeroMagnitudeVector);
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    for x in v.iter_mut() {
        *x = ((*x as f64) * inv_norm) as f32;
    }
    Ok(())
}

/// Returns a unit-L2-normalized copy of `v`.
pub fn l2_normalized_copy(v: &[f32]) -> Result<Vec<f32>, VectorError> {
    let mut out = v.to_vec();
    l2_normalize(&mut out)?;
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
}
