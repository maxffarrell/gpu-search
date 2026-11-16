#![cfg(any(test, target_arch = "wasm32"))]

const DIMENSION: usize = 16;
const BUCKETS: usize = 1024;

type Vector = [f32; DIMENSION];
type Table = [Vector; BUCKETS];

fn normalize(vector: Vector) -> Vector {
    let squared = vector.iter().fold(0.0, |sum, value| sum + value * value);
    let norm = squared.sqrt();
    if !norm.is_finite() || norm < 1e-8 {
        return [0.0; DIMENSION];
    }
    vector.map(|value| value / norm)
}

fn accumulate(pooled: &mut Vector, table: &Table, ids: &[u16]) {
    if ids.is_empty() {
        return;
    }
    let mut sum = [0.0; DIMENSION];
    for &id in ids {
        for (value, weight) in sum.iter_mut().zip(table[usize::from(id) % BUCKETS]) {
            *value += weight;
        }
    }
    for (value, sum) in pooled.iter_mut().zip(sum) {
        *value += (sum / ids.len() as f32) * 0.5;
    }
}

#[cfg(target_arch = "wasm32")]
mod browser {
    use super::*;
    use std::ptr::{addr_of, addr_of_mut};

    const MAX_WORDS: usize = 32;
    const MAX_CHARS: usize = 512;

    // Each model has its own Wasm instance. JavaScript writes these buffers
    // between synchronous calls. Rust never holds a reference across a call.
    static mut WEIGHTS: [Table; 2] = [[[0.0; DIMENSION]; BUCKETS]; 2];
    static mut IDS: [u16; MAX_WORDS + MAX_CHARS] = [0; MAX_WORDS + MAX_CHARS];
    static mut VECTOR: Vector = [0.0; DIMENSION];

    #[unsafe(no_mangle)]
    pub extern "C" fn weights_offset() -> *mut f32 {
        addr_of_mut!(WEIGHTS).cast()
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn ids_offset() -> *mut u16 {
        addr_of_mut!(IDS).cast()
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn vector_offset() -> *mut f32 {
        addr_of_mut!(VECTOR).cast()
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn encode(word_count: usize, char_count: usize) {
        // The instance is single-threaded and this call does not invoke any JS.
        let weights = unsafe { &*addr_of!(WEIGHTS) };
        let ids = unsafe { &*addr_of!(IDS) };
        let mut pooled = [0.0; DIMENSION];
        accumulate(&mut pooled, &weights[0], &ids[..word_count.min(MAX_WORDS)]);
        accumulate(
            &mut pooled,
            &weights[1],
            &ids[MAX_WORDS..MAX_WORDS + char_count.min(MAX_CHARS)],
        );
        unsafe { addr_of_mut!(VECTOR).write(normalize(pooled)) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooling_preserves_repeated_features_and_zero_vectors() {
        let mut table = [[0.0; DIMENSION]; BUCKETS];
        table[0][0] = 3.0;
        table[1][1] = 6.0;
        let mut pooled = [0.0; DIMENSION];
        accumulate(&mut pooled, &table, &[]);
        assert_eq!(normalize(pooled), [0.0; DIMENSION]);
        accumulate(&mut pooled, &table, &[0, 1, 0]);
        let normalized = normalize(pooled);
        assert_eq!(normalized[0], normalized[1]);
        assert!((normalized[0] - 0.5_f32.sqrt()).abs() < f32::EPSILON);
    }
}
