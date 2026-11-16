use std::{env, fs, io};

const DIM: usize = 16;
const ELEMENTS: usize = 2 * 1024 * DIM;
type Vector = [f32; DIM];

struct Pair {
    features: Vec<(usize, f32)>,
    target: Vector,
}

fn floats(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
}

fn examples(mut bytes: &[u8]) -> Vec<Pair> {
    let mut result = Vec::new();
    while !bytes.is_empty() {
        let count = u16::from_le_bytes(bytes[..2].try_into().unwrap()) as usize;
        bytes = &bytes[2..];
        let (target, rest) = bytes.split_at(4 * DIM);
        let (entries, rest) = rest.split_at(6 * count);
        let features = entries
            .chunks_exact(6)
            .map(|entry| {
                let offset = u16::from_le_bytes(entry[..2].try_into().unwrap()) as usize * DIM;
                let weight = f32::from_le_bytes(entry[2..].try_into().unwrap());
                (offset, weight)
            })
            .collect();
        result.push(Pair {
            features,
            target: floats(target).collect::<Vec<_>>().try_into().unwrap(),
        });
        bytes = rest;
    }
    result
}

fn update(weights: &mut [f32], pair: &Pair, lr: f32) {
    let mut pooled = [0.0; DIM];
    for &(offset, coefficient) in &pair.features {
        for (d, value) in pooled.iter_mut().enumerate() {
            *value += coefficient * weights[offset + d];
        }
    }
    let norm = pooled.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm < 1e-8 {
        return;
    }
    let unit = pooled.map(|v| v / norm);
    let cosine = unit
        .iter()
        .zip(pair.target)
        .map(|(v, t)| v * t)
        .sum::<f32>();
    for &(offset, coefficient) in &pair.features {
        for d in 0..DIM {
            // Gradient of cosine distance through L2 normalization and mean pooling.
            weights[offset + d] += lr * coefficient * (pair.target[d] - cosine * unit[d]) / norm;
        }
    }
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().collect();
    let initial: Vec<_> = floats(&fs::read(&args[1])?).collect();
    assert_eq!(initial.len(), ELEMENTS);
    let pairs = examples(&fs::read(&args[2])?);
    let lr: f32 = args[3].parse().unwrap();
    let decay: f32 = args[4].parse().unwrap();
    let mut weights = initial.clone();
    let mut order: Vec<_> = (0..pairs.len()).collect();
    let mut rng = 29u32;
    for epoch in 1..=10 {
        for i in (1..order.len()).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            order.swap(i, rng as usize % (i + 1));
        }
        for &i in &order {
            update(&mut weights, &pairs[i], lr);
        }
        for (value, original) in weights.iter_mut().zip(&initial) {
            *value += decay * (original - *value);
        }
        if [1, 3, 6, 10].contains(&epoch) {
            fs::write(
                format!("{}-{epoch}.f32", args[5]),
                weights
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
        }
    }
    Ok(())
}
