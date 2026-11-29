use std::{error::Error, io, path::Path};

use rand::Rng;
use rand_distr::StandardNormal;
use serde::Deserialize;

use crate::torus::{Angles, wrap};

#[derive(Deserialize)]
struct Torsions {
    phi_rad: f32,
    psi_rad: f32,
}

pub fn read_csv(path: &Path) -> Result<Vec<Angles>, Box<dyn Error>> {
    let mut reader = csv::Reader::from_path(path)?;
    let mut result = Vec::new();
    for row in reader.deserialize::<Torsions>() {
        let row = row?;
        if !row.phi_rad.is_finite() || !row.psi_rad.is_finite() {
            return Err(
                io::Error::new(io::ErrorKind::InvalidData, "torsions must be finite").into(),
            );
        }
        result.push([wrap(row.phi_rad), wrap(row.psi_rad)]);
    }
    if result.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "torsion CSV is empty").into());
    }
    Ok(result)
}

pub fn synthetic(count: usize, rng: &mut impl Rng) -> Vec<Angles> {
    (0..count)
        .map(|_| {
            let mode = rng.gen_range(0.0..1.0);
            let center = if mode < 0.55 {
                [3.0, -1.1]
            } else if mode < 0.90 {
                [-1.1, 1.4]
            } else {
                [1.0, 2.9]
            };
            center.map(|mean| {
                let noise: f32 = rng.sample(StandardNormal);
                wrap(mean + 0.35 * noise)
            })
        })
        .collect()
}
