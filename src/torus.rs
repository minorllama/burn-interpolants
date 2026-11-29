use std::f32::consts::{PI, TAU};

use rand::Rng;

pub type Angles = [f32; 2];

/// Canonical representative in [-pi, pi).
pub fn wrap(angle: f32) -> f32 {
    crate::interpolant::wrap(angle, TAU)
}

pub fn uniform(rng: &mut impl Rng) -> Angles {
    [rng.gen_range(-PI..PI), rng.gen_range(-PI..PI)]
}

/// Shortest geodesic from source to target and its constant tangent velocity.
pub fn interpolate(source: Angles, target: Angles, time: f32) -> (Angles, Angles) {
    let velocity = std::array::from_fn(|i| wrap(target[i] - source[i]));
    (advance(source, velocity, time), velocity)
}

pub(crate) fn advance(angles: Angles, velocity: Angles, dt: f32) -> Angles {
    std::array::from_fn(|i| wrap(angles[i] + dt * velocity[i]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_takes_short_route_across_seam() {
        let start = [3.0, -3.0];
        let end = [-3.0, 3.0];
        let (middle, velocity) = interpolate(start, end, 0.5);
        assert!((velocity[0] - (TAU - 6.0)).abs() < 1e-6);
        assert!((velocity[1] + (TAU - 6.0)).abs() < 1e-6);
        assert!((middle[0].abs() - PI).abs() < 1e-6);
        assert!((middle[1].abs() - PI).abs() < 1e-6);
        let (last, _) = interpolate(start, end, 1.0);
        assert!(wrap(last[0] - end[0]).abs() < 1e-6);
        assert!(wrap(last[1] - end[1]).abs() < 1e-6);
    }
}
