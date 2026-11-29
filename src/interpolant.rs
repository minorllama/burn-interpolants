//! Two-sided, additive Gaussian interpolants on products of lines and circles.

use std::{
    f32::consts::{PI, TAU},
    sync::Mutex,
};

use burn::{
    module::AutodiffModule,
    optim::{AdamConfig, GradientsParams, Optimizer},
    tensor::{
        Tensor, TensorData,
        backend::{AutodiffBackend, Backend},
    },
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;

use crate::Velocity;

#[derive(Clone, Debug)]
pub struct Geometry {
    periods: Vec<Option<f32>>,
    features: usize,
}

impl Geometry {
    /// Use None for a real coordinate and Some(period) for a circle.
    pub fn new(periods: Vec<Option<f32>>) -> Result<Self, String> {
        if periods.is_empty()
            || periods
                .iter()
                .flatten()
                .any(|&p| !p.is_finite() || p <= 0.0 || p / 2.0 == 0.0)
        {
            return Err("expected at least one axis with finite, positive circle periods".into());
        }
        let features = 1 + periods.len() + periods.iter().flatten().count();
        Ok(Self { periods, features })
    }

    pub fn dimension(&self) -> usize {
        self.periods.len()
    }

    pub(crate) fn angles() -> Self {
        Self::new(vec![Some(TAU); 2]).unwrap()
    }

    fn features(&self, t: f32, x: &[f32], out: &mut Vec<f32>) {
        out.push(t);
        for (&x, &period) in x.iter().zip(&self.periods) {
            if let Some(p) = period {
                let (sin, cos) = (TAU * (wrap(x, p) / p)).sin_cos();
                out.extend([sin, cos]);
            } else {
                out.push(x);
            }
        }
    }

    fn check_batch(&self, data: &[f32], name: &str) -> Result<(), String> {
        if data.is_empty()
            || data.len() % self.dimension() != 0
            || !data.iter().all(|x| x.is_finite())
        {
            return Err(format!(
                "{name} must contain nonempty, finite rows of width {}",
                self.dimension()
            ));
        }
        Ok(())
    }
}

pub(crate) fn wrap(x: f32, period: f32) -> f32 {
    let x = x.rem_euclid(period);
    if x >= period / 2.0 { x - period } else { x }
}

fn canonical(x: f32, period: Option<f32>) -> f32 {
    period.map_or(x, |p| wrap(x, p))
}

fn schedule(t: f32, sigma: f32) -> (f32, f32) {
    (sigma * (PI * t).sin(), sigma * PI * (PI * t).cos())
}

#[derive(Clone, Debug)]
pub struct FitOptions {
    /// Amplitude of the independent Gaussian term sigma * sin(pi * t).
    pub sigma: f32,
    /// Match equal-index rows. The default samples endpoint rows independently.
    pub paired: bool,
    pub steps: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub seed: u64,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            sigma: 0.0,
            paired: false,
            steps: 2500,
            batch_size: 256,
            learning_rate: 1e-3,
            seed: 42,
        }
    }
}

/// A learned velocity field and, for sigma > 0, a Gaussian denoiser.
pub struct Interpolant<B: Backend> {
    net: Velocity<B>,
    geometry: Geometry,
    sigma: f32,
}

/// Fit using row-major endpoint sample arrays with width geometry.dimension().
pub fn fit<B: AutodiffBackend>(
    source: &[f32],
    target: &[f32],
    geometry: Geometry,
    options: &FitOptions,
    device: &B::Device,
) -> Result<Interpolant<B::InnerBackend>, String> {
    geometry.check_batch(source, "source")?;
    geometry.check_batch(target, "target")?;
    if options.paired && source.len() != target.len() {
        return Err("paired endpoints need equal numbers of rows".into());
    }
    if options.steps == 0
        || options.batch_size == 0
        || !options.sigma.is_finite()
        || options.sigma < 0.0
        || !options.learning_rate.is_finite()
        || options.learning_rate <= 0.0
    {
        return Err(
            "expected positive steps, batch size and learning rate, and finite sigma >= 0".into(),
        );
    }

    let dimension = geometry.dimension();
    let mut rng = StdRng::seed_from_u64(options.seed);
    let mut draw = |rng: &mut StdRng, x0: &mut [f32], x1: &mut [f32]| {
        let i = rng.gen_range(0..source.len() / dimension) * dimension;
        let j = if options.paired {
            i
        } else {
            rng.gen_range(0..target.len() / dimension) * dimension
        };
        x0.copy_from_slice(&source[i..i + dimension]);
        x1.copy_from_slice(&target[j..j + dimension]);
    };
    static INITIALIZE: Mutex<()> = Mutex::new(());
    let model = {
        let _guard = INITIALIZE
            .lock()
            .map_err(|_| "model initialization lock poisoned")?;
        B::seed(options.seed);
        let model = Velocity::<B>::with_shape(
            geometry.features,
            output_width(dimension, options.sigma),
            device,
        );
        // Burn can defer initialization. Materialize weights while the seed is protected.
        model.initialize()
    };
    let net = fit_network::<B, _>(
        model, &geometry, options, &mut rng, &mut draw, device, false,
    );
    Ok(Interpolant {
        net,
        geometry,
        sigma: options.sigma,
    })
}

fn output_width(dimension: usize, sigma: f32) -> usize {
    if sigma > 0.0 {
        2 * dimension
    } else {
        dimension
    }
}

pub(crate) fn fit_network<B: AutodiffBackend, R: Rng>(
    mut model: Velocity<B>,
    geometry: &Geometry,
    options: &FitOptions,
    rng: &mut R,
    draw: &mut impl FnMut(&mut R, &mut [f32], &mut [f32]),
    device: &B::Device,
    progress: bool,
) -> Velocity<B::InnerBackend> {
    let dim = geometry.dimension();
    let output = output_width(dim, options.sigma);
    let mut optimizer = AdamConfig::new().init();
    let mut x0 = vec![0.0; dim];
    let mut x1 = vec![0.0; dim];
    let mut x = vec![0.0; dim];
    let mut noise = vec![0.0; dim];
    let n = options.batch_size;
    for step in 1..=options.steps {
        let mut inputs = Vec::with_capacity(n * geometry.features);
        let mut labels = Vec::with_capacity(n * output);
        for _ in 0..n {
            let t = rng.gen_range(0.0..1.0);
            draw(rng, &mut x0, &mut x1);
            let (gamma, derivative) = schedule(t, options.sigma);
            if options.sigma > 0.0 {
                noise.fill_with(|| rng.sample(StandardNormal));
            }
            for i in 0..dim {
                let period = geometry.periods[i];
                let a = canonical(x0[i], period);
                let b = canonical(x1[i], period);
                let delta = canonical(b - a, period);
                x[i] = canonical(a + t * delta + gamma * noise[i], period);
                labels.push(delta + derivative * noise[i]);
            }
            if options.sigma > 0.0 {
                labels.extend_from_slice(&noise);
            }
            geometry.features(t, &x, &mut inputs);
        }
        let input = Tensor::from_data(TensorData::new(inputs, [n, geometry.features]), device);
        let labels = Tensor::from_data(TensorData::new(labels, [n, output]), device);
        let loss = (model.forward(input) - labels).powf_scalar(2.0).mean();
        if progress && (step == 1 || step % 250 == 0 || step == options.steps) {
            eprintln!(
                "Step {step}/{} | batch MSE {:.4}",
                options.steps,
                loss.clone().into_scalar()
            );
        }
        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(options.learning_rate, model, gradients);
    }
    model.valid()
}

impl<B: Backend> Interpolant<B> {
    /// Transport source draws in place. A positive diffusivity selects the SDE.
    /// The observer sees the initial state and every accepted solver step.
    pub fn transport(
        &self,
        positions: &mut [f32],
        steps: usize,
        diffusivity: f32,
        seed: u64,
        device: &B::Device,
        observe: impl FnMut(usize, &[f32]),
    ) -> Result<(), String> {
        self.geometry.check_batch(positions, "positions")?;
        if steps == 0 || !diffusivity.is_finite() || diffusivity < 0.0 {
            return Err("expected positive steps and finite diffusivity >= 0".into());
        }
        if diffusivity > 0.0 && self.sigma == 0.0 {
            return Err("the SDE needs a model fitted with sigma > 0".into());
        }
        let mut observe = observe;
        integrate(
            &self.net,
            &self.geometry,
            self.sigma,
            positions,
            steps,
            diffusivity,
            seed,
            device,
            |step, x| {
                observe(step, x);
                Ok::<_, std::convert::Infallible>(())
            },
        )
        .unwrap();
        if positions.iter().any(|x| !x.is_finite()) {
            return Err("transport produced nonfinite values".into());
        }
        Ok(())
    }
}

fn evaluate<B: Backend>(
    net: &Velocity<B>,
    geometry: &Geometry,
    x: &[f32],
    time: f32,
    device: &B::Device,
) -> Vec<f32> {
    let rows = x.len() / geometry.dimension();
    let mut features = Vec::with_capacity(rows * geometry.features);
    for row in x.chunks_exact(geometry.dimension()) {
        geometry.features(time, row, &mut features);
    }
    let input = Tensor::from_data(TensorData::new(features, [rows, geometry.features]), device);
    net.forward(input)
        .into_data()
        .to_vec::<f32>()
        .expect("expected f32 output")
}

pub(crate) fn integrate<B: Backend, E>(
    net: &Velocity<B>,
    geometry: &Geometry,
    sigma: f32,
    positions: &mut [f32],
    steps: usize,
    diffusivity: f32,
    seed: u64,
    device: &B::Device,
    mut observe: impl FnMut(usize, &[f32]) -> Result<(), E>,
) -> Result<(), E> {
    let dim = geometry.dimension();
    let stride = if sigma > 0.0 { 2 * dim } else { dim };
    let dt = 1.0 / steps as f32;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut midpoint = positions.to_vec();
    for (i, x) in positions.iter_mut().enumerate() {
        *x = canonical(*x, geometry.periods[i % dim]);
    }
    observe(0, positions)?;
    for step in 0..steps {
        let t = step as f32 * dt;
        let mut field = evaluate(net, geometry, positions, t, device);
        if diffusivity == 0.0 {
            for (i, (&x, mid)) in positions.iter().zip(&mut midpoint).enumerate() {
                let axis = i % dim;
                let v = field[i / dim * stride + axis];
                *mid = canonical(x + 0.5 * dt * v, geometry.periods[axis]);
            }
            field = evaluate(net, geometry, &midpoint, t + 0.5 * dt, device);
        }
        let gamma = schedule(t, sigma).0;
        let noise_scale = (2.0 * dt).sqrt() * diffusivity.sqrt() * gamma;
        for (i, x) in positions.iter_mut().enumerate() {
            let axis = i % dim;
            let index = i / dim * stride + axis;
            let mut change = dt * field[index];
            if diffusivity > 0.0 {
                let z: f32 = rng.sample(StandardNormal);
                // epsilon(t) = diffusivity * gamma(t)^2 and score = -denoiser / gamma.
                change += noise_scale * z - dt * diffusivity * gamma * field[index + dim];
            }
            *x = canonical(*x + change, geometry.periods[axis]);
        }
        observe(step + 1, positions)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::{backend::NdArray, module::Param};

    #[test]
    fn features_match_across_seams() {
        let geometry = Geometry::new(vec![None, Some(TAU), Some(1.0)]).unwrap();
        let mut first = Vec::new();
        let mut shifted = Vec::new();
        geometry.features(0.4, &[1.3, -0.5, 0.25], &mut first);
        geometry.features(0.4, &[1.3, TAU - 0.5, 3.25], &mut shifted);
        assert_eq!(first.len(), 6);
        for (a, b) in first.iter().zip(shifted) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn ode_and_sde_use_the_expected_constant_fields() {
        type Cpu = NdArray<f32>;
        let device = Default::default();
        let geometry = Geometry::new(vec![None]).unwrap();
        let mut net = Velocity::<Cpu>::with_shape(2, 2, &device);
        net.output.weight = Param::from_tensor(Tensor::zeros([64, 2], &device));
        net.output.bias = Some(Param::from_tensor(Tensor::from_data([2.0, 1.0], &device)));
        let model = Interpolant {
            net,
            geometry,
            sigma: 0.5,
        };
        let mut x = [3.0];
        let mut frames = Vec::new();
        model
            .transport(&mut x, 2, 0.0, 123, &device, |_, x| frames.push(x[0]))
            .unwrap();
        assert_eq!(frames, [3.0, 4.0, 5.0]);

        let mut x = [3.0];
        model
            .transport(&mut x, 2, 1.0, 123, &device, |_, _| {})
            .unwrap();
        let mut rng = StdRng::seed_from_u64(123);
        let _: f32 = rng.sample(StandardNormal); // zero noise scale at t = 0
        let z: f32 = rng.sample(StandardNormal);
        let expected = 5.0 + 0.5 * z - 0.25;
        assert!((x[0] - expected).abs() < 1e-6);
    }
}
