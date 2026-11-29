pub mod data;
pub mod interpolant;
pub mod torus;

#[cfg(feature = "python")]
mod python;

use burn::{
    module::Module,
    nn::{Gelu, Linear, LinearConfig},
    tensor::{
        Tensor,
        backend::{AutodiffBackend, Backend},
    },
};
use rand::{Rng, seq::SliceRandom};

pub use interpolant::{FitOptions, Geometry, Interpolant, fit};

use interpolant::{fit_network, integrate};
use torus::{Angles, uniform};

#[derive(Module, Debug)]
pub struct Velocity<B: Backend> {
    input: Linear<B>,
    hidden: Linear<B>,
    output: Linear<B>,
    activation: Gelu,
}

impl<B: Backend> Velocity<B> {
    pub fn new(device: &B::Device) -> Self {
        Self::with_shape(5, 2, device)
    }

    fn with_shape(inputs: usize, outputs: usize, device: &B::Device) -> Self {
        Self {
            input: LinearConfig::new(inputs, 64).init(device),
            hidden: LinearConfig::new(64, 64).init(device),
            output: LinearConfig::new(64, outputs).init(device),
            activation: Gelu::new(),
        }
    }

    fn initialize(self) -> Self {
        for layer in [&self.input, &self.hidden, &self.output] {
            let _ = layer.weight.val();
            if let Some(bias) = &layer.bias {
                let _ = bias.val();
            }
        }
        self
    }

    fn forward(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        let hidden = self.activation.forward(self.input.forward(input));
        self.output
            .forward(self.activation.forward(self.hidden.forward(hidden)))
    }
}

/// Train the original two-angle flow with a uniform source.
pub fn train<B: AutodiffBackend>(
    target: &[Angles],
    steps: usize,
    batch_size: usize,
    rng: &mut impl Rng,
    device: &B::Device,
) -> Velocity<B::InnerBackend> {
    let options = FitOptions {
        steps,
        batch_size,
        ..FitOptions::default()
    };
    fit_network::<B, _>(
        Velocity::<B>::new(device),
        &Geometry::angles(),
        &options,
        rng,
        &mut |rng, x0, x1| {
            x1.copy_from_slice(target.choose(rng).expect("training data must be nonempty"));
            x0.copy_from_slice(&uniform(rng));
        },
        device,
        true,
    )
}

/// Integrate a batch on the two-angle torus with explicit midpoint.
pub fn transport<B: Backend>(
    model: &Velocity<B>,
    positions: &mut [Angles],
    steps: usize,
    device: &B::Device,
) {
    transport_with_observer(model, positions, steps, device, |_, _| {
        Ok::<(), std::convert::Infallible>(())
    })
    .unwrap();
}

/// Integrate a batch on the two-angle torus and observe the accepted steps.
pub fn transport_with_observer<B: Backend, E>(
    model: &Velocity<B>,
    positions: &mut [Angles],
    steps: usize,
    device: &B::Device,
    mut observe: impl FnMut(usize, &[Angles]) -> Result<(), E>,
) -> Result<(), E> {
    assert!(steps > 0, "the solver requires at least one step");
    if positions.is_empty() {
        return Ok(());
    }
    integrate(
        model,
        &Geometry::angles(),
        0.0,
        positions.as_flattened_mut(),
        steps,
        0.0,
        0,
        device,
        |step, x| {
            let (rows, remainder) = x.as_chunks::<2>();
            debug_assert!(remainder.is_empty());
            observe(step, rows)
        },
    )
}
