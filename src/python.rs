use std::sync::Mutex;

use burn::backend::{Autodiff, NdArray};
use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray2};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};

use crate::{FitOptions, Geometry, Interpolant, fit as fit_rust};

type Cpu = NdArray<f32>;

#[pyclass(name = "Interpolant", module = "burn_interpolants")]
struct PyInterpolant {
    model: Mutex<Interpolant<Cpu>>,
    dimension: usize,
}

#[pymethods]
impl PyInterpolant {
    /// Transport source draws. Diffusivity zero selects the midpoint ODE solver.
    #[pyo3(signature = (source, *, steps=64, diffusivity=0.0, seed=123))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        source: PyReadonlyArray2<'py, f32>,
        steps: usize,
        diffusivity: f32,
        seed: u64,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (mut x, rows) = copy_batch(source, self.dimension)?;
        py.allow_threads(|| {
            let model = self
                .model
                .lock()
                .map_err(|_| PyRuntimeError::new_err("model lock poisoned"))?;
            model
                .transport(
                    &mut x,
                    steps,
                    diffusivity,
                    seed,
                    &Default::default(),
                    |_, _| {},
                )
                .map_err(PyValueError::new_err)
        })?;
        PyArray1::from_vec(py, x).reshape([rows, self.dimension])
    }

    /// Return the initial state and all accepted steps, with shape (steps + 1, N, D).
    #[pyo3(signature = (source, *, steps=64, diffusivity=0.0, seed=123))]
    fn trace<'py>(
        &self,
        py: Python<'py>,
        source: PyReadonlyArray2<'py, f32>,
        steps: usize,
        diffusivity: f32,
        seed: u64,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let (mut x, rows) = copy_batch(source, self.dimension)?;
        let frames = steps
            .checked_add(1)
            .ok_or_else(|| PyValueError::new_err("too many steps"))?;
        let capacity = x
            .len()
            .checked_mul(frames)
            .ok_or_else(|| PyValueError::new_err("trace is too large"))?;
        let mut trace = Vec::new();
        trace
            .try_reserve_exact(capacity)
            .map_err(|_| PyValueError::new_err("trace is too large"))?;
        py.allow_threads(|| {
            let model = self
                .model
                .lock()
                .map_err(|_| PyRuntimeError::new_err("model lock poisoned"))?;
            model
                .transport(
                    &mut x,
                    steps,
                    diffusivity,
                    seed,
                    &Default::default(),
                    |_, frame| {
                        trace.extend_from_slice(frame);
                    },
                )
                .map_err(PyValueError::new_err)
        })?;
        PyArray1::from_vec(py, trace).reshape([frames, rows, self.dimension])
    }
}

fn copy_batch(array: PyReadonlyArray2<'_, f32>, dimension: usize) -> PyResult<(Vec<f32>, usize)> {
    let view = array.as_array();
    if view.ncols() != dimension || view.nrows() == 0 {
        return Err(PyValueError::new_err(format!(
            "expected a nonempty float32 array with {dimension} columns"
        )));
    }
    Ok((view.iter().copied().collect(), view.nrows()))
}

/// Fit a bridge from source to target samples. Use None for each real axis and
/// its period for each circular axis. The default treats all axes as real.
#[pyfunction]
#[pyo3(signature = (source, target, *, periods=None, sigma=0.0, paired=false, steps=2500, batch_size=256, learning_rate=1e-3, seed=42))]
fn fit(
    py: Python<'_>,
    source: PyReadonlyArray2<'_, f32>,
    target: PyReadonlyArray2<'_, f32>,
    periods: Option<Vec<Option<f32>>>,
    sigma: f32,
    paired: bool,
    steps: usize,
    batch_size: usize,
    learning_rate: f64,
    seed: u64,
) -> PyResult<PyInterpolant> {
    let dimension = source.as_array().ncols();
    let geometry = Geometry::new(periods.unwrap_or_else(|| vec![None; dimension]))
        .map_err(PyValueError::new_err)?;
    if geometry.dimension() != dimension {
        return Err(PyValueError::new_err(
            "periods must have one entry per column",
        ));
    }
    let (source, _) = copy_batch(source, dimension)?;
    let (target, _) = copy_batch(target, dimension)?;
    let options = FitOptions {
        sigma,
        paired,
        steps,
        batch_size,
        learning_rate,
        seed,
    };
    let model = py
        .allow_threads(|| {
            fit_rust::<Autodiff<Cpu>>(&source, &target, geometry, &options, &Default::default())
        })
        .map_err(PyValueError::new_err)?;
    Ok(PyInterpolant {
        model: Mutex::new(model),
        dimension,
    })
}

#[pymodule]
fn burn_interpolants(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyInterpolant>()?;
    module.add_function(wrap_pyfunction!(fit, module)?)?;
    Ok(())
}
