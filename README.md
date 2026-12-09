# Stochastic interpolants in Rust/Burn
![work in progress](https://raw.githubusercontent.com/minorllama/ml-notebooks/refs/heads/main/assets/wip.svg)

This is a small library for learning transport between two sets of samples. Each coordinate lives on a line or a circle, so the same API handles $\mathbb R^d$, a flat torus, and mixed spaces. It supports independent and paired endpoint draws, geodesic flow matching, and a Gaussian interpolant with velocity and denoiser regression. The samplers use explicit midpoint for the ODE and Euler–Maruyama for the forward SDE.

## Installing

To install build with `cargo build --features=python`. Then either symlink, for example, `ln -s ./target/debug/libburn_interpolants.so burn_interpolants.so`, or so `uv pip install -e '.[notebook]'` from project root to install it into the uv environment. 

Use stable Rust and Python 3.12 for the setup below. Install from the unpacked project root, then open the notebook in the same environment.

The [notebook](stochastic_interpolants.ipynb) includes executed results for the synthetic seam-crossing mixture and the held-out alanine dipeptide trajectory. It compares flow matching with the stochastic interpolant's ODE and SDE, plots traces and density errors, and reports histogram total variation. Its first run downloads the 6 MB torsion archive if needed. Set ALANINE_TORSIONS_NPZ to use a local copy. Install just the library with uv pip install -e . if you already have a notebook environment.

~~~python
import numpy as np
from burn_interpolants import fit

rng = np.random.default_rng(7)
source = rng.normal(size=(2048, 2)).astype(np.float32)
target = source + np.array([0.7, 1.1], dtype=np.float32)

model = fit(source, target, periods=[None, 2 * np.pi], paired=True,
            sigma=0.12, steps=500)

initial = rng.normal(size=(32, 2)).astype(np.float32)
ode_draws = model.sample(initial, steps=64)
sde_draws = model.sample(initial, steps=128, diffusivity=1.0, seed=10)
frames = model.trace(initial, steps=64)  # shape (65, 32, 2)
~~~

Pass rank-2 NumPy arrays with dtype float32. Circular values are represented in $[-p/2,p/2)$ in the outputs. Use None for a real coordinate and its period $p$ for a circular coordinate. Positive sigma trains the Gaussian denoiser and enables SDE sampling. With sigma zero, the fit is geodesic flow matching. Supply independent source draws when generating samples.

## Rust API

The Rust entry points are Geometry, FitOptions, fit, and Interpolant::transport. Use the package name periodic-flow-matching in Cargo and the crate name periodic_flow_matching in Rust. The Python binding runs on Burn's NdArray CPU backend. The Rust trainer is generic over Burn autodiff backends that use float32.

~~~rust
use burn::backend::{Autodiff, NdArray};
use periodic_flow_matching::{FitOptions, Geometry, fit};

type Training = Autodiff<NdArray<f32>>;

fn main() -> Result<(), String> {
    let device = Default::default();
    let geometry = Geometry::new(vec![None])?;
    let options = FitOptions { sigma: 0.1, ..FitOptions::default() };
    let model = fit::<Training>(&[-1.0, 0.0, 1.0], &[1.0, 2.0, 3.0],
                               geometry, &options, &device)?;
    let mut source_draws = [-0.5, 0.5];
    model.transport(&mut source_draws, 64, 0.0, 42, &device, |_, _| {})?;
    Ok(())
}
~~~

The implementation uses a fixed small MLP and the schedule $\gamma(t)=\sigma\sin(\pi t)$. The SDE uses $\epsilon(t)=c\gamma(t)^2$, where $c$ is the diffusivity argument. See the notebook for the connection to score matching. The API fits from samples and reports transport paths. Density tracking and energy-based reweighting remain separate extensions.

## Original two-angle CLI

The original train and sample commands, saved checkpoints, and Python visualization scripts use the same Rust core in the zero-noise case.

### Run the example

Use a recent stable Rust toolchain. The project uses Burn 0.18 with its NdArray CPU backend and includes a Cargo lockfile. The Rust training and sampling commands have no Python or CUDA dependencies.

~~~sh
cargo test --release --locked
cargo run --release --locked -- train --checkpoint model.bin
cargo run --release --locked -- sample --checkpoint model.bin --output samples.csv
~~~

Training defaults to 2,500 Adam updates with batches of 256. Sampling defaults to 10,000 draws and 64 explicit midpoint steps. Use `train --help` and `sample --help` after the Cargo `--` separator to see the CLI options, including seeds. The checkpoint contains the learned weights and supports sampling in a separate process.

### Train on MD data

Pass a CSV with a header and two angle columns in radians. The loader wraps finite angles into $[-\pi,\pi)$.

~~~csv
phi_rad,psi_rad
-1.245,2.315
-1.477,2.607
~~~

For a small real dataset, download the precomputed backbone torsions from [mdshare](https://markovmodel.github.io/mdshare/ALA2/). This dataset contains three independent 300 K simulations in explicit water. The [Zenodo dataset](https://zenodo.org/records/6993124) from the earlier project notes uses implicit solvent and can also be used after extracting torsions into the same CSV schema.

~~~sh
curl -fL -o alanine-torsions.npz \
  https://ftp.imp.fu-berlin.de/pub/cmb-data/alanine-dipeptide-3x250ns-backbone-dihedrals.npz
uv run --no-project --with numpy python scripts/prepare_mdshare.py alanine-torsions.npz data
cargo run --release --locked -- train --data data/train.csv --checkpoint alanine.bin
cargo run --release --locked -- sample --checkpoint alanine.bin --output alanine-samples.csv
~~~

The converter uses trajectories 0 and 1 for training and reserves trajectory 2 as `data/heldout.csv`. Compare equal-bin Ramachandran histograms on the full $[-\pi,\pi)^2$ grid and compare the fraction of samples in predefined conformational basins. For uncertainty on MD basin populations, use trajectory blocks to account for correlated frames. Check solver error by repeating sampling with the same seed and a finer `--ode-steps` setting.

With the default settings and seeds, a CPU run produced 10,000 alanine dipeptide samples. On a 24 × 24 angular grid, the histogram total variation distance to the held-out trajectory was 0.204 for the generated samples and 0.774 for the same number of uniform draws. These are bin-dependent diagnostics from one run.

### Visualize the samples

Use NumPy and Matplotlib for the plots. With `uv`, the following command plots the generated alanine sample density, the held-out MD density on the same color scale, and a signed difference map. It also prints histogram total variation. For the synthetic example, use `samples.csv` and omit `--reference data/heldout.csv`.

~~~sh
uv run --no-project --with numpy --with matplotlib python scripts/plot_density.py \
  alanine-samples.csv --reference data/heldout.csv --output ramachandran.png
~~~

Use `--bins` to change the grid resolution. For a mode that straddles the chart seam, use `--center-deg 180 0` to center the $\phi$ chart at 180°. The bin origin also changes when the shift is a noninteger number of bins, so keep the same grid when comparing TV across runs.

Record the first 32 draws at each accepted solver step, including the initial positions, and plot their actual ODE paths.

~~~sh
cargo run --release --locked -- sample --checkpoint model.bin --count 256 \
  --output samples.csv --trace transport.csv
uv run --no-project --with numpy --with matplotlib python scripts/plot_transport.py \
  transport.csv --output transport.png
~~~

The transport plot shows both the wrapped phase plane and unwrapped angles versus ODE time. Paths that cross the seam continue on the opposite edge of the phase plane. Use a finer `--ode-steps` if an angle travels more than $\pi$ in one solver step, since the plot reconstructs each step from its wrapped endpoints.

### How the CLI works

Sample $x_0$ uniformly on the torus, $x_1$ from the target data, and $t$ uniformly on $[0,1]$. The shortest geodesic displacement and the training example are

$$
\delta=\mathrm{wrap}(x_1-x_0),\qquad
x_t=\mathrm{wrap}(x_0+t\delta),\qquad
v_{\mathrm{target}}=\delta.
$$

Wrapping is componentwise. For example, going from $3$ to $-3$ radians takes a positive step of $2\pi-6$. Although chart coordinates jump at the seam, the tangent velocity stays constant along each interpolating geodesic.

The network maps $(t,\sin\phi,\cos\phi,\sin\psi,\cos\psi)$ to two tangent velocity components. It minimizes mean squared error against $\delta$. At the population optimum the regression predicts $\mathbb E[\delta\mid t,x_t]$, the velocity that transports the marginal densities along the chosen interpolation. During generation, independent uniform draws are advanced by the learned ODE. The integration wraps both midpoint stages and accepted positions, and the network inputs agree across the seam. [Flow Matching on General Geometries](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d1f9936d3be6997ffffab692977eebe6-Abstract-Conference.html) · [Burn custom training loop](https://burn.dev/books/burn/custom-training-loop.html)

| Source | Role |
| --- | --- |
| `src/torus.rs` | Wrapping, geodesic interpolation, periodic features |
| `src/lib.rs` | Burn MLP and two-angle CLI adapters |
| `src/interpolant.rs` | Geometry, regression objectives, ODE and SDE solvers |
| `src/python.rs` | NumPy interface via PyO3 |
| `src/data.rs` | CSV parsing and synthetic target |
| `src/main.rs` | Training and sampling commands, checkpoint and CSV output |

This implements the zero-added-noise interpolant and learns a proposal from samples. The generated angles describe conformational populations. Physical time evolution, score-based SDE sampling, and Boltzmann importance correction are separate extensions.
