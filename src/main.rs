use std::{
    error::Error,
    io,
    path::{Path, PathBuf},
};

use burn::{
    backend::{Autodiff, NdArray},
    module::Module,
    record::{BinFileRecorder, FullPrecisionSettings},
    tensor::backend::Backend,
};
use clap::{Parser, Subcommand};
use burn_interpolants::{
    Velocity, data, torus::uniform, train, transport, transport_with_observer,
};
use rand::{SeedableRng, rngs::StdRng};

type Cpu = NdArray<f32>;
type Training = Autodiff<Cpu>;
type AppResult = Result<(), Box<dyn Error>>;

#[derive(Parser)]
#[command(about = "Train and sample a periodic flow on the two-angle torus")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Fit the velocity field and save its weights.
    Train {
        /// CSV with phi_rad and psi_rad columns. Defaults to a synthetic mixture.
        #[arg(long)]
        data: Option<PathBuf>,
        /// Checkpoint path, with an optional .bin suffix.
        #[arg(long, default_value = "model.bin")]
        checkpoint: PathBuf,
        #[arg(long, default_value_t = 2500, value_parser = positive)]
        steps: usize,
        #[arg(long, default_value_t = 256, value_parser = positive)]
        batch_size: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Generate angle pairs by integrating a trained field.
    Sample {
        #[arg(long, default_value = "model.bin")]
        checkpoint: PathBuf,
        #[arg(long, default_value = "samples.csv")]
        output: PathBuf,
        /// Optional CSV recording the first 32 samples at each ODE step.
        #[arg(long)]
        trace: Option<PathBuf>,
        #[arg(long, default_value_t = 10000, value_parser = positive)]
        count: usize,
        #[arg(long, default_value_t = 64, value_parser = positive)]
        ode_steps: usize,
        #[arg(long, default_value_t = 123)]
        seed: u64,
    },
}

fn positive(input: &str) -> Result<usize, String> {
    let value: usize = input.parse::<usize>().map_err(|err| err.to_string())?;
    if value == 0 {
        return Err("expected a positive integer".into());
    }
    Ok(value)
}

fn resolved_path(path: &Path) -> io::Result<PathBuf> {
    if let Ok(resolved) = path.canonicalize() {
        return Ok(resolved);
    }
    let parent = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "expected a filename"))?;
    Ok(parent.canonicalize()?.join(name))
}

fn main() -> AppResult {
    let device = Default::default();
    let recorder = BinFileRecorder::<FullPrecisionSettings>::default();
    match Cli::parse().command {
        Command::Train {
            data,
            checkpoint,
            steps,
            batch_size,
            seed,
        } => {
            Training::seed(seed);
            let mut rng = StdRng::seed_from_u64(seed);
            let target = match data {
                Some(path) => data::read_csv(&path)?,
                None => data::synthetic(50_000, &mut rng),
            };
            eprintln!("Training on {} angle pairs", target.len());
            let model = train::<Training>(&target, steps, batch_size, &mut rng, &device);
            model.save_file(checkpoint, &recorder)?;
        }
        Command::Sample {
            checkpoint,
            output,
            trace,
            count,
            ode_steps,
            seed,
        } => {
            if let Some(path) = &trace {
                let destination = resolved_path(path)?;
                if destination == resolved_path(&output)?
                    || destination == resolved_path(&checkpoint.with_extension("bin"))?
                {
                    return Err(
                        "--trace must use a separate path from the samples and checkpoint".into(),
                    );
                }
            }
            let model = Velocity::<Cpu>::new(&device).load_file(checkpoint, &recorder, &device)?;
            let mut rng = StdRng::seed_from_u64(seed);
            let mut writer = csv::Writer::from_path(&output)?;
            writer.write_record(["phi_rad", "psi_rad"])?;
            for offset in (0..count).step_by(512) {
                let mut samples: Vec<_> = (0..(count - offset).min(512))
                    .map(|_| uniform(&mut rng))
                    .collect();
                if let Some(path) = trace.as_ref().filter(|_| offset == 0) {
                    let mut trace_writer = csv::Writer::from_path(path)?;
                    trace_writer.write_record(["sample", "step", "time", "phi_rad", "psi_rad"])?;
                    transport_with_observer(
                        &model,
                        &mut samples,
                        ode_steps,
                        &device,
                        |step, positions| {
                            let time = step as f64 / ode_steps as f64;
                            for (id, &[phi, psi]) in positions.iter().take(32).enumerate() {
                                trace_writer.serialize((id, step, time, phi, psi))?;
                            }
                            Ok::<(), csv::Error>(())
                        },
                    )?;
                    trace_writer.flush()?;
                } else {
                    transport(&model, &mut samples, ode_steps, &device);
                }
                for sample in samples {
                    writer.serialize(sample)?;
                }
            }
            writer.flush()?;
            eprintln!("Wrote {count} angle pairs to {}", output.display());
        }
    }
    Ok(())
}
