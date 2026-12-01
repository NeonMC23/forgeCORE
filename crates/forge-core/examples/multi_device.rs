//! Real multi-device generation probe.
//!
//! Loads a GGUF across explicit native device indices, runs a short greedy
//! decode, and prints native placement readback. The caller chooses the devices;
//! nothing is inferred or silently substituted.
//!
//! ```text
//! FORGE_LLAMA_DIR=/path/to/native cargo run -p forge-core --example multi_device -- \
//!     model.gguf 0,1 100 0.5,0.5
//! ```

use forge_core::{
    BatchBuilder, Context, ContextOptions, DeviceType, EncodeOptions, GpuLayers, Model,
    ModelOptions, SplitMode, Tokenizer,
};

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0u32;
    let mut best_value = f32::NEG_INFINITY;
    for (index, value) in values.iter().enumerate() {
        if *value > best_value {
            best_value = *value;
            best = index as u32;
        }
    }
    best
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: multi_device MODEL.gguf INDICES LAYERS SPLIT")?;
    let indices: Vec<usize> = args
        .next()
        .ok_or("missing device indices")?
        .split(',')
        .map(|value| value.parse::<usize>())
        .collect::<Result<_, _>>()?;
    let layers: u32 = args.next().unwrap_or_else(|| "100".to_string()).parse()?;
    let split: Vec<f32> = match args.next() {
        Some(value) => value
            .split(',')
            .map(|part| part.parse::<f32>())
            .collect::<Result<_, _>>()?,
        None => {
            let each = 1.0 / indices.len().max(1) as f32;
            vec![each; indices.len()]
        }
    };

    let registry = forge_core::enumerate_devices();
    let mut devices = Vec::new();
    for index in &indices {
        let device = registry
            .iter()
            .find(|device| device.index == *index)
            .ok_or_else(|| format!("registry index {index} does not exist"))?;
        if device.device_type == DeviceType::Cpu {
            return Err(format!("registry index {index} is CPU; choose GPU indices").into());
        }
        devices.push(device.clone());
    }

    let mut options = ModelOptions::default();
    options.gpu_layers = GpuLayers::Count(layers);
    options.split_mode = SplitMode::Layer;
    options.main_gpu = 0;
    options.tensor_split = Some(split.clone());
    options.devices = Some(devices.clone());
    let model = Model::load_with_options(std::path::Path::new(&path), &options)?;

    println!(
        "loaded: effective_gpu_layers={} output_device={:?}",
        model.effective_gpu_layers()?,
        model.output_device_type()?
    );
    for layer in 0..model.n_layer()? {
        print!("{}:{:?} ", layer, model.layer_device_type(layer)?);
    }
    println!();

    let tokenizer = Tokenizer::open(&model)?;
    let mut encode = EncodeOptions::default();
    encode.add_special = true;
    encode.parse_special = true;
    let prompt = "The capital of France is";
    let tokens = tokenizer.encode(prompt, &encode)?;
    let mut context_options = ContextOptions::default();
    context_options.n_ctx = 256;
    context_options.n_threads = 4;
    context_options.n_threads_batch = 4;
    let mut context = Context::open(&model, &context_options)?;

    let mut builder = BatchBuilder::new(model.vocab_size()?);
    for (offset, token) in tokens.iter().enumerate() {
        builder.push(
            *token,
            u32::try_from(offset)?,
            offset + 1 == tokens.len(),
        )?;
    }
    context.decode(&builder.build()?)?;
    let mut logits = context.logits(u32::try_from(tokens.len() - 1)?)?;
    let mut generated = Vec::new();
    let start = u32::try_from(tokens.len())?;
    for position in start..start + 8 {
        let next = argmax(logits.values());
        generated.push(next);
        let mut builder = BatchBuilder::new(model.vocab_size()?);
        builder.push(next, position, true)?;
        context.decode(&builder.build()?)?;
        logits = context.logits(0)?;
    }
    println!("prompt_tokens={tokens:?}");
    println!("generated={generated:?}");
    println!("text={:?}", tokenizer.decode(&generated, &Default::default())?);
    Ok(())
}
