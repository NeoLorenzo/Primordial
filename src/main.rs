mod app;
mod renderer;
mod sim;
mod types;

use crate::renderer::MicroscopeRenderer;
use crate::sim::Simulation;
use crate::types::*;
use std::time::Instant;

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let args: Vec<String> = std::env::args().collect();
    let mut bench_ticks: Option<u32> = None;
    let mut initial_cells: u32 = 28_000;
    let mut seed: u64 = 42;
    let mut screenshot_path: Option<String> = None;
    let mut closeup_path: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--bench" => {
                i += 1;
                if i < args.len() {
                    bench_ticks = args[i].parse().ok();
                }
            }
            "--initial" => {
                i += 1;
                if i < args.len() {
                    if let Ok(v) = args[i].parse() {
                        initial_cells = v;
                    }
                }
            }
            "--seed" => {
                i += 1;
                if i < args.len() {
                    if let Ok(v) = args[i].parse() {
                        seed = v;
                    }
                }
            }
            "--screenshot" => {
                i += 1;
                if i < args.len() {
                    screenshot_path = Some(args[i].clone());
                }
            }
            "--closeup" => {
                i += 1;
                if i < args.len() {
                    closeup_path = Some(args[i].clone());
                }
            }
            _ => {}
        }
        i += 1;
    }

    if let Some(ticks) = bench_ticks {
        run_headless_bench(ticks, initial_cells, seed, screenshot_path, closeup_path);
    } else {
        if let Err(e) = app::App::new(initial_cells, seed).run() {
            eprintln!("Primordial error: {e}");
            std::process::exit(1);
        }
    }
}

fn run_headless_bench(
    ticks: u32,
    initial_cells: u32,
    seed: u64,
    screenshot_path: Option<String>,
    closeup_path: Option<String>,
) {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("No GPU adapter found");

    let info = adapter.get_info();
    println!("GPU: {} ({:?})", info.name, info.backend);

    let mut limits = wgpu::Limits::default();
    limits.max_storage_buffers_per_shader_stage =
        adapter.limits().max_storage_buffers_per_shader_stage.min(16);
    limits.max_buffer_size = adapter.limits().max_buffer_size.min(512 * 1024 * 1024);

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("bench_device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .expect("request_device failed");

    let mut sim = Simulation::new(&device, &queue, initial_cells, seed);
    let s0 = sim.read_stats(&device, &queue, true);
    println!(
        "Tick     0 | cells={:6} | gen={:3} | avgE={:.2} | nutr={:7.1} | photo={:.2} chemo={:.2} pred={:.2} armor={:.2} mot={:.2}",
        s0.live_count,
        s0.max_generation,
        s0.avg_energy,
        s0.total_nutrients,
        s0.avg_photo,
        s0.avg_chemo,
        s0.avg_pred,
        s0.avg_armor,
        s0.avg_motility
    );

    let sample_interval = (ticks / 8).clamp(50, 500);
    let t_start = Instant::now();
    let mut done = 0u32;
    while done < ticks {
        let step = sample_interval.min(ticks - done);
        sim.step_batch(&device, &queue, step);
        done += step;
        let s = sim.read_stats(&device, &queue, true);
        println!(
            "Tick {:5} | cells={:6} | gen={:3} | +{:5}/-{:5} | avgE={:.2} | nutr={:7.1} | P={:.2} C={:.2} Pr={:.2} A={:.2} M={:.2} | spec(P:{},C:{},Pr:{},A:{})",
            done,
            s.live_count,
            s.max_generation,
            s.births,
            s.deaths,
            s.avg_energy,
            s.total_nutrients,
            s.avg_photo,
            s.avg_chemo,
            s.avg_pred,
            s.avg_armor,
            s.avg_motility,
            s.photo_specialists,
            s.chemo_specialists,
            s.pred_specialists,
            s.armor_specialists,
        );
    }
    device.poll(wgpu::Maintain::Wait);
    let elapsed = t_start.elapsed().as_secs_f64();
    let ms_per_tick = (elapsed * 1000.0) / (ticks.max(1) as f64);
    println!(
        "Benchmark complete: {} ticks in {:.3}s ({:.3} ms/tick, {:.0} ticks/sec)",
        ticks,
        elapsed,
        ms_per_tick,
        ticks as f64 / elapsed.max(1e-6)
    );

    if screenshot_path.is_some() || closeup_path.is_some() {
        let renderer = MicroscopeRenderer::new(&device, &sim, wgpu::TextureFormat::Rgba8Unorm);

        if let Some(path) = screenshot_path {
            let cam = CameraUniforms {
                center: [WORLD_SIZE * 0.5, WORLD_SIZE * 0.5],
                viewport: [1600.0, 1000.0],
                zoom: 0.82,
                world_size: WORLD_SIZE,
                time: sim.params.time,
                lens_mode: 0,
                field_res: FIELD_RES,
                selected_cell: u32::MAX,
                show_fields: 1.0,
                glow_intensity: 1.1,
                brush_pos_rad: [0.0; 3],
                brush_active: 0.0,
            };
            renderer
                .render_to_png(&device, &queue, &sim, &cam, 1600, 1000, &path)
                .expect("macro screenshot failed");
            println!("Saved macro microscope render -> {path}");
        }

        if let Some(path) = closeup_path {
            // Pick a live cell near a busy sunlit/border patch so close-up shows rich action!
            let focus = sim
                .pick_nearest_cell(&device, &queue, [WORLD_SIZE * 0.42, WORLD_SIZE * 0.48], 500.0)
                .map(|(_, c, _)| c.pos)
                .unwrap_or([WORLD_SIZE * 0.5, WORLD_SIZE * 0.5]);

            let cam = CameraUniforms {
                center: focus,
                viewport: [1600.0, 1000.0],
                zoom: 8.5,
                world_size: WORLD_SIZE,
                time: sim.params.time,
                lens_mode: 0,
                field_res: FIELD_RES,
                selected_cell: u32::MAX,
                show_fields: 1.0,
                glow_intensity: 1.05,
                brush_pos_rad: [0.0; 3],
                brush_active: 0.0,
            };
            renderer
                .render_to_png(&device, &queue, &sim, &cam, 1600, 1000, &path)
                .expect("closeup screenshot failed");
            println!("Saved close-up microscope render -> {path}");
        }
    }
}
