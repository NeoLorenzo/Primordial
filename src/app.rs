use crate::renderer::MicroscopeRenderer;
use crate::sim::Simulation;
use crate::types::*;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

struct GpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    sim: Simulation,
    renderer: MicroscopeRenderer,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

pub struct App {
    gpu: Option<GpuState>,
    initial_cells: u32,
    seed: u64,

    // Camera state
    cam_center: [f32; 2],
    cam_zoom: f32,
    lens_mode: u32,
    show_fields: f32,
    glow_intensity: f32,

    // Playback & brush
    paused: bool,
    steps_per_frame: u32,
    brush_mode: u32, // 1=Nutrients, 2=Toxin, 3=Light, 4=Purify
    brush_radius: f32,
    hud_open: bool,

    // Pointer interaction
    cursor_px: [f32; 2],
    left_dragging: bool,
    left_drag_dist: f32,
    right_dragging: bool,

    // Selection & telemetry
    selected_cell: Option<u32>,
    selected_data: Option<(CellState, Genome)>,
    follow_selected: bool,
    stats: SimStats,
    pop_history: VecDeque<u32>,
    niche_history: VecDeque<[f32; 4]>,
    last_frame: Instant,
    fps_smooth: f32,
    frame_counter: u64,
}

fn screen_to_world(cam_center: [f32; 2], cam_zoom: f32, px: [f32; 2], viewport: [f32; 2]) -> [f32; 2] {
    let dx = (px[0] - viewport[0] * 0.5) / cam_zoom;
    let dy = (px[1] - viewport[1] * 0.5) / cam_zoom;
    [
        (cam_center[0] + dx).rem_euclid(WORLD_SIZE),
        (cam_center[1] + dy).rem_euclid(WORLD_SIZE),
    ]
}

impl App {
    pub fn new(initial_cells: u32, seed: u64) -> Self {
        Self {
            gpu: None,
            initial_cells,
            seed,
            cam_center: [WORLD_SIZE * 0.5, WORLD_SIZE * 0.5],
            cam_zoom: 0.85,
            lens_mode: 0,
            show_fields: 1.0,
            glow_intensity: 1.0,
            paused: false,
            steps_per_frame: 2,
            brush_mode: 1,
            brush_radius: 75.0,
            hud_open: true,
            cursor_px: [0.0, 0.0],
            left_dragging: false,
            left_drag_dist: 0.0,
            right_dragging: false,
            selected_cell: None,
            selected_data: None,
            follow_selected: false,
            stats: SimStats::default(),
            pop_history: VecDeque::with_capacity(180),
            niche_history: VecDeque::with_capacity(180),
            last_frame: Instant::now(),
            fps_smooth: 60.0,
            frame_counter: 0,
        }
    }

    pub fn run(mut self) -> Result<(), String> {
        let event_loop = EventLoop::new().map_err(|e| format!("EventLoop failed: {e}"))?;
        event_loop.set_control_flow(ControlFlow::Poll);
        event_loop
            .run_app(&mut self)
            .map_err(|e| format!("run_app failed: {e}"))
    }

    fn render_frame(&mut self) {
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        let now = Instant::now();
        let dt_frame = (now - self.last_frame).as_secs_f32().clamp(0.0001, 0.25);
        self.last_frame = now;
        self.fps_smooth = self.fps_smooth * 0.9 + (1.0 / dt_frame) * 0.1;
        self.frame_counter += 1;

        let vp = [gpu.config.width as f32, gpu.config.height as f32];
        let brush_world = screen_to_world(self.cam_center, self.cam_zoom, self.cursor_px, vp);

        if self.right_dragging {
            gpu.sim.params.brush_mode = self.brush_mode;
            gpu.sim.params.brush_pos_rad_str =
                [brush_world[0], brush_world[1], self.brush_radius, 1.0];
        } else {
            gpu.sim.params.brush_mode = 0;
        }
        gpu.sim.params.selected_cell = self.selected_cell.unwrap_or(u32::MAX);

        // Step GPU simulation
        if !self.paused && self.steps_per_frame > 0 {
            gpu.sim
                .step_batch(&gpu.device, &gpu.queue, self.steps_per_frame);
        }

        // Periodically read tiny 64-byte stats buffer (every 10 frames)
        if self.frame_counter == 1 || self.frame_counter % 10 == 0 {
            self.stats = gpu.sim.read_stats(&gpu.device, &gpu.queue, true);
            if self.pop_history.len() >= 180 {
                self.pop_history.pop_front();
                self.niche_history.pop_front();
            }
            self.pop_history.push_back(self.stats.live_count);
            self.niche_history.push_back([
                self.stats.avg_photo,
                self.stats.avg_chemo,
                self.stats.avg_pred,
                self.stats.avg_armor,
            ]);
        }

        // Live 160-byte readout for inspected cell
        if let Some(sel) = self.selected_cell {
            if let Some((cell, genome)) = gpu.sim.read_cell(&gpu.device, &gpu.queue, sel) {
                if self.follow_selected {
                    self.cam_center = cell.pos;
                }
                self.selected_data = Some((cell, genome));
            } else {
                // Cell died/lysed
                self.selected_cell = None;
                self.selected_data = None;
                self.follow_selected = false;
            }
        }

        let output = match gpu.surface.get_current_texture() {
            Ok(tex) => tex,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                gpu.surface.configure(&gpu.device, &gpu.config);
                return;
            }
            Err(e) => {
                log::warn!("surface error: {e:?}");
                return;
            }
        };
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let cam_uniform = CameraUniforms {
            center: self.cam_center,
            viewport: vp,
            zoom: self.cam_zoom,
            world_size: WORLD_SIZE,
            time: gpu.sim.params.time,
            lens_mode: self.lens_mode,
            field_res: FIELD_RES,
            selected_cell: self.selected_cell.unwrap_or(u32::MAX),
            show_fields: self.show_fields,
            glow_intensity: self.glow_intensity,
            brush_pos_rad: [brush_world[0], brush_world[1], self.brush_radius],
            brush_active: if self.right_dragging { 1.0 } else { 0.0 },
        };

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame_encoder"),
            });

        // 1. Render darkfield microscope fluid + cells directly from GPU compute buffers
        gpu.renderer
            .render_into(&gpu.queue, &mut encoder, &view, &gpu.sim, &cam_uniform);

        // 2. Build sleek egui HUD
        let raw_input = gpu.egui_state.take_egui_input(&gpu.window);
        let mut step_once = false;
        let mut reset_request: Option<u32> = None;
        let mut center_reset = false;
        let mut clear_selection = false;

        let full_output = gpu.egui_ctx.run(raw_input, |ctx| {
            let panel_frame = egui::Frame::window(&ctx.style())
                .fill(egui::Color32::from_rgba_unmultiplied(10, 16, 26, 212))
                .stroke(egui::Stroke::new(
                    1.0_f32,
                    egui::Color32::from_rgba_unmultiplied(70, 125, 155, 95),
                ));

            egui::Window::new("PRIMORDIAL")
                .default_pos([14.0, 14.0])
                .default_width(292.0)
                .resizable(false)
                .collapsible(true)
                .open(&mut self.hud_open)
                .frame(panel_frame)
                .show(ctx, |ui| {
                    // Header telemetry
                    ui.horizontal(|ui| {
                        ui.colored_label(
                            egui::Color32::from_rgb(100, 235, 190),
                            format!("{:.0} FPS", self.fps_smooth),
                        );
                        ui.separator();
                        let tps = if self.paused {
                            0.0
                        } else {
                            self.fps_smooth * self.steps_per_frame as f32
                        };
                        ui.label(format!("{:.0} ticks/s", tps));
                        ui.separator();
                        ui.label(format!("Tick {}", gpu.sim.params.tick));
                    });

                    ui.add_space(4.0);
                    // Playback controls
                    ui.horizontal(|ui| {
                        let play_lbl = if self.paused { "▶ Play" } else { "⏸ Pause" };
                        if ui.button(play_lbl).clicked() {
                            self.paused = !self.paused;
                        }
                        if ui.button("Step").clicked() {
                            self.paused = true;
                            step_once = true;
                        }
                        for &spd in &[1u32, 4, 12, 32, 60] {
                            let sel = !self.paused && self.steps_per_frame == spd;
                            if ui.selectable_label(sel, format!("{spd}x")).clicked() {
                                self.steps_per_frame = spd;
                                self.paused = false;
                            }
                        }
                    });

                    ui.separator();
                    // Live Ecosystem Stats
                    egui::Grid::new("eco_stats")
                        .num_columns(2)
                        .spacing([12.0, 2.0])
                        .show(ui, |ui| {
                            ui.label("Live Cells");
                            ui.strong(format!(
                                "{} / {}",
                                self.stats.live_count, MAX_CELLS
                            ));
                            ui.end_row();

                            ui.label("Max Generation");
                            ui.strong(format!("Gen {}", self.stats.max_generation));
                            ui.end_row();

                            ui.label("Avg ATP / Soup");
                            ui.label(format!(
                                "{:.2}  |  {:.0}",
                                self.stats.avg_energy, self.stats.total_nutrients
                            ));
                            ui.end_row();

                            ui.label("Births / Deaths");
                            ui.label(format!(
                                "+{} / -{}",
                                self.stats.births, self.stats.deaths
                            ));
                            ui.end_row();
                        });

                    // Metabolic niche breakdown bar
                    ui.add_space(4.0);
                    let (rect, _) = ui.allocate_exact_size(
                        egui::vec2(ui.available_width(), 12.0),
                        egui::Sense::hover(),
                    );
                    let p = ui.painter();
                    let w = rect.width();
                    let mut x = rect.min.x;
                    let segs = [
                        (self.stats.avg_photo, egui::Color32::from_rgb(35, 230, 150)),
                        (self.stats.avg_chemo, egui::Color32::from_rgb(245, 185, 50)),
                        (self.stats.avg_pred, egui::Color32::from_rgb(245, 60, 130)),
                        (self.stats.avg_armor, egui::Color32::from_rgb(130, 200, 250)),
                    ];
                    for (frac, color) in segs {
                        let sw = (frac * w).max(0.0);
                        p.rect_filled(
                            egui::Rect::from_min_size(
                                egui::pos2(x, rect.min.y),
                                egui::vec2(sw, rect.height()),
                            ),
                            0.0,
                            color,
                        );
                        x += sw;
                    }
                    ui.horizontal(|ui| {
                        ui.colored_label(
                            egui::Color32::from_rgb(35, 230, 150),
                            format!("Photo {:.0}%", self.stats.avg_photo * 100.0),
                        );
                        ui.colored_label(
                            egui::Color32::from_rgb(245, 185, 50),
                            format!("Chemo {:.0}%", self.stats.avg_chemo * 100.0),
                        );
                        ui.colored_label(
                            egui::Color32::from_rgb(245, 60, 130),
                            format!("Pred {:.0}%", self.stats.avg_pred * 100.0),
                        );
                        ui.colored_label(
                            egui::Color32::from_rgb(130, 200, 250),
                            format!("Armor {:.0}%", self.stats.avg_armor * 100.0),
                        );
                    });

                    // Mini population sparkline
                    if self.pop_history.len() > 2 {
                        let (srect, _) = ui.allocate_exact_size(
                            egui::vec2(ui.available_width(), 34.0),
                            egui::Sense::hover(),
                        );
                        let sp = ui.painter();
                        sp.rect_filled(
                            srect,
                            3.0,
                            egui::Color32::from_rgba_unmultiplied(6, 12, 20, 180),
                        );
                        let max_p = (*self.pop_history.iter().max().unwrap_or(&1)).max(1000) as f32;
                        let n = self.pop_history.len() as f32;
                        let pts: Vec<egui::Pos2> = self
                            .pop_history
                            .iter()
                            .enumerate()
                            .map(|(i, &val)| {
                                let px = srect.min.x + (i as f32 / (n - 1.0)) * srect.width();
                                let py = srect.max.y - (val as f32 / max_p) * (srect.height() - 4.0) - 2.0;
                                egui::pos2(px, py)
                            })
                            .collect();
                        sp.add(egui::Shape::line(
                            pts,
                            egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(95, 225, 205)),
                        ));
                    }

                    ui.separator();
                    // Lens selector
                    ui.label("Microscope Lens (keys 1–4)");
                    ui.horizontal(|ui| {
                        for (id, name) in [
                            (0u32, "Microscope"),
                            (1, "Soup"),
                            (2, "Niche"),
                            (3, "Energy"),
                        ] {
                            if ui.selectable_label(self.lens_mode == id, name).clicked() {
                                self.lens_mode = id;
                            }
                        }
                    });
                    ui.add(egui::Slider::new(&mut self.show_fields, 0.0..=1.5).text("Fluid Fields"));
                    ui.add(egui::Slider::new(&mut self.glow_intensity, 0.2..=2.0).text("Biolum Glow"));

                    ui.separator();
                    // Environment tuning
                    ui.collapsing("Environment & Evolution", |ui| {
                        ui.add(
                            egui::Slider::new(&mut gpu.sim.params.light_intensity, 0.0..=2.2)
                                .text("Sunlight"),
                        );
                        ui.add(
                            egui::Slider::new(&mut gpu.sim.params.nutrient_inflow, 0.0..=3.0)
                                .text("Vent Nutrients"),
                        );
                        ui.add(
                            egui::Slider::new(&mut gpu.sim.params.mutation_scale, 0.0..=3.0)
                                .text("Mutation Rate"),
                        );
                        ui.add(
                            egui::Slider::new(&mut gpu.sim.params.predation_rate, 0.0..=0.12)
                                .text("Predation"),
                        );
                        ui.add(
                            egui::Slider::new(&mut gpu.sim.params.fluid_drag, 0.8..=6.0)
                                .text("Fluid Viscosity"),
                        );
                    });

                    ui.collapsing("Petri Brush (Right-Drag)", |ui| {
                        ui.horizontal(|ui| {
                            for (id, name) in [
                                (1u32, "Nutrients"),
                                (2, "Toxin"),
                                (3, "Light"),
                                (4, "Purify"),
                            ] {
                                if ui.selectable_label(self.brush_mode == id, name).clicked() {
                                    self.brush_mode = id;
                                }
                            }
                        });
                        ui.add(
                            egui::Slider::new(&mut self.brush_radius, 20.0..=220.0)
                                .text("Brush Radius"),
                        );
                    });

                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui.button("Reset View").clicked() {
                            center_reset = true;
                        }
                        if ui.button("Re-seed 24k").clicked() {
                            reset_request = Some(24_000);
                        }
                        if ui.button("Re-seed 60k").clicked() {
                            reset_request = Some(60_000);
                        }
                    });
                    ui.small("Left-drag: pan • Scroll: zoom • Click cell: inspect • Right-drag: brush");
                });

            // Live Cell DNA Inspector (bottom-right when a cell is selected)
            if let (Some(sel_id), Some((cell, g))) = (self.selected_cell, self.selected_data) {
                egui::Window::new(format!("Cell #{sel_id}  (Gen {})", cell.generation))
                    .anchor(egui::Align2::RIGHT_BOTTOM, [-14.0, -14.0])
                    .default_width(270.0)
                    .resizable(false)
                    .frame(panel_frame)
                    .show(ctx, |ui| {
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut self.follow_selected, "Follow Camera");
                            if ui.button("Zoom In").clicked() {
                                self.cam_center = cell.pos;
                                self.cam_zoom = self.cam_zoom.max(12.0);
                            }
                            if ui.button("Close").clicked() {
                                clear_selection = true;
                            }
                        });
                        ui.separator();
                        let speed = (cell.vel[0].powi(2) + cell.vel[1].powi(2)).sqrt();
                        ui.label(format!(
                            "ATP: {:.2}   Radius: {:.2}   Age: {:.1}s   Speed: {:.1}",
                            cell.energy, cell.radius, cell.age, speed
                        ));
                        ui.add_space(4.0);
                        ui.strong("Metabolic Genome");
                        for (lbl, val, col) in [
                            ("Photosynthesis", g.traits0[0], egui::Color32::from_rgb(35, 230, 150)),
                            ("Chemotrophy", g.traits0[1], egui::Color32::from_rgb(245, 185, 50)),
                            ("Predation", g.traits0[2], egui::Color32::from_rgb(245, 60, 130)),
                            ("Membrane Armor", g.traits0[3], egui::Color32::from_rgb(130, 200, 250)),
                        ] {
                            ui.add(
                                egui::ProgressBar::new(val.clamp(0.0, 1.0))
                                    .fill(col)
                                    .text(format!("{lbl}: {:.0}%", val * 100.0)),
                            );
                        }
                        ui.add_space(4.0);
                        ui.label(format!(
                            "Motility: {:.0}%  |  Split ATP: {:.2}  |  Mut: {:.3}",
                            g.traits1[0] * 100.0,
                            1.35 + g.traits1[1] * 1.40,
                            g.traits1[2]
                        ));
                        ui.label(format!(
                            "Steer [L:{:+.2}  N:{:+.2}  P:{:+.2}  T:{:+.2}]",
                            g.steer_w[0], g.steer_w[1], g.steer_w[2], g.steer_w[3]
                        ));
                    });
            }
        });

        gpu.egui_state
            .handle_platform_output(&gpu.window, full_output.platform_output);

        let paint_jobs = gpu
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [gpu.config.width, gpu.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };

        for (id, delta) in &full_output.textures_delta.set {
            gpu.egui_renderer
                .update_texture(&gpu.device, &gpu.queue, *id, delta);
        }
        gpu.egui_renderer.update_buffers(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &paint_jobs,
            &screen_desc,
        );

        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_render_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            gpu.egui_renderer.render(
                &mut rpass.forget_lifetime(),
                &paint_jobs,
                &screen_desc,
            );
        }

        for id in &full_output.textures_delta.free {
            gpu.egui_renderer.free_texture(id);
        }

        gpu.queue.submit(Some(encoder.finish()));
        output.present();

        // Post-frame UI actions
        if step_once {
            gpu.sim.step_batch(&gpu.device, &gpu.queue, 1);
        }
        if let Some(cnt) = reset_request {
            self.seed = self.seed.wrapping_add(1);
            gpu.sim.reset(&gpu.queue, cnt, self.seed);
            self.pop_history.clear();
            self.niche_history.clear();
            self.selected_cell = None;
            self.selected_data = None;
            self.follow_selected = false;
        }
        if center_reset {
            self.cam_center = [WORLD_SIZE * 0.5, WORLD_SIZE * 0.5];
            self.cam_zoom = (vp[0].max(vp[1]) / WORLD_SIZE).max(0.75) * 1.04;
            self.follow_selected = false;
        }
        if clear_selection {
            self.selected_cell = None;
            self.selected_data = None;
            self.follow_selected = false;
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }

        let attrs = Window::default_attributes()
            .with_title("Primordial — GPU Cellular Life Simulation")
            .with_inner_size(LogicalSize::new(1440.0, 900.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let surface = instance
            .create_surface(window.clone())
            .expect("create surface");

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("No high-performance GPU adapter found");

        log::info!(
            "Using GPU: {} ({:?})",
            adapter.get_info().name,
            adapter.get_info().backend
        );

        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffers_per_shader_stage =
            adapter.limits().max_storage_buffers_per_shader_stage.min(16);
        limits.max_buffer_size = adapter.limits().max_buffer_size.min(512 * 1024 * 1024);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("primordial_device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("request_device failed");

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let sim = Simulation::new(&device, &queue, self.initial_cells, self.seed);
        let renderer = MicroscopeRenderer::new(&device, &sim, format);

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

        self.gpu = Some(GpuState {
            window,
            surface,
            device,
            queue,
            config,
            sim,
            renderer,
            egui_ctx,
            egui_state,
            egui_renderer,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        let egui_resp = gpu.egui_state.on_window_event(&gpu.window, &event);
        let ui_wants_pointer = gpu.egui_ctx.wants_pointer_input();
        let ui_wants_keyboard = gpu.egui_ctx.wants_keyboard_input();

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    gpu.config.width = new_size.width;
                    gpu.config.height = new_size.height;
                    gpu.surface.configure(&gpu.device, &gpu.config);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let new_px = [position.x as f32, position.y as f32];
                if self.left_dragging && !ui_wants_pointer {
                    let dx = new_px[0] - self.cursor_px[0];
                    let dy = new_px[1] - self.cursor_px[1];
                    self.left_drag_dist += (dx * dx + dy * dy).sqrt();
                    self.cam_center[0] =
                        (self.cam_center[0] - dx / self.cam_zoom).rem_euclid(WORLD_SIZE);
                    self.cam_center[1] =
                        (self.cam_center[1] - dy / self.cam_zoom).rem_euclid(WORLD_SIZE);
                    self.follow_selected = false;
                }
                self.cursor_px = new_px;
            }
            WindowEvent::MouseInput { state, button, .. } if !ui_wants_pointer => match button {
                MouseButton::Left => {
                    if state == ElementState::Pressed {
                        self.left_dragging = true;
                        self.left_drag_dist = 0.0;
                    } else {
                        self.left_dragging = false;
                        // Short click -> pick cell under cursor
                        if self.left_drag_dist < 5.0 {
                            let vp = [gpu.config.width as f32, gpu.config.height as f32];
                            let wpos = screen_to_world(self.cam_center, self.cam_zoom, self.cursor_px, vp);
                            let pick_rad = (18.0 / self.cam_zoom).clamp(6.0, 40.0);
                            if let Some((idx, cell, genome)) = gpu.sim.pick_nearest_cell(
                                &gpu.device,
                                &gpu.queue,
                                wpos,
                                pick_rad,
                            ) {
                                self.selected_cell = Some(idx);
                                self.selected_data = Some((cell, genome));
                            } else {
                                self.selected_cell = None;
                                self.selected_data = None;
                                self.follow_selected = false;
                            }
                        }
                    }
                }
                MouseButton::Right => {
                    self.right_dragging = state == ElementState::Pressed;
                }
                _ => {}
            },
            WindowEvent::MouseWheel { delta, .. } if !ui_wants_pointer => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => pos.y as f32 / 40.0,
                };
                let vp = [gpu.config.width as f32, gpu.config.height as f32];
                let before = screen_to_world(self.cam_center, self.cam_zoom, self.cursor_px, vp);
                let factor = (1.14f32).powf(scroll);
                let min_zoom = (vp[0].max(vp[1]) / WORLD_SIZE) * 1.02;
                self.cam_zoom = (self.cam_zoom * factor).clamp(min_zoom, 36.0);
                // Keep world point under cursor anchored while zooming!
                let dx = (self.cursor_px[0] - vp[0] * 0.5) / self.cam_zoom;
                let dy = (self.cursor_px[1] - vp[1] * 0.5) / self.cam_zoom;
                self.cam_center[0] = (before[0] - dx).rem_euclid(WORLD_SIZE);
                self.cam_center[1] = (before[1] - dy).rem_euclid(WORLD_SIZE);
            }
            WindowEvent::KeyboardInput { event, .. }
                if !ui_wants_keyboard && event.state == ElementState::Pressed =>
            {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Space => self.paused = !self.paused,
                        KeyCode::Digit1 => self.lens_mode = 0,
                        KeyCode::Digit2 => self.lens_mode = 1,
                        KeyCode::Digit3 => self.lens_mode = 2,
                        KeyCode::Digit4 => self.lens_mode = 3,
                        KeyCode::KeyH => self.hud_open = !self.hud_open,
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
            }
            _ => {
                if egui_resp.repaint {
                    gpu.window.request_redraw();
                }
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(gpu) = &self.gpu {
            gpu.window.request_redraw();
        }
    }
}
