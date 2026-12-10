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
    show_bonds: f32,

    // Playback & brush
    paused: bool,
    steps_per_frame: u32,
    brush_mode: u32,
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
    selected_org: Option<OrganismInfo>,
    follow_selected: bool,
    stats: SimStats,
    pop_history: VecDeque<(u32, u32)>, // (total_live, bonded_multicellular)
    last_frame: Instant,
    fps_smooth: f32,
    frame_counter: u64,
}

fn screen_to_world(
    cam_center: [f32; 2],
    cam_zoom: f32,
    px: [f32; 2],
    viewport: [f32; 2],
) -> [f32; 2] {
    let dx = (px[0] - viewport[0] * 0.5) / cam_zoom;
    let dy = (px[1] - viewport[1] * 0.5) / cam_zoom;
    [cam_center[0] + dx, cam_center[1] + dy]
}

fn fit_dish_zoom(viewport: [f32; 2]) -> f32 {
    let min_dim = viewport[0].min(viewport[1]).max(200.0);
    (min_dim / (DISH_RADIUS * 2.22)).clamp(0.16, 4.0)
}

impl App {
    pub fn new(initial_cells: u32, seed: u64) -> Self {
        Self {
            gpu: None,
            initial_cells,
            seed,
            cam_center: DISH_CENTER,
            cam_zoom: 0.42,
            lens_mode: 0,
            show_fields: 1.0,
            glow_intensity: 1.0,
            show_bonds: 1.0,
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
            selected_org: None,
            follow_selected: false,
            stats: SimStats::default(),
            pop_history: VecDeque::with_capacity(180),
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
        gpu.sim.params.selected_cell = self.selected_cell.unwrap_or(INVALID_CELL);
        gpu.sim.params.selected_organism = self
            .selected_org
            .map(|o| o.organism_id)
            .unwrap_or(INVALID_CELL);

        if !self.paused && self.steps_per_frame > 0 {
            gpu.sim
                .step_batch(&gpu.device, &gpu.queue, self.steps_per_frame);
        }

        if self.frame_counter == 1 || self.frame_counter % 10 == 0 {
            self.stats = gpu.sim.read_stats(&gpu.device, &gpu.queue, true);
            if self.pop_history.len() >= 180 {
                self.pop_history.pop_front();
            }
            self.pop_history
                .push_back((self.stats.live_count, self.stats.bonded_cells));
        }

        if let Some(sel) = self.selected_cell {
            if let Some((cell, genome)) = gpu.sim.read_cell(&gpu.device, &gpu.queue, sel) {
                if self.follow_selected {
                    self.cam_center = cell.pos;
                }
                self.selected_data = Some((cell, genome));
            } else {
                self.selected_cell = None;
                self.selected_data = None;
                self.selected_org = None;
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
            dish_radius: DISH_RADIUS,
            time: gpu.sim.params.time,
            lens_mode: self.lens_mode,
            field_res: FIELD_RES,
            selected_cell: self.selected_cell.unwrap_or(INVALID_CELL),
            selected_organism: self
                .selected_org
                .map(|o| o.organism_id)
                .unwrap_or(INVALID_CELL),
            show_fields: self.show_fields,
            glow_intensity: self.glow_intensity,
            show_bonds: self.show_bonds,
            brush_active: if self.right_dragging { 1.0 } else { 0.0 },
            brush_pos_rad: [
                brush_world[0],
                brush_world[1],
                self.brush_radius,
                gpu.sim.params.lamp_angle,
            ],
        };

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame_encoder"),
            });

        gpu.renderer
            .render_into(&gpu.queue, &mut encoder, &view, &gpu.sim, &cam_uniform);

        let raw_input = gpu.egui_state.take_egui_input(&gpu.window);
        let mut step_once = false;
        let mut reset_request: Option<u32> = None;
        let mut center_reset = false;
        let mut locate_biggest = false;
        let mut clear_selection = false;

        let full_output = gpu.egui_ctx.run(raw_input, |ctx| {
            let panel_frame = egui::Frame::window(&ctx.style())
                .fill(egui::Color32::from_rgba_unmultiplied(10, 16, 26, 214))
                .stroke(egui::Stroke::new(
                    1.0_f32,
                    egui::Color32::from_rgba_unmultiplied(70, 125, 155, 95),
                ));

            egui::Window::new("PRIMORDIAL  •  Sealed Petri Dish")
                .default_pos([14.0, 14.0])
                .default_width(312.0)
                .resizable(false)
                .collapsible(true)
                .open(&mut self.hud_open)
                .frame(panel_frame)
                .show(ctx, |ui| {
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
                    let multi_pct = if self.stats.live_count > 0 {
                        (self.stats.bonded_cells as f32 / self.stats.live_count as f32) * 100.0
                    } else {
                        0.0
                    };
                    egui::Grid::new("eco_stats")
                        .num_columns(2)
                        .spacing([12.0, 2.0])
                        .show(ui, |ui| {
                            ui.label("Live Cells");
                            ui.strong(format!("{} / {}", self.stats.live_count, MAX_CELLS));
                            ui.end_row();

                            ui.label("Multicellular Tissue");
                            ui.colored_label(
                                egui::Color32::from_rgb(185, 140, 255),
                                format!(
                                    "{:.1}%  ({} bonds, {} core)",
                                    multi_pct, self.stats.total_bonds, self.stats.multi_core_cells
                                ),
                            );
                            ui.end_row();

                            ui.label("Giant Cells / Avg R");
                            ui.label(format!(
                                "{}  |  r={:.2}",
                                self.stats.giant_cells, self.stats.avg_radius
                            ));
                            ui.end_row();

                            ui.label("Max Gen / Avg ATP");
                            ui.label(format!(
                                "Gen {}  |  {:.2} ATP",
                                self.stats.max_generation, self.stats.avg_energy
                            ));
                            ui.end_row();

                            ui.label("Births / Deaths");
                            ui.label(format!(
                                "+{} / -{}",
                                self.stats.births, self.stats.deaths
                            ));
                            ui.end_row();
                        });

                    // Closed-dish Conservation of Matter bar (Biomass + Minerals + Organics = Total)
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.small("Conserved Dish Mass:");
                        ui.strong(format!("{:.0}", self.stats.total_mass));
                    });
                    let tot_m = self.stats.total_mass.max(1.0);
                    let (mrect, _) = ui.allocate_exact_size(
                        egui::vec2(ui.available_width(), 9.0),
                        egui::Sense::hover(),
                    );
                    let mp = ui.painter();
                    let mw = mrect.width();
                    let mut mx = mrect.min.x;
                    for (frac, col) in [
                        (
                            self.stats.total_biomass / tot_m,
                            egui::Color32::from_rgb(55, 230, 155),
                        ),
                        (
                            self.stats.total_organics / tot_m,
                            egui::Color32::from_rgb(245, 175, 50),
                        ),
                        (
                            self.stats.total_minerals / tot_m,
                            egui::Color32::from_rgb(55, 165, 205),
                        ),
                    ] {
                        let sw = (frac * mw).max(0.0);
                        mp.rect_filled(
                            egui::Rect::from_min_size(
                                egui::pos2(mx, mrect.min.y),
                                egui::vec2(sw, mrect.height()),
                            ),
                            0.0,
                            col,
                        );
                        mx += sw;
                    }
                    ui.small(format!(
                        "Bio {:.0} ({:.0}%) • Org {:.0} ({:.0}%) • Min {:.0} ({:.0}%)",
                        self.stats.total_biomass,
                        (self.stats.total_biomass / tot_m) * 100.0,
                        self.stats.total_organics,
                        (self.stats.total_organics / tot_m) * 100.0,
                        self.stats.total_minerals,
                        (self.stats.total_minerals / tot_m) * 100.0,
                    ));

                    // Live expressed cellular role breakdown bar
                    ui.add_space(4.0);
                    let (rect, _) = ui.allocate_exact_size(
                        egui::vec2(ui.available_width(), 12.0),
                        egui::Sense::hover(),
                    );
                    let p = ui.painter();
                    let w = rect.width();
                    let mut x = rect.min.x;
                    let segs = [
                        (self.stats.avg_photo, egui::Color32::from_rgb(30, 235, 135)),
                        (self.stats.avg_chemo, egui::Color32::from_rgb(248, 175, 42)),
                        (self.stats.avg_motil, egui::Color32::from_rgb(60, 222, 252)),
                        (self.stats.avg_store, egui::Color32::from_rgb(182, 120, 250)),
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
                            egui::Color32::from_rgb(30, 235, 135),
                            format!("Photo {:.0}%", self.stats.avg_photo * 100.0),
                        );
                        ui.colored_label(
                            egui::Color32::from_rgb(248, 175, 42),
                            format!("Chemo {:.0}%", self.stats.avg_chemo * 100.0),
                        );
                        ui.colored_label(
                            egui::Color32::from_rgb(60, 222, 252),
                            format!("Cilia {:.0}%", self.stats.avg_motil * 100.0),
                        );
                        ui.colored_label(
                            egui::Color32::from_rgb(182, 120, 250),
                            format!("Core {:.0}%", self.stats.avg_store * 100.0),
                        );
                    });

                    // Dual rolling sparkline: total population (cyan) + multicellular tissue (violet)
                    if self.pop_history.len() > 2 {
                        let (srect, _) = ui.allocate_exact_size(
                            egui::vec2(ui.available_width(), 38.0),
                            egui::Sense::hover(),
                        );
                        let sp = ui.painter();
                        sp.rect_filled(
                            srect,
                            3.0,
                            egui::Color32::from_rgba_unmultiplied(6, 12, 20, 185),
                        );
                        let max_p = self
                            .pop_history
                            .iter()
                            .map(|(tot, _)| *tot)
                            .max()
                            .unwrap_or(1000)
                            .max(1000) as f32;
                        let n = self.pop_history.len() as f32;
                        let tot_pts: Vec<egui::Pos2> = self
                            .pop_history
                            .iter()
                            .enumerate()
                            .map(|(i, &(val, _))| {
                                let px = srect.min.x + (i as f32 / (n - 1.0)) * srect.width();
                                let py = srect.max.y
                                    - (val as f32 / max_p) * (srect.height() - 4.0)
                                    - 2.0;
                                egui::pos2(px, py)
                            })
                            .collect();
                        let multi_pts: Vec<egui::Pos2> = self
                            .pop_history
                            .iter()
                            .enumerate()
                            .map(|(i, &(_, bval))| {
                                let px = srect.min.x + (i as f32 / (n - 1.0)) * srect.width();
                                let py = srect.max.y
                                    - (bval as f32 / max_p) * (srect.height() - 4.0)
                                    - 2.0;
                                egui::pos2(px, py)
                            })
                            .collect();
                        sp.add(egui::Shape::line(
                            tot_pts,
                            egui::Stroke::new(1.4_f32, egui::Color32::from_rgb(95, 225, 205)),
                        ));
                        sp.add(egui::Shape::line(
                            multi_pts,
                            egui::Stroke::new(1.6_f32, egui::Color32::from_rgb(185, 130, 255)),
                        ));
                    }

                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui.button("🔬 Find Biggest Organism").clicked() {
                            locate_biggest = true;
                        }
                        if ui.button("Fit Dish").clicked() {
                            center_reset = true;
                        }
                    });

                    ui.separator();
                    ui.label("Microscope Lens (keys 1–4)");
                    ui.horizontal(|ui| {
                        for (id, name) in [
                            (0u32, "Microscope"),
                            (1, "Chemistry"),
                            (2, "Roles"),
                            (3, "ATP Flow"),
                        ] {
                            if ui.selectable_label(self.lens_mode == id, name).clicked() {
                                self.lens_mode = id;
                            }
                        }
                    });
                    ui.add(
                        egui::Slider::new(&mut self.show_bonds, 0.0..=1.5)
                            .text("Tissue Bridges"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.show_fields, 0.0..=1.5).text("Fluid Fields"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.glow_intensity, 0.2..=2.0)
                            .text("Biolum Glow"),
                    );

                    ui.separator();
                    ui.collapsing("Lamp & Physics (Closed Dish)", |ui| {
                        ui.add(
                            egui::Slider::new(&mut gpu.sim.params.light_intensity, 0.0..=2.2)
                                .text("Lamp Brightness"),
                        );
                        ui.add(
                            egui::Slider::new(
                                &mut gpu.sim.params.lamp_angle,
                                -std::f32::consts::PI..=std::f32::consts::PI,
                            )
                            .text("Lamp Angle"),
                        );
                        let mut dn = gpu.sim.params.day_night_cycle != 0;
                        if ui.checkbox(&mut dn, "Day / Night Cycle").changed() {
                            gpu.sim.params.day_night_cycle = u32::from(dn);
                        }
                        ui.add(
                            egui::Slider::new(&mut gpu.sim.params.mutation_scale, 0.0..=3.0)
                                .text("Mutation Rate"),
                        );
                        ui.add(
                            egui::Slider::new(
                                &mut gpu.sim.params.bond_stiffness_scale,
                                0.3..=2.2,
                            )
                            .text("Tissue Stiffness"),
                        );
                        ui.add(
                            egui::Slider::new(&mut gpu.sim.params.fluid_drag, 0.8..=6.0)
                                .text("Fluid Viscosity"),
                        );
                    });

                    ui.collapsing("Pipette (Right-Drag)", |ui| {
                        ui.horizontal(|ui| {
                            for (id, name) in [
                                (1u32, "Drop Organics"),
                                (2, "Drop Minerals"),
                                (3, "Spotlight"),
                            ] {
                                if ui.selectable_label(self.brush_mode == id, name).clicked() {
                                    self.brush_mode = id;
                                }
                            }
                        });
                        ui.add(
                            egui::Slider::new(&mut self.brush_radius, 20.0..=220.0)
                                .text("Pipette Radius"),
                        );
                    });

                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui.button("Re-seed 16k").clicked() {
                            reset_request = Some(16_000);
                        }
                        if ui.button("Re-seed 32k").clicked() {
                            reset_request = Some(32_000);
                        }
                    });
                    ui.small("Left-drag: pan • Scroll: zoom • Click cell: inspect organism");
                });

            // Live Organism + Cell Differentiation Inspector
            if let (Some(sel_id), Some((cell, g))) = (self.selected_cell, self.selected_data) {
                let bcount = (cell.state_flags >> 8) & 15;
                let expr = express_phenotype(&g, bcount, cell.morph[0]);
                let title = if let Some(org) = self.selected_org {
                    if org.cell_count > 1 {
                        format!("Organism ({} cells) • Cell #{sel_id}", org.cell_count)
                    } else {
                        format!("Solitary Cell #{sel_id} (Gen {})", cell.generation)
                    }
                } else {
                    format!("Cell #{sel_id} (Gen {})", cell.generation)
                };

                egui::Window::new(title)
                    .anchor(egui::Align2::RIGHT_BOTTOM, [-14.0, -14.0])
                    .default_width(292.0)
                    .resizable(false)
                    .frame(panel_frame)
                    .show(ctx, |ui| {
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut self.follow_selected, "Follow");
                            if ui.button("Zoom In").clicked() {
                                self.cam_center = cell.pos;
                                self.cam_zoom = self.cam_zoom.max(8.5);
                            }
                            if ui.button("Close").clicked() {
                                clear_selection = true;
                            }
                        });

                        if let Some(org) = self.selected_org {
                            if org.cell_count > 1 {
                                ui.separator();
                                ui.strong(format!(
                                    "Multicellular Body: {} cells  |  {:.1} ATP  |  avg {:.1} bonds",
                                    org.cell_count, org.total_energy, org.avg_bonds
                                ));
                                ui.small(format!(
                                    "Max Cell r={:.1}  •  Roles: {} Photo, {} Chemo, {} Cilia, {} Core",
                                    org.max_radius,
                                    org.photo_cells,
                                    org.chemo_cells,
                                    org.motile_cells,
                                    org.core_storage_cells
                                ));
                            }
                        }

                        ui.separator();
                        ui.label(format!(
                            "Cell ATP: {:.2}  |  r={:.2}  |  Bonds: {}/{}  |  MorphA: {:.2}",
                            cell.energy,
                            cell.radius,
                            bcount,
                            (g.morpho_genes[2] * 6.0).round() as u32,
                            cell.morph[0]
                        ));
                        ui.add_space(3.0);
                        ui.strong("Live Gene-Regulated Role (This Cell)");
                        for (lbl, val, col) in [
                            ("Photosynthesis", expr[0], egui::Color32::from_rgb(30, 235, 135)),
                            ("Chemotrophy", expr[1], egui::Color32::from_rgb(248, 175, 42)),
                            ("Cilia / Motility", expr[2], egui::Color32::from_rgb(60, 222, 252)),
                            ("Core Storage / Wall", expr[3], egui::Color32::from_rgb(182, 120, 250)),
                        ] {
                            ui.add(
                                egui::ProgressBar::new(val.clamp(0.0, 1.0))
                                    .fill(col)
                                    .text(format!("{lbl}: {:.0}%", val * 100.0)),
                            );
                        }
                        ui.add_space(3.0);
                        ui.strong("Body-Plan DNA (Shared Across Organism)");
                        ui.small(format!(
                            "Target Max Radius: {:.1}  |  Adhesion: {:.0}%  |  Cross-link: {:.0}%",
                            2.5 + g.morpho_genes[0] * 5.7,
                            g.morpho_genes[1] * 100.0,
                            g.tissue_genes[1] * 100.0,
                        ));
                        ui.small(format!(
                            "Bud Angle: {:+.2} rad  |  Vascular Flow: {:.0}%  |  Gen {}",
                            g.morpho_genes[3] * 2.35,
                            g.tissue_genes[2] * 100.0,
                            cell.generation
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

        if step_once {
            gpu.sim.step_batch(&gpu.device, &gpu.queue, 1);
        }
        if locate_biggest {
            if let Some((pos, _, _)) = gpu
                .sim
                .find_largest_organism_center(&gpu.device, &gpu.queue)
            {
                self.cam_center = pos;
                self.cam_zoom = self.cam_zoom.max(6.5);
                if let Some((idx, cell, genome, org)) =
                    gpu.sim
                        .pick_nearest_cell(&gpu.device, &gpu.queue, pos, 30.0)
                {
                    self.selected_cell = Some(idx);
                    self.selected_data = Some((cell, genome));
                    self.selected_org = Some(org);
                    self.follow_selected = true;
                }
            }
        }
        if let Some(cnt) = reset_request {
            self.seed = self.seed.wrapping_add(1);
            gpu.sim.reset(&gpu.queue, cnt, self.seed);
            self.pop_history.clear();
            self.selected_cell = None;
            self.selected_data = None;
            self.selected_org = None;
            self.follow_selected = false;
        }
        if center_reset {
            self.cam_center = DISH_CENTER;
            self.cam_zoom = fit_dish_zoom(vp);
            self.follow_selected = false;
        }
        if clear_selection {
            self.selected_cell = None;
            self.selected_data = None;
            self.selected_org = None;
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
            .with_title("Primordial — GPU Multicellular Morphogenesis Simulation")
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
        self.cam_center = DISH_CENTER;
        self.cam_zoom = fit_dish_zoom([size.width.max(1) as f32, size.height.max(1) as f32]);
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
                    self.cam_center[0] = (self.cam_center[0] - dx / self.cam_zoom)
                        .clamp(DISH_CENTER[0] - DISH_RADIUS * 1.35, DISH_CENTER[0] + DISH_RADIUS * 1.35);
                    self.cam_center[1] = (self.cam_center[1] - dy / self.cam_zoom)
                        .clamp(DISH_CENTER[1] - DISH_RADIUS * 1.35, DISH_CENTER[1] + DISH_RADIUS * 1.35);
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
                        if self.left_drag_dist < 5.0 {
                            let vp = [gpu.config.width as f32, gpu.config.height as f32];
                            let wpos =
                                screen_to_world(self.cam_center, self.cam_zoom, self.cursor_px, vp);
                            let pick_rad = (20.0 / self.cam_zoom).clamp(8.0, 45.0);
                            if let Some((idx, cell, genome, org)) = gpu.sim.pick_nearest_cell(
                                &gpu.device,
                                &gpu.queue,
                                wpos,
                                pick_rad,
                            ) {
                                self.selected_cell = Some(idx);
                                self.selected_data = Some((cell, genome));
                                self.selected_org = Some(org);
                            } else {
                                self.selected_cell = None;
                                self.selected_data = None;
                                self.selected_org = None;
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
                self.cam_zoom = (self.cam_zoom * factor).clamp(0.16, 36.0);
                let dx = (self.cursor_px[0] - vp[0] * 0.5) / self.cam_zoom;
                let dy = (self.cursor_px[1] - vp[1] * 0.5) / self.cam_zoom;
                self.cam_center[0] = (before[0] - dx)
                    .clamp(DISH_CENTER[0] - DISH_RADIUS * 1.35, DISH_CENTER[0] + DISH_RADIUS * 1.35);
                self.cam_center[1] = (before[1] - dy)
                    .clamp(DISH_CENTER[1] - DISH_RADIUS * 1.35, DISH_CENTER[1] + DISH_RADIUS * 1.35);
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
