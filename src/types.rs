use bytemuck::{Pod, Zeroable};

pub const MAX_CELLS: u32 = 131_072; // 128K cells
pub const WORLD_SIZE: f32 = 2048.0;
pub const FIELD_RES: u32 = 512;
pub const FIELD_CELLS: u32 = FIELD_RES * FIELD_RES;
pub const GRID_DIM: u32 = 128; // 16x16 world units per spatial bucket
pub const GRID_CELLS: u32 = GRID_DIM * GRID_DIM; // 16,384 buckets
pub const GRID_BLOCKS: u32 = GRID_CELLS / 256; // 64 blocks

/// Hot per-cell physical & visual state (64 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CellState {
    pub pos: [f32; 2],
    pub vel: [f32; 2],
    pub angle: f32,
    pub radius: f32,
    pub energy: f32,
    pub age: f32,
    pub alive: u32, // 0 = dead/free, 1 = alive, 2 = dying (pending reclaim)
    pub generation: u32,
    pub species_id: u32,
    pub state_flags: u32,
    pub color_tint: [f32; 4], // rgb = metabolic color, a = organelle glow / activity
}

/// Compact mutable genome per cell (96 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Genome {
    /// Normalized metabolic budget: [photo, chemo, pred, armor] (sums to 1.0)
    pub traits0: [f32; 4],
    /// Life history & morphology: [motility, split_threshold_norm, mutation_rate, kin_marker]
    pub traits1: [f32; 4],
    /// Steering weights: [light_side, nutr_side, pher_side, neighbor_side]
    pub steer_w: [f32; 4],
    /// Thrust weights: [light_fwd, nutr_fwd, energy_norm, bias]
    pub thrust_w: [f32; 4],
    /// Secretion weights: [pher_on_energy, pher_on_crowd, toxin_rate, pher_bias]
    pub secret_w: [f32; 4],
    /// Extra morphology/behavior: [split_angle_bias, elasticity, pulse_freq, prey_seek]
    pub extra_w: [f32; 4],
}

/// Simulation parameters uploaded once per sub-step (128 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SimParams {
    pub world_size: f32,
    pub dt: f32,
    pub time: f32,
    pub tick: u32,

    pub max_cells: u32,
    pub grid_dim: u32,
    pub field_res: u32,
    pub _pad0: u32,

    pub light_intensity: f32,
    pub nutrient_inflow: f32,
    pub mutation_scale: f32,
    pub fluid_drag: f32,

    pub basal_cost: f32,
    pub predation_rate: f32,
    pub diffusion_rate: f32,
    pub toxin_potency: f32,

    /// Interactive brush: [world_x, world_y, radius, strength]
    pub brush_pos_rad_str: [f32; 4],
    /// Brush mode: 0 = off, 1 = nutrients, 2 = toxin, 3 = light pulse, 4 = clear
    pub brush_mode: u32,
    pub selected_cell: u32, // u32::MAX if none
    pub _pad1: [u32; 2],
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            world_size: WORLD_SIZE,
            dt: 0.05,
            time: 0.0,
            tick: 0,
            max_cells: MAX_CELLS,
            grid_dim: GRID_DIM,
            field_res: FIELD_RES,
            _pad0: 0,
            light_intensity: 1.0,
            nutrient_inflow: 1.0,
            mutation_scale: 1.0,
            fluid_drag: 2.6,
            basal_cost: 0.0024,
            predation_rate: 0.048,
            diffusion_rate: 0.14,
            toxin_potency: 0.012,
            brush_pos_rad_str: [0.0; 4],
            brush_mode: 0,
            selected_cell: u32::MAX,
            _pad1: [0; 2],
        }
    }
}

/// GPU-reduced per-frame ecosystem statistics (64 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct StatsGpu {
    pub live_count: u32,
    pub max_generation: u32,
    pub births: u32,
    pub deaths: u32,
    pub sum_energy_fp: u32,     // scaled by 64
    pub sum_photo_fp: u32,      // scaled by 1024
    pub sum_chemo_fp: u32,      // scaled by 1024
    pub sum_pred_fp: u32,       // scaled by 1024
    pub sum_armor_fp: u32,      // scaled by 1024
    pub sum_motility_fp: u32,   // scaled by 1024
    pub sum_nutrients_fp: u32,  // scaled by 64
    pub photo_specialists: u32, // photo > 0.45
    pub chemo_specialists: u32, // chemo > 0.45
    pub pred_specialists: u32,  // pred > 0.35
    pub armor_specialists: u32, // armor > 0.35
    pub _pad: u32,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct SimStats {
    pub live_count: u32,
    pub max_generation: u32,
    pub births: u32,
    pub deaths: u32,
    pub avg_energy: f32,
    pub total_nutrients: f32,
    pub avg_photo: f32,
    pub avg_chemo: f32,
    pub avg_pred: f32,
    pub avg_armor: f32,
    pub avg_motility: f32,
    pub photo_specialists: u32,
    pub chemo_specialists: u32,
    pub pred_specialists: u32,
    pub armor_specialists: u32,
}

impl From<StatsGpu> for SimStats {
    fn from(g: StatsGpu) -> Self {
        let n = g.live_count.max(1) as f32;
        let total_cell_energy = g.sum_energy_fp as f32 / 64.0;
        Self {
            live_count: g.live_count,
            max_generation: g.max_generation,
            births: g.births,
            deaths: g.deaths,
            avg_energy: total_cell_energy / n,
            total_nutrients: g.sum_nutrients_fp as f32 / 64.0,
            avg_photo: (g.sum_photo_fp as f32 / 1024.0) / n,
            avg_chemo: (g.sum_chemo_fp as f32 / 1024.0) / n,
            avg_pred: (g.sum_pred_fp as f32 / 1024.0) / n,
            avg_armor: (g.sum_armor_fp as f32 / 1024.0) / n,
            avg_motility: (g.sum_motility_fp as f32 / 1024.0) / n,
            photo_specialists: g.photo_specialists,
            chemo_specialists: g.chemo_specialists,
            pred_specialists: g.pred_specialists,
            armor_specialists: g.armor_specialists,
        }
    }
}

/// Camera and render settings uniform (64 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraUniforms {
    pub center: [f32; 2],     // world coordinates at screen center
    pub viewport: [f32; 2],   // screen pixels [width, height]
    pub zoom: f32,            // pixels per world unit
    pub world_size: f32,
    pub time: f32,
    pub lens_mode: u32,       // 0=Microscope, 1=Chemical Soup, 2=Niche/Diet, 3=Energy
    pub field_res: u32,
    pub selected_cell: u32,
    pub show_fields: f32,
    pub glow_intensity: f32,
    pub brush_pos_rad: [f32; 3],
    pub brush_active: f32,
}

/// Compute initial visual tint from a cell's metabolic genome.
pub fn genome_color_tint(g: &Genome) -> [f32; 4] {
    let photo = g.traits0[0];
    let chemo = g.traits0[1];
    let pred = g.traits0[2];
    let armor = g.traits0[3];

    // Luminous biological microscope palette:
    // Photo = emerald-cyan, Chemo = warm amber-gold, Pred = electric coral-magenta, Armor = ice sapphire
    let r = (0.12 * photo + 0.96 * chemo + 1.00 * pred + 0.56 * armor).clamp(0.05, 1.0);
    let gr = (0.94 * photo + 0.72 * chemo + 0.20 * pred + 0.80 * armor).clamp(0.05, 1.0);
    let b = (0.58 * photo + 0.18 * chemo + 0.56 * pred + 1.00 * armor).clamp(0.05, 1.0);
    [r, gr, b, 0.5]
}
