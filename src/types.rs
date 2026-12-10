use bytemuck::{Pod, Zeroable};

pub const MAX_CELLS: u32 = 131_072; // 128K cells
pub const MAX_BONDS: u32 = 6; // up to 6 tissue bonds per cell
pub const INVALID_CELL: u32 = u32::MAX;
pub const WORLD_SIZE: f32 = 2048.0;
pub const DISH_CENTER: [f32; 2] = [WORLD_SIZE * 0.5, WORLD_SIZE * 0.5];
pub const DISH_RADIUS: f32 = 960.0; // Circular glass Petri dish inside [0, 2048]^2
pub const FIELD_RES: u32 = 512;
pub const FIELD_CELLS: u32 = FIELD_RES * FIELD_RES;
pub const GRID_DIM: u32 = 64; // 32x32 world units per spatial bucket
pub const GRID_CELLS: u32 = GRID_DIM * GRID_DIM; // 4,096 buckets
pub const GRID_BLOCKS: u32 = GRID_CELLS / 256; // 16 blocks

/// Hot per-cell physical, morphogenetic & visual state (80 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CellState {
    pub pos: [f32; 2],
    pub vel: [f32; 2],
    pub angle: f32,
    pub radius: f32,
    /// Total conserved biomass/carbon stored inside this cell.
    pub energy: f32,
    pub age: f32,

    pub alive: u32,       // 0 = dead/free, 1 = alive, 2 = dying (pending reclaim)
    pub generation: u32,  // evolutionary generation
    pub organism_id: u32, // shared across all bonded cells of one multicellular organism
    pub state_flags: u32, // low bits = flags, bits [8..12] = active bond_count

    /// Morphogens & live tissue telemetry:
    /// [morph_a (polarity), morph_b (core/edge), net_energy_flow, expressed_motility]
    pub morph: [f32; 4],
    /// Live expressed color [r, g, b] + metabolic activity [a]
    pub color_tint: [f32; 4],
}

/// Compact mutable morphogenesis genome (112 bytes = 7 x vec4, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Genome {
    /// Baseline metabolic & functional expression before gene regulation:
    /// [photo (autotroph), chemo (decomposer), motility (cilia), structural_storage]
    pub base_metab: [f32; 4],
    /// Edge-vs-core gene regulation weights (responds to bond_count)
    pub reg_edge: [f32; 4],
    /// Head-to-tail morphogen A regulation weights
    pub reg_morph: [f32; 4],
    /// Body-plan & size genes:
    /// [max_size_norm, adhesion_prob, max_bonds_norm, split_angle]
    pub morpho_genes: [f32; 4],
    /// Tissue mechanics & spore budding:
    /// [bond_stiffness, crosslink_drive, vascular_share, spore_threshold]
    pub tissue_genes: [f32; 4],
    /// Sensor-motor & collective alignment steering:
    /// [light_side, organic_side, mineral_or_pher_side, neighbor_align]
    pub steer_w: [f32; 4],
    /// Thrust, evolution & morphogen asymmetry:
    /// [thrust_light, thrust_organic, mutation_rate, morph_polarity]
    pub behavior_w: [f32; 4],
}

/// Fixed-stride per-cell tissue bond list (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct BondList {
    pub peers: [u32; 6],
    pub count: u32,
    pub _pad: u32,
}

impl Default for BondList {
    fn default() -> Self {
        Self {
            peers: [INVALID_CELL; 6],
            count: 0,
            _pad: 0,
        }
    }
}

/// Simulation parameters uploaded per sub-step (128 bytes, 16-byte aligned).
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
    pub day_night_cycle: u32, // 0 = steady angled lamp, 1 = slow day/night cycle

    pub light_intensity: f32,
    pub lamp_angle: f32,      // angle of angled windowsill/microscope lamp (radians)
    pub mutation_scale: f32,
    pub fluid_drag: f32,

    pub basal_cost: f32,
    pub bond_stiffness_scale: f32,
    pub diffusion_rate: f32,
    pub dish_radius: f32,

    /// Interactive pipette: [world_x, world_y, radius, strength]
    pub brush_pos_rad_str: [f32; 4],
    /// Pipette mode: 0 = off, 1 = pipette organics, 2 = pipette minerals, 3 = spotlight
    pub brush_mode: u32,
    pub selected_cell: u32,
    pub selected_organism: u32,
    pub _pad1: u32,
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
            day_night_cycle: 0,
            light_intensity: 1.0,
            lamp_angle: -0.65,
            mutation_scale: 1.0,
            fluid_drag: 2.8,
            basal_cost: 0.0028,
            bond_stiffness_scale: 1.0,
            diffusion_rate: 0.16,
            dish_radius: DISH_RADIUS,
            brush_pos_rad_str: [0.0; 4],
            brush_mode: 0,
            selected_cell: INVALID_CELL,
            selected_organism: INVALID_CELL,
            _pad1: 0,
        }
    }
}

/// GPU-reduced per-frame ecosystem, multicellular & exact mass-balance telemetry (64 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct StatsGpu {
    pub live_count: u32,
    pub max_generation: u32,
    pub births: u32,
    pub deaths: u32,

    pub bonded_cells: u32,
    pub total_bonds_x2: u32,
    pub giant_cells: u32,
    pub multi_core_cells: u32,

    pub sum_radius_fp: u32,   // sum(radius * 64)
    pub sum_biomass_fp: u32,  // sum(cell.energy * 64)
    pub sum_minerals_fp: u32, // sum(field.y * 64) inside dish
    pub sum_organics_fp: u32, // sum(field.z * 64) inside dish

    pub sum_photo_fp: u32, // sum(expressed photo * 1024)
    pub sum_chemo_fp: u32, // sum(expressed chemo * 1024)
    pub sum_motil_fp: u32, // sum(expressed motility * 1024)
    pub sum_store_fp: u32, // sum(expressed storage * 1024)
}

#[derive(Copy, Clone, Debug, Default)]
pub struct SimStats {
    pub live_count: u32,
    pub max_generation: u32,
    pub births: u32,
    pub deaths: u32,
    pub bonded_cells: u32,
    pub total_bonds: u32,
    pub giant_cells: u32,
    pub multi_core_cells: u32,
    pub avg_radius: f32,
    pub avg_energy: f32,
    pub total_biomass: f32,
    pub total_minerals: f32,
    pub total_organics: f32,
    pub total_mass: f32,
    pub avg_photo: f32,
    pub avg_chemo: f32,
    pub avg_motil: f32,
    pub avg_store: f32,
}

impl From<StatsGpu> for SimStats {
    fn from(g: StatsGpu) -> Self {
        let n = g.live_count.max(1) as f32;
        let total_biomass = g.sum_biomass_fp as f32 / 64.0;
        let total_minerals = g.sum_minerals_fp as f32 / 64.0;
        let total_organics = g.sum_organics_fp as f32 / 64.0;
        Self {
            live_count: g.live_count,
            max_generation: g.max_generation,
            births: g.births,
            deaths: g.deaths,
            bonded_cells: g.bonded_cells,
            total_bonds: g.total_bonds_x2 / 2,
            giant_cells: g.giant_cells,
            multi_core_cells: g.multi_core_cells,
            avg_radius: (g.sum_radius_fp as f32 / 64.0) / n,
            avg_energy: total_biomass / n,
            total_biomass,
            total_minerals,
            total_organics,
            total_mass: total_biomass + total_minerals + total_organics,
            avg_photo: (g.sum_photo_fp as f32 / 1024.0) / n,
            avg_chemo: (g.sum_chemo_fp as f32 / 1024.0) / n,
            avg_motil: (g.sum_motil_fp as f32 / 1024.0) / n,
            avg_store: (g.sum_store_fp as f32 / 1024.0) / n,
        }
    }
}

/// Live summary of an entire clicked multicellular organism.
#[derive(Copy, Clone, Debug, Default)]
pub struct OrganismInfo {
    pub organism_id: u32,
    pub cell_count: u32,
    pub total_energy: f32,
    pub max_radius: f32,
    pub avg_bonds: f32,
    pub photo_cells: u32,
    pub chemo_cells: u32,
    pub motile_cells: u32,
    pub core_storage_cells: u32,
}

/// Camera and render settings uniform (80 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraUniforms {
    pub center: [f32; 2],
    pub viewport: [f32; 2],
    pub zoom: f32,
    pub world_size: f32,
    pub dish_radius: f32,
    pub time: f32,
    pub lens_mode: u32, // 0=Microscope, 1=Chemistry (Minerals/Organics), 2=Cell Roles, 3=ATP Flow
    pub field_res: u32,
    pub selected_cell: u32,
    pub selected_organism: u32,
    pub show_fields: f32,
    pub glow_intensity: f32,
    pub show_bonds: f32,
    pub brush_active: f32,
    pub brush_pos_rad: [f32; 4], // xy = world pos, z = radius, w = lamp_angle
}

/// Compute live expressed phenotype [photo, chemo, motility, storage] on CPU (mirrors WGSL).
pub fn express_phenotype(g: &Genome, bond_count: u32, morph_a: f32) -> [f32; 4] {
    let edge_sig = 1.0 - (bond_count as f32) * 0.45;
    let morph_sig = (morph_a - 0.5) * 2.0;

    let mut e = [0.0f32; 4];
    let mut sum = 0.0f32;
    for k in 0..4 {
        let v = (g.base_metab[k]
            + g.reg_edge[k] * edge_sig * 0.55
            + g.reg_morph[k] * morph_sig * 0.45)
            .max(0.02);
        e[k] = v;
        sum += v;
    }
    for v in &mut e {
        *v /= sum.max(0.001);
    }
    e
}

/// Map expressed cellular role [photo, chemo, motility, storage] to darkfield microscope color.
pub fn expressed_color(expr: [f32; 4], activity: f32) -> [f32; 4] {
    let photo = expr[0];
    let chemo = expr[1];
    let motil = expr[2];
    let store = expr[3];

    let r = (0.10 * photo + 0.98 * chemo + 0.24 * motil + 0.72 * store).clamp(0.05, 1.0);
    let gr = (0.94 * photo + 0.68 * chemo + 0.88 * motil + 0.46 * store).clamp(0.05, 1.0);
    let b = (0.52 * photo + 0.16 * chemo + 1.00 * motil + 0.98 * store).clamp(0.05, 1.0);
    [r, gr, b, activity.clamp(0.0, 1.0)]
}
