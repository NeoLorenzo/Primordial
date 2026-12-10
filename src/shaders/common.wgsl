// Shared WGSL structs, circular Petri dish geometry, gene regulation, and closed-mass helpers.

const INVALID_CELL: u32 = 0xFFFFFFFFu;
const MAX_BONDS: u32 = 6u;
const FLAG_WANT_DIVIDE: u32 = 1u;
const FLAG_SPORE_BUD: u32 = 2u;
const FLAG_PHOTO_ACTIVE: u32 = 4u;
const FLAG_VASCULAR_IN: u32 = 8u;
const FP_SCALE: f32 = 16384.0; // High-precision fixed-point for exact closed-dish mass conservation

struct CellState {
    pos: vec2<f32>,
    vel: vec2<f32>,
    angle: f32,
    radius: f32,
    energy: f32, // Conserved cellular biomass/carbon
    age: f32,

    alive: u32,
    generation: u32,
    organism_id: u32,
    state_flags: u32,

    morph: vec4<f32>,      // x=morph_a, y=morph_b, z=net_energy_flow, w=expressed_motility
    color_tint: vec4<f32>, // rgb=live expressed color, a=metabolic activity
};

struct Genome {
    base_metab: vec4<f32>,   // photo (autotroph), chemo (decomposer), motility (cilia), structural_storage
    reg_edge: vec4<f32>,     // edge-vs-core regulation
    reg_morph: vec4<f32>,    // head-to-tail morphogen A regulation
    morpho_genes: vec4<f32>, // max_size_norm, adhesion_prob, max_bonds_norm, split_angle
    tissue_genes: vec4<f32>, // bond_stiffness, crosslink_drive, vascular_share, spore_threshold
    steer_w: vec4<f32>,      // light_side, organic_side, mineral_or_pher_side, neighbor_align
    behavior_w: vec4<f32>,   // thrust_light, thrust_organic, mutation_rate, morph_polarity
};

struct BondList {
    peers: array<u32, 6>,
    count: u32,
    _pad: u32,
};

struct SimParams {
    world_size: f32,
    dt: f32,
    time: f32,
    tick: u32,

    max_cells: u32,
    grid_dim: u32,
    field_res: u32,
    day_night_cycle: u32,

    light_intensity: f32,
    lamp_angle: f32,
    mutation_scale: f32,
    fluid_drag: f32,

    basal_cost: f32,
    bond_stiffness_scale: f32,
    diffusion_rate: f32,
    dish_radius: f32,

    brush_pos_rad_str: vec4<f32>,
    brush_mode: u32,
    selected_cell: u32,
    selected_organism: u32,
    _pad1: u32,
};

struct StatsGpu {
    live_count: atomic<u32>,
    max_generation: atomic<u32>,
    births: atomic<u32>,
    deaths: atomic<u32>,

    bonded_cells: atomic<u32>,
    total_bonds_x2: atomic<u32>,
    giant_cells: atomic<u32>,
    multi_core_cells: atomic<u32>,

    sum_radius_fp: atomic<u32>,
    sum_biomass_fp: atomic<u32>,
    sum_minerals_fp: atomic<u32>,
    sum_organics_fp: atomic<u32>,

    sum_photo_fp: atomic<u32>,
    sum_chemo_fp: atomic<u32>,
    sum_motil_fp: atomic<u32>,
    sum_store_fp: atomic<u32>,
};

fn pcg_hash(v_in: u32) -> u32 {
    var state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(seed: ptr<function, u32>) -> f32 {
    *seed = pcg_hash(*seed);
    return f32(*seed & 0x00FFFFFFu) / 16777216.0;
}

fn rand_normal(seed: ptr<function, u32>) -> f32 {
    let u = rand01(seed) + rand01(seed) + rand01(seed) + rand01(seed) - 2.0;
    return u * 1.7320508;
}

fn dish_center_vec(ws: f32) -> vec2<f32> {
    return vec2<f32>(ws * 0.5, ws * 0.5);
}

fn clamp_inside_dish(p: vec2<f32>, ws: f32, max_r: f32) -> vec2<f32> {
    let center = dish_center_vec(ws);
    let d = p - center;
    let dist = length(d);
    if (dist > max_r) {
        return center + (d / max(dist, 0.0001)) * max_r;
    }
    return p;
}

fn pixel_inside_dish(gx: i32, gy: i32, res: i32, ws: f32, dish_r: f32) -> bool {
    if (gx < 0 || gy < 0 || gx >= res || gy >= res) { return false; }
    let wp = (vec2<f32>(f32(gx), f32(gy)) + 0.5) * (ws / f32(res));
    let d = wp - dish_center_vec(ws);
    return dot(d, d) <= dish_r * dish_r;
}

// Target mature radius from genome [2.5 .. 9.8]
fn cell_target_max_radius(g: Genome, expr_store: f32) -> f32 {
    let base_r = mix(2.5, 8.0, clamp(g.morpho_genes.x, 0.0, 1.0));
    return base_r + expr_store * 1.8;
}

// Biomass capacity scales with cell size & storage expression
fn cell_energy_capacity(g: Genome, expr_store: f32) -> f32 {
    let r_max = cell_target_max_radius(g, expr_store);
    let size_area = (r_max / 3.5) * (r_max / 3.5);
    return (1.45 + 1.35 * expr_store) * (0.45 + 0.55 * size_area);
}

fn cell_max_bonds(g: Genome) -> u32 {
    return u32(clamp(round(g.morpho_genes.z * 6.0), 0.0, 6.0));
}

fn express_phenotype(g: Genome, bond_count: u32, morph_a: f32) -> vec4<f32> {
    let edge_sig = 1.0 - f32(bond_count) * 0.45;
    let morph_sig = (morph_a - 0.5) * 2.0;
    var e = g.base_metab + g.reg_edge * (edge_sig * 0.55) + g.reg_morph * (morph_sig * 0.45);
    e = max(e, vec4<f32>(0.02));
    let s = e.x + e.y + e.z + e.w;
    return e / max(s, 0.001);
}

fn expressed_to_color(expr: vec4<f32>, activity: f32) -> vec4<f32> {
    let col = clamp(
        vec3<f32>(0.10, 0.94, 0.52) * expr.x + // Emerald chlorophyll (Autotroph/Photo)
        vec3<f32>(0.98, 0.68, 0.16) * expr.y + // Warm amber (Decomposer/Chemo)
        vec3<f32>(0.24, 0.88, 1.00) * expr.z + // Electric cyan (Cilia/Motile)
        vec3<f32>(0.72, 0.46, 0.98) * expr.w,  // Luminous violet-pearl (Core/Storage)
        vec3<f32>(0.05),
        vec3<f32>(1.0)
    );
    return vec4<f32>(col, clamp(activity, 0.0, 1.0));
}
