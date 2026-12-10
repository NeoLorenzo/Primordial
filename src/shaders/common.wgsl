// Shared WGSL structs, gene regulation, and helpers for Primordial Phase 2 (Morphogenesis & Multicellularity).

const INVALID_CELL: u32 = 0xFFFFFFFFu;
const MAX_BONDS: u32 = 6u;
const FLAG_WANT_DIVIDE: u32 = 1u;
const FLAG_SPORE_BUD: u32 = 2u;
const FLAG_PHOTO_ACTIVE: u32 = 4u;
const FLAG_VASCULAR_IN: u32 = 8u;
const FP_SCALE: f32 = 1024.0;

struct CellState {
    pos: vec2<f32>,
    vel: vec2<f32>,
    angle: f32,
    radius: f32,
    energy: f32,
    age: f32,

    alive: u32,
    generation: u32,
    organism_id: u32,
    state_flags: u32,

    morph: vec4<f32>,      // x=morph_a, y=morph_b, z=net_energy_flow, w=expressed_motility
    color_tint: vec4<f32>, // rgb=live expressed color, a=metabolic activity
};

struct Genome {
    base_metab: vec4<f32>,   // photo, chemo, motility, structural_storage
    reg_edge: vec4<f32>,     // edge-vs-core regulation
    reg_morph: vec4<f32>,    // head-to-tail morphogen A regulation
    morpho_genes: vec4<f32>, // max_size_norm, adhesion_prob, max_bonds_norm, split_angle
    tissue_genes: vec4<f32>, // bond_stiffness, crosslink_drive, vascular_share, spore_threshold
    steer_w: vec4<f32>,      // light_side, nutr_side, pher_side, neighbor_align
    behavior_w: vec4<f32>,   // thrust_light, thrust_nutr, mutation_rate, morph_polarity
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
    _pad0: u32,

    light_intensity: f32,
    nutrient_inflow: f32,
    mutation_scale: f32,
    fluid_drag: f32,

    basal_cost: f32,
    bond_stiffness_scale: f32,
    diffusion_rate: f32,
    toxin_potency: f32,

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
    sum_radius_fp: atomic<u32>,

    sum_energy_fp: atomic<u32>,
    sum_photo_fp: atomic<u32>,
    sum_chemo_fp: atomic<u32>,
    sum_motil_fp: atomic<u32>,

    sum_store_fp: atomic<u32>,
    sum_adhesion_fp: atomic<u32>,
    sum_nutrients_fp: atomic<u32>,
    multi_core_cells: atomic<u32>,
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

fn wrap_pos(p: vec2<f32>, ws: f32) -> vec2<f32> {
    return p - floor(p / ws) * ws;
}

fn wrap_delta(d: vec2<f32>, ws: f32) -> vec2<f32> {
    let half_w = ws * 0.5;
    var res = d;
    if (res.x > half_w) { res.x -= ws; }
    if (res.x < -half_w) { res.x += ws; }
    if (res.y > half_w) { res.y -= ws; }
    if (res.y < -half_w) { res.y += ws; }
    return res;
}

// Target mature radius from genome [2.5 .. 9.4] (tiny microbes to giant macro/stem cells!)
fn cell_target_max_radius(g: Genome, expr_store: f32) -> f32 {
    let base_r = mix(2.5, 8.2, clamp(g.morpho_genes.x, 0.0, 1.0));
    return base_r + expr_store * 1.8;
}

// Energy capacity scales super-linearly with cell size & storage expression
fn cell_energy_capacity(g: Genome, expr_store: f32) -> f32 {
    let r_max = cell_target_max_radius(g, expr_store);
    let size_area = (r_max / 3.5) * (r_max / 3.5);
    return (1.45 + 1.35 * expr_store) * (0.45 + 0.55 * size_area);
}

// Target max bond count from genome [0 .. 6]
fn cell_max_bonds(g: Genome) -> u32 {
    return u32(clamp(round(g.morpho_genes.z * 6.0), 0.0, 6.0));
}

// Live developmental gene regulation: same DNA expresses different roles by position (bond_count & morphogen)!
fn express_phenotype(g: Genome, bond_count: u32, morph_a: f32) -> vec4<f32> {
    let edge_sig = 1.0 - f32(bond_count) * 0.45;
    let morph_sig = (morph_a - 0.5) * 2.0;
    var e = g.base_metab + g.reg_edge * (edge_sig * 0.55) + g.reg_morph * (morph_sig * 0.45);
    e = max(e, vec4<f32>(0.02));
    let s = e.x + e.y + e.z + e.w;
    return e / max(s, 0.001);
}

// Live microscope fluorescence color from expressed cellular role
fn expressed_to_color(expr: vec4<f32>, activity: f32) -> vec4<f32> {
    let col = clamp(
        vec3<f32>(0.10, 0.94, 0.52) * expr.x + // Emerald chlorophyll (Photo)
        vec3<f32>(0.98, 0.68, 0.16) * expr.y + // Warm amber (Chemo)
        vec3<f32>(0.24, 0.88, 1.00) * expr.z + // Electric cyan (Cilia/Motile)
        vec3<f32>(0.72, 0.46, 0.98) * expr.w,  // Luminous violet-pearl (Core/Storage/Wall)
        vec3<f32>(0.05),
        vec3<f32>(1.0)
    );
    return vec4<f32>(col, clamp(activity, 0.0, 1.0));
}
