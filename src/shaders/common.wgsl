// Shared WGSL structs and helpers concatenated into compute & render shaders.

const FLAG_WANT_DIVIDE: u32 = 1u;
const FLAG_ATE_RECENTLY: u32 = 2u;
const FLAG_ATTACKED: u32 = 4u;
const FLAG_PHOTO_ACTIVE: u32 = 8u;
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
    species_id: u32,
    state_flags: u32,
    color_tint: vec4<f32>,
};

struct Genome {
    traits0: vec4<f32>, // photo, chemo, pred, armor (sum = 1)
    traits1: vec4<f32>, // motility, split_threshold_norm, mutation_rate, kin_marker
    steer_w: vec4<f32>, // light_side, nutr_side, pher_side, target_side
    thrust_w: vec4<f32>, // light_fwd, nutr_fwd, energy_norm, bias
    secret_w: vec4<f32>, // pher_on_energy, pher_on_crowd, toxin_rate, pher_bias
    extra_w: vec4<f32>,  // split_angle_bias, elasticity, pulse_freq, prey_seek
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
    predation_rate: f32,
    diffusion_rate: f32,
    toxin_potency: f32,

    brush_pos_rad_str: vec4<f32>,
    brush_mode: u32,
    selected_cell: u32,
    _pad1: vec2<u32>,
};

struct StatsGpu {
    live_count: atomic<u32>,
    max_generation: atomic<u32>,
    births: atomic<u32>,
    deaths: atomic<u32>,
    sum_energy_fp: atomic<u32>,
    sum_photo_fp: atomic<u32>,
    sum_chemo_fp: atomic<u32>,
    sum_pred_fp: atomic<u32>,
    sum_armor_fp: atomic<u32>,
    sum_motility_fp: atomic<u32>,
    sum_nutrients_fp: atomic<u32>,
    photo_specialists: atomic<u32>,
    chemo_specialists: atomic<u32>,
    pred_specialists: atomic<u32>,
    armor_specialists: atomic<u32>,
    _pad: atomic<u32>,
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

// Fast approximate Gaussian N(0, 1) via sum of 4 uniforms (Irwin-Hall)
fn rand_normal(seed: ptr<function, u32>) -> f32 {
    let u = rand01(seed) + rand01(seed) + rand01(seed) + rand01(seed) - 2.0;
    return u * 1.7320508; // std dev ~ 1.0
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

fn genome_to_color(g: Genome, activity: f32) -> vec4<f32> {
    let photo = g.traits0.x;
    let chemo = g.traits0.y;
    let pred = g.traits0.z;
    let armor = g.traits0.w;

    let col = clamp(
        vec3<f32>(0.10, 0.94, 0.58) * photo +
        vec3<f32>(0.98, 0.72, 0.18) * chemo +
        vec3<f32>(1.00, 0.18, 0.52) * pred +
        vec3<f32>(0.54, 0.80, 1.00) * armor,
        vec3<f32>(0.05),
        vec3<f32>(1.0)
    );
    return vec4<f32>(col, clamp(activity, 0.0, 1.0));
}
