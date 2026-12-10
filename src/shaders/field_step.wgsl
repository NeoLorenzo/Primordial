// Chemical field diffusion, organic sunlight caustics, hydrothermal nutrient vents, and user brush.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> fields_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> fields_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> field_delta: array<atomic<i32>>;

@compute @workgroup_size(16, 16)
fn field_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = params.field_res;
    if (gid.x >= res || gid.y >= res) { return; }

    let x = i32(gid.x);
    let y = i32(gid.y);
    let r = i32(res);
    let idx = gid.y * res + gid.x;

    let xm = u32((x - 1 + r) % r);
    let xp = u32((x + 1) % r);
    let ym = u32((y - 1 + r) % r);
    let yp = u32((y + 1) % r);

    let c = fields_in[idx];
    let n = fields_in[ym * res + gid.x];
    let s = fields_in[yp * res + gid.x];
    let w = fields_in[gid.y * res + xm];
    let e = fields_in[gid.y * res + xp];

    let lap = (n + s + w + e) * 0.25 - c;

    // Consume and clear fixed-point atomic deltas from sim_step
    let d_nutr = f32(atomicExchange(&field_delta[idx * 4u + 1u], 0)) / FP_SCALE;
    let d_pher = f32(atomicExchange(&field_delta[idx * 4u + 2u], 0)) / FP_SCALE;
    let d_toxn = f32(atomicExchange(&field_delta[idx * 4u + 3u], 0)) / FP_SCALE;

    // World coordinates in [0, 1]
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) / f32(res);
    let world_pos = uv * params.world_size;

    // 1. Drifting organic sunlight pools (2D periodic harmonics -> seamless on torus!)
    let tau = 6.2831853;
    let t = params.time * 0.045;
    let p = uv * tau;
    let w1 = sin(p.x * 1.0 + t * 0.7) * cos(p.y * 1.0 - t * 0.5);
    let w2 = sin(p.x * 2.0 - p.y * 1.0 + t * 1.1) * 0.55;
    let w3 = cos(p.x * 1.0 + p.y * 2.0 - t * 0.85) * 0.45;
    let raw_light = (w1 + w2 + w3) * 0.34 + 0.48;
    // Create distinct bright photosynthetic oases and deep twilight/dark zones
    var light = smoothstep(0.18, 0.86, raw_light);

    // 2. Dissolved nutrients: slow diffusion + gentle decay + deep dark-zone hydrothermal vents
    let diff = params.diffusion_rate;
    var nutr = c.y + lap.y * (diff * 0.55) + d_nutr;
    // Dark zones have subtle deep-sea vents so chemotrophs thrive in the shadows
    let vent_wave = sin(p.x * 3.0 + p.y * 2.0) * cos(p.y * 3.0 - p.x * 1.0);
    let vent = smoothstep(0.55, 0.95, vent_wave) * (1.0 - light * 0.75) * 0.0042 * params.nutrient_inflow;
    let ambient = 0.00018 * params.nutrient_inflow;
    nutr = clamp((nutr + vent + ambient) * 0.9994, 0.0, 8.0);

    // 3. Pheromone / chemical signal: faster diffusion, crisp trails, medium decay
    var pher = clamp((c.z + lap.z * (diff * 0.95) + d_pher) * 0.986, 0.0, 4.0);

    // 4. Metabolic waste / toxins: medium diffusion, decays slowly into trace nutrients
    let toxin_decay = c.w * 0.008;
    var toxn = clamp(c.w + lap.w * (diff * 0.75) + d_toxn - toxin_decay, 0.0, 4.0);
    nutr = min(nutr + toxin_decay * 0.12, 8.0);

    // Interactive microscope brush
    if (params.brush_mode != 0u) {
        let bpos = params.brush_pos_rad_str.xy;
        let brad = max(params.brush_pos_rad_str.z, 4.0);
        let bstr = params.brush_pos_rad_str.w;
        let bd = wrap_delta(world_pos - bpos, params.world_size);
        let dist = length(bd);
        if (dist < brad) {
            let falloff = smoothstep(brad, 0.0, dist) * bstr;
            if (params.brush_mode == 1u) {
                nutr = min(nutr + falloff * 0.35, 8.0);
            } else if (params.brush_mode == 2u) {
                toxn = min(toxn + falloff * 0.45, 4.0);
            } else if (params.brush_mode == 3u) {
                light = min(light + falloff * 0.8, 1.5);
            } else if (params.brush_mode == 4u) {
                toxn = max(toxn - falloff * 0.6, 0.0);
                pher = max(pher - falloff * 0.6, 0.0);
            }
        }
    }

    fields_out[idx] = vec4<f32>(light, nutr, pher, toxn);
}
