// Sealed Circular Glass Petri Dish Chemical Diffusion:
// - ZERO infinite nutrient wells, ZERO magic evaporation!
// - Exact symmetric pairwise flux with reflective Neumann boundary at the circular glass rim!
// - Channels: x = Lamp Light, y = Inorganic Minerals/CO2 (conserved), z = Organic Detritus (conserved), w = Pheromone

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

    // Clear atomic deltas unconditionally
    let d_min = f32(atomicExchange(&field_delta[idx * 4u + 1u], 0)) / FP_SCALE;
    let d_org = f32(atomicExchange(&field_delta[idx * 4u + 2u], 0)) / FP_SCALE;
    let d_phr = f32(atomicExchange(&field_delta[idx * 4u + 3u], 0)) / FP_SCALE;

    // Pixels outside the circular glass Petri dish stay strictly empty
    if (!pixel_inside_dish(x, y, r, params.world_size, params.dish_radius)) {
        fields_out[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    let c = fields_in[idx];

    // Exact mass-conserving pairwise diffusion flux (zero flux across glass rim!)
    var flux = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (pixel_inside_dish(x - 1, y, r, params.world_size, params.dish_radius)) {
        flux += fields_in[gid.y * res + u32(x - 1)] - c;
    }
    if (pixel_inside_dish(x + 1, y, r, params.world_size, params.dish_radius)) {
        flux += fields_in[gid.y * res + u32(x + 1)] - c;
    }
    if (pixel_inside_dish(x, y - 1, r, params.world_size, params.dish_radius)) {
        flux += fields_in[u32(y - 1) * res + gid.x] - c;
    }
    if (pixel_inside_dish(x, y + 1, r, params.world_size, params.dish_radius)) {
        flux += fields_in[u32(y + 1) * res + gid.x] - c;
    }

    let diff = clamp(params.diffusion_rate, 0.0, 0.22);
    // Minerals diffuse faster (small CO2/salt ions); organic detritus diffuses slower (heavy molecules)
    var minerals = max(c.y + flux.y * (diff * 0.85) + d_min, 0.0);
    var organics = max(c.z + flux.z * (diff * 0.42) + d_org, 0.0);
    var pher = clamp((c.w + flux.w * (diff * 0.90) + d_phr) * 0.985, 0.0, 4.0);

    // Realistic microscope condenser / windowsill lamp illumination (ONLY external energy input!)
    let world_pos = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) * (params.world_size / f32(res));
    let rel = (world_pos - dish_center_vec(params.world_size)) / params.dish_radius;
    let lamp_dir = vec2<f32>(cos(params.lamp_angle), sin(params.lamp_angle));
    let proj = dot(rel, lamp_dir); // -1 on shaded rim .. +1 on sunlit rim
    // Natural bright sunlit crescent tapering smoothly to a dim shaded region
    var light = smoothstep(-0.82, 0.72, proj) * 0.92 + 0.08;
    // Slight condenser focus brightening toward interior
    light *= 1.0 - dot(rel, rel) * 0.14;
    if (params.day_night_cycle != 0u) {
        let cycle = 0.5 + 0.5 * sin(params.time * 0.075);
        light *= 0.10 + 0.90 * cycle;
    }

    // Interactive pipette (adds real drops of organics/minerals, or aims a temporary spotlight)
    if (params.brush_mode != 0u) {
        let bpos = params.brush_pos_rad_str.xy;
        let brad = max(params.brush_pos_rad_str.z, 4.0);
        let bstr = params.brush_pos_rad_str.w;
        let dist = length(world_pos - bpos);
        if (dist < brad) {
            let falloff = smoothstep(brad, 0.0, dist) * bstr;
            if (params.brush_mode == 1u) {
                organics += falloff * 0.28;
            } else if (params.brush_mode == 2u) {
                minerals += falloff * 0.28;
            } else if (params.brush_mode == 3u) {
                light = min(light + falloff * 0.95, 1.5);
            }
        }
    }

    fields_out[idx] = vec4<f32>(light, minerals, organics, pher);
}
