// Main cellular physics, sensing, micro-brain, predation, and metabolism compute pass.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells_in: array<CellState>;
@group(0) @binding(2) var<storage, read_write> cells_out: array<CellState>;
@group(0) @binding(3) var<storage, read> genomes: array<Genome>;
@group(0) @binding(4) var<storage, read> fields_in: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> field_delta: array<atomic<i32>>;
@group(0) @binding(6) var<storage, read> grid_offsets: array<u32>;
@group(0) @binding(7) var<storage, read> grid_counts: array<u32>;
@group(0) @binding(8) var<storage, read> sorted_indices: array<u32>;

fn sample_field_bilinear(pos: vec2<f32>) -> vec4<f32> {
    let fres = f32(params.field_res);
    let u = (pos.x / params.world_size) * fres - 0.5;
    let v = (pos.y / params.world_size) * fres - 0.5;
    let x0 = i32(floor(u));
    let y0 = i32(floor(v));
    let fx = u - f32(x0);
    let fy = v - f32(y0);

    let res = i32(params.field_res);
    let ix0 = ((x0 % res) + res) % res;
    let iy0 = ((y0 % res) + res) % res;
    let ix1 = (ix0 + 1) % res;
    let iy1 = (iy0 + 1) % res;

    let f00 = fields_in[u32(iy0 * res + ix0)];
    let f10 = fields_in[u32(iy0 * res + ix1)];
    let f01 = fields_in[u32(iy1 * res + ix0)];
    let f11 = fields_in[u32(iy1 * res + ix1)];

    let a = mix(f00, f10, fx);
    let b = mix(f01, f11, fx);
    return mix(a, b, fy);
}

fn field_pixel_index(pos: vec2<f32>) -> u32 {
    let res = params.field_res;
    let fx = u32(clamp(floor((pos.x / params.world_size) * f32(res)), 0.0, f32(res - 1u)));
    let fy = u32(clamp(floor((pos.y / params.world_size) * f32(res)), 0.0, f32(res - 1u)));
    return fy * res + fx;
}

fn add_field_delta(pix: u32, channel: u32, amount: f32) {
    let fp = i32(round(amount * FP_SCALE));
    if (fp != 0) {
        atomicAdd(&field_delta[pix * 4u + channel], fp);
    }
}

fn predation_transfer(
    gi: Genome,
    ci: CellState,
    gj: Genome,
    cj: CellState,
    overlap_ratio: f32,
    rate: f32,
) -> f32 {
    if (gi.traits0.z <= 0.14) { return 0.0; }
    let kin_diff = abs(gi.traits1.w - gj.traits1.w) + 0.45 * length(gi.traits0.xyz - gj.traits0.xyz);
    if (kin_diff < 0.25) { return 0.0; }
    let size_adv = clamp(ci.radius / max(cj.radius, 1.0), 0.55, 1.85);
    let armor_def = 1.0 - 0.72 * gj.traits0.w;
    let raw = rate * gi.traits0.z * size_adv * armor_def * overlap_ratio;
    return min(raw, max(cj.energy, 0.0) * 0.45);
}

@compute @workgroup_size(256)
fn sim_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.max_cells) { return; }

    var c = cells_in[idx];
    if (c.alive != 1u) {
        c.alive = 0u;
        cells_out[idx] = c;
        return;
    }

    let g = genomes[idx];
    let ws = params.world_size;
    let dt = params.dt;

    // Heading basis vectors
    let fwd = vec2<f32>(cos(c.angle), sin(c.angle));
    let right = vec2<f32>(-fwd.y, fwd.x);

    // Sample local fields + directional gradients for chemotaxis & phototaxis
    let sense_dist = max(c.radius * 2.2, 7.5);
    let f_here = sample_field_bilinear(c.pos);
    let f_fwd = sample_field_bilinear(wrap_pos(c.pos + fwd * sense_dist, ws));
    let f_left = sample_field_bilinear(wrap_pos(c.pos - right * sense_dist, ws));
    let f_right = sample_field_bilinear(wrap_pos(c.pos + right * sense_dist, ws));

    let grad_fwd = f_fwd - f_here;
    let grad_side = f_right - f_left;

    // Spatial hash 3x3 neighborhood scan
    let gdim = i32(params.grid_dim);
    let gscale = f32(params.grid_dim) / ws;
    let cx = i32(clamp(floor(c.pos.x * gscale), 0.0, f32(gdim - 1)));
    let cy = i32(clamp(floor(c.pos.y * gscale), 0.0, f32(gdim - 1)));

    var repulse = vec2<f32>(0.0, 0.0);
    var crowd: f32 = 0.0;
    var energy_from_pred: f32 = 0.0;
    var energy_lost_pred: f32 = 0.0;
    var best_target_side: f32 = 0.0;
    var best_target_score: f32 = -1000.0;
    var flags: u32 = 0u;

    let sense_range = 24.0;
    let sense_range_sq = sense_range * sense_range;

    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let ny = ((cy + dy) % gdim + gdim) % gdim;
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let nx = ((cx + dx) % gdim + gdim) % gdim;
            let bucket = u32(ny * gdim + nx);
            let start = grid_offsets[bucket];
            let count = min(grid_counts[bucket], 48u);

            for (var k: u32 = 0u; k < count; k = k + 1u) {
                let j = sorted_indices[start + k];
                if (j == idx) { continue; }
                let cj = cells_in[j];
                if (cj.alive != 1u) { continue; }

                let delta = wrap_delta(cj.pos - c.pos, ws);
                let dist_sq = dot(delta, delta);
                if (dist_sq >= sense_range_sq) { continue; }

                let dist = sqrt(max(dist_sq, 0.0001));
                let dir = delta / dist;
                let min_dist = c.radius + cj.radius;

                // Soft local crowding weight
                let prox = 1.0 - dist / sense_range;
                crowd += prox * prox;

                let gj = genomes[j];

                // Directional sensing of nearest edible non-kin vs threat
                let kin_diff = abs(g.traits1.w - gj.traits1.w) + 0.45 * length(g.traits0.xyz - gj.traits0.xyz);
                if (kin_diff > 0.25) {
                    let side = dot(dir, right);
                    // Prey desirability vs predator threat
                    let edible = (1.0 - gj.traits0.w) * (0.4 + 0.6 * cj.energy) * g.traits0.z;
                    let danger = gj.traits0.z * (1.0 - g.traits0.w);
                    let score = (edible * 1.4 - danger * 1.2) * prox;
                    if (abs(score) > abs(best_target_score)) {
                        best_target_score = score;
                        best_target_side = side * sign(score);
                    }
                }

                // Soft-body membrane collision + predation contact
                if (dist < min_dist) {
                    let overlap = min_dist - dist;
                    let overlap_ratio = clamp(overlap / max(min_dist, 1.0), 0.0, 1.0);
                    let stiffness = 42.0 * (0.7 + 0.6 * g.extra_w.y);
                    repulse -= dir * overlap * stiffness;

                    let gain = predation_transfer(g, c, gj, cj, overlap_ratio, params.predation_rate);
                    let loss = predation_transfer(gj, cj, g, c, overlap_ratio, params.predation_rate);
                    if (gain > 0.0001) {
                        energy_from_pred += gain * 0.78;
                        flags |= FLAG_ATE_RECENTLY;
                    }
                    if (loss > 0.0001) {
                        energy_lost_pred += loss;
                        flags |= FLAG_ATTACKED;
                    }
                }
            }
        }
    }

    // Evaluate sensor-to-motor micro-brain
    let energy_norm = clamp(c.energy / 2.2, 0.0, 1.5);
    let steer_signal =
        g.steer_w.x * clamp(grad_side.x * 6.0, -2.0, 2.0) +
        g.steer_w.y * clamp(grad_side.y * 5.0, -2.0, 2.0) +
        g.steer_w.z * clamp(grad_side.z * 6.0, -2.0, 2.0) +
        g.steer_w.w * best_target_side * (0.5 + g.extra_w.w);

    let thrust_raw =
        g.thrust_w.x * clamp(grad_fwd.x * 6.0, -2.0, 2.0) +
        g.thrust_w.y * clamp(grad_fwd.y * 5.0, -2.0, 2.0) +
        g.thrust_w.z * (energy_norm - 0.5) +
        g.thrust_w.w;

    // Slight thermal Brownian jitter so identical twins explore naturally
    var rng = pcg_hash(idx ^ (params.tick * 1664525u + 1013904223u));
    let jitter = rand_normal(&rng) * 0.22;

    let turn_rate = clamp(tanh(steer_signal) * 4.5 + jitter, -5.5, 5.5);
    c.angle = c.angle + turn_rate * dt;

    let new_fwd = vec2<f32>(cos(c.angle), sin(c.angle));
    let motility = clamp(g.traits1.x, 0.0, 1.0);
    let thrust_effort = clamp(0.5 + 0.5 * tanh(thrust_raw), 0.0, 1.0);
    // Larger & more armored cells are heavier
    let mass = 0.65 + 0.35 * (c.radius / 3.5) * (c.radius / 3.5) + 0.45 * g.traits0.w;
    let swim_force = new_fwd * (motility * thrust_effort * 95.0);

    // Integrate velocity under low-Reynolds viscous fluid drag
    let acc = (swim_force + repulse) / mass;
    let drag_factor = exp(-params.fluid_drag * dt);
    c.vel = (c.vel + acc * dt) * drag_factor;
    let speed = length(c.vel);
    if (speed > 65.0) {
        c.vel = c.vel * (65.0 / speed);
    }
    c.pos = wrap_pos(c.pos + c.vel * dt, ws);

    // --- Metabolism & Thermodynamics ---
    let pix = field_pixel_index(c.pos);

    // 1. Photosynthesis (self-shaded by local crowding)
    let shade = 1.0 / (1.0 + 0.32 * crowd);
    let photo_gain = f_here.x * params.light_intensity * g.traits0.x * 0.0115 * shade * (0.75 + 0.25 * (c.radius / 3.5));
    if (photo_gain > 0.0025) {
        flags |= FLAG_PHOTO_ACTIVE;
    }

    // 2. Chemotrophy (absorbs dissolved nutrients from soup, depleting local field)
    let want_nutr = g.traits0.y * 0.0165;
    let chemo_gain = min(max(f_here.y, 0.0) * 0.16, want_nutr);
    if (chemo_gain > 0.0001) {
        add_field_delta(pix, 1u, -chemo_gain * 1.15);
        flags |= FLAG_ATE_RECENTLY;
    }

    // 3. Secretion (pheromone signalling & toxin release)
    let pher_emit = clamp(
        g.secret_w.x * energy_norm +
        g.secret_w.y * clamp(crowd * 0.25, 0.0, 1.0) +
        g.secret_w.w,
        0.0,
        1.0
    ) * 0.006;
    if (pher_emit > 0.0004) {
        add_field_delta(pix, 2u, pher_emit);
    }
    let toxin_emit = max(g.secret_w.z, 0.0) * 0.004;
    if (toxin_emit > 0.0002) {
        add_field_delta(pix, 3u, toxin_emit);
    }

    // 4. Metabolic upkeep, motility burn, toxin damage, and gentle senescence
    let radius_norm = c.radius / 3.5;
    let age_factor = 1.0 + max(c.age - 90.0, 0.0) * 0.018;
    let upkeep = params.basal_cost * age_factor * (
        0.55 + 0.45 * radius_norm * radius_norm +
        0.55 * g.traits0.w +
        0.42 * g.traits0.z
    );
    let swim_cost = 0.0024 * motility * thrust_effort * thrust_effort;
    let secret_cost = (pher_emit + toxin_emit * 2.5) * 0.25;
    // Armor shields against ambient toxins; own toxin-emitters resist toxins too
    let toxin_res = clamp(0.65 * g.traits0.w + 0.35 * max(g.secret_w.z, 0.0), 0.0, 0.90);
    let toxin_dmg = max(f_here.w, 0.0) * params.toxin_potency * (1.0 - toxin_res);

    c.energy = c.energy + photo_gain + chemo_gain + energy_from_pred
               - energy_lost_pred - upkeep - swim_cost - secret_cost - toxin_dmg;
    c.age = c.age + dt;

    // Gentle metabolic waste excretion
    if ((params.tick + idx) % 4u == 0u) {
        add_field_delta(pix, 3u, upkeep * 0.35);
    }

    // Target division threshold from genome [1.35 .. 2.75]
    let split_energy = mix(1.35, 2.75, clamp(g.traits1.y, 0.0, 1.0));
    let target_radius = mix(2.1, 4.9, clamp(c.energy / split_energy, 0.0, 1.15));
    c.radius = mix(c.radius, target_radius, 0.14);

    // Visual activity glow in color_tint.a
    let activity = clamp(
        (photo_gain + chemo_gain + energy_from_pred) * 70.0 + thrust_effort * motility * 0.35,
        0.15,
        1.0
    );
    c.color_tint = genome_to_color(g, mix(c.color_tint.a, activity, 0.2));

    // Death (lysis) or Mitosis trigger
    if (c.energy <= 0.0 || c.age > 170.0) {
        // Return structural biomass + residual energy to the dissolved nutrient soup
        let corpse_nutrients = 0.48 + max(c.energy, 0.0) * 0.85;
        add_field_delta(pix, 1u, corpse_nutrients);
        c.alive = 2u; // pending free-list reclaim
        c.energy = 0.0;
        c.state_flags = 0u;
    } else {
        if (c.energy >= split_energy && c.age > 2.2) {
            flags |= FLAG_WANT_DIVIDE;
        }
        c.state_flags = flags;
    }

    cells_out[idx] = c;
}
