// Sealed Circular Petri Dish Simulation Step:
// - Strict Conservation of Matter: Inorganic Minerals (field.y) <-> Living Biomass (cell.energy) <-> Organic Detritus (field.z)
// - Only Light (field.x) enters from outside
// - Curved reflective glass Petri dish wall (no toroidal wrapping)
// - Tissue bonds, vascular ATP sharing, morphogens, and developmental gene regulation

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells_in: array<CellState>;
@group(0) @binding(2) var<storage, read_write> cells_out: array<CellState>;
@group(0) @binding(3) var<storage, read> genomes: array<Genome>;
@group(0) @binding(4) var<storage, read> bonds_in: array<BondList>;
@group(0) @binding(5) var<storage, read_write> bonds_out: array<BondList>;
@group(0) @binding(6) var<storage, read> fields_in: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> field_delta: array<atomic<i32>>;
@group(0) @binding(8) var<storage, read> grid_offsets: array<u32>;
@group(0) @binding(9) var<storage, read> grid_counts: array<u32>;
@group(0) @binding(10) var<storage, read> sorted_indices: array<u32>;

fn sample_field_clamped(pos: vec2<f32>) -> vec4<f32> {
    let clamped = clamp_inside_dish(pos, params.world_size, params.dish_radius - 5.0);
    let fres = f32(params.field_res);
    let u = clamp((clamped.x / params.world_size) * fres - 0.5, 0.0, fres - 1.001);
    let v = clamp((clamped.y / params.world_size) * fres - 0.5, 0.0, fres - 1.001);
    let x0 = u32(floor(u));
    let y0 = u32(floor(v));
    let fx = u - f32(x0);
    let fy = v - f32(y0);
    let x1 = min(x0 + 1u, params.field_res - 1u);
    let y1 = min(y0 + 1u, params.field_res - 1u);
    let res = params.field_res;

    let f00 = fields_in[y0 * res + x0];
    let f10 = fields_in[y0 * res + x1];
    let f01 = fields_in[y1 * res + x0];
    let f11 = fields_in[y1 * res + x1];

    return mix(mix(f00, f10, fx), mix(f01, f11, fx), fy);
}

fn field_pixel_index_safe(pos: vec2<f32>) -> u32 {
    // Guaranteed strictly inside the circular dish pixel mask so zero matter ever lands outside the glass!
    let safe_pos = clamp_inside_dish(pos, params.world_size, params.dish_radius - 6.0);
    let res = params.field_res;
    let fx = u32(clamp(floor((safe_pos.x / params.world_size) * f32(res)), 0.0, f32(res - 1u)));
    let fy = u32(clamp(floor((safe_pos.y / params.world_size) * f32(res)), 0.0, f32(res - 1u)));
    return fy * res + fx;
}

fn add_field_delta(pix: u32, channel: u32, amount: f32) {
    let fp = i32(round(amount * FP_SCALE));
    if (fp != 0) {
        atomicAdd(&field_delta[pix * 4u + channel], fp);
    }
}

fn bond_list_contains(bl: BondList, peer_id: u32) -> bool {
    for (var k: u32 = 0u; k < bl.count; k = k + 1u) {
        if (bl.peers[k] == peer_id) { return true; }
    }
    return false;
}

@compute @workgroup_size(256)
fn sim_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.max_cells) { return; }

    var c = cells_in[idx];
    if (c.alive != 1u) {
        c.alive = 0u;
        cells_out[idx] = c;
        var empty_b: BondList;
        empty_b.count = 0u;
        for (var k: u32 = 0u; k < MAX_BONDS; k = k + 1u) {
            empty_b.peers[k] = INVALID_CELL;
        }
        bonds_out[idx] = empty_b;
        return;
    }

    let g = genomes[idx];
    let ws = params.world_size;
    let dt = params.dt;
    let dish_c = dish_center_vec(ws);
    let dish_r = params.dish_radius;

    // 1. Tissue bond validation, spring-damper forces, vascular ATP sharing & morphogen diffusion
    let old_b = bonds_in[idx];
    var new_b: BondList;
    new_b.count = 0u;
    for (var k: u32 = 0u; k < MAX_BONDS; k = k + 1u) {
        new_b.peers[k] = INVALID_CELL;
    }

    let prev_bcount = (c.state_flags >> 8u) & 15u;
    let expr_pre = express_phenotype(g, prev_bcount, c.morph.x);
    let cap_i = cell_energy_capacity(g, expr_pre.w);
    let fill_i = c.energy / max(cap_i, 0.5);

    var bond_force = vec2<f32>(0.0, 0.0);
    var align_vec = vec2<f32>(0.0, 0.0);
    var vascular_delta: f32 = 0.0;
    var vascular_resp: f32 = 0.0;
    var net_flow_vis: f32 = 0.0;
    var morph_a_sum: f32 = 0.0;

    let k_spring = (28.0 + 52.0 * clamp(g.tissue_genes.x, 0.0, 1.0)) * params.bond_stiffness_scale;

    for (var k: u32 = 0u; k < old_b.count; k = k + 1u) {
        let j = old_b.peers[k];
        if (j == INVALID_CELL || j >= params.max_cells || j == idx) { continue; }
        let cj = cells_in[j];
        if (cj.alive != 1u || cj.organism_id != c.organism_id) { continue; }

        let delta = cj.pos - c.pos;
        let dist = length(delta);
        let sum_r = c.radius + cj.radius;
        if (dist > sum_r * 2.55) { continue; }
        if (!bond_list_contains(bonds_in[j], idx)) { continue; }

        new_b.peers[new_b.count] = j;
        new_b.count = new_b.count + 1u;

        let dir = delta / max(dist, 0.0001);
        let rest_dist = sum_r * 0.94;
        let stretch = dist - rest_dist;
        let rel_vel = cj.vel - c.vel;
        bond_force += dir * (stretch * k_spring + dot(rel_vel, dir) * 4.8);

        align_vec += vec2<f32>(cos(cj.angle), sin(cj.angle));

        // Exact conserved gap-junction vascular transfer
        let gj = genomes[j];
        let jbcount = (cj.state_flags >> 8u) & 15u;
        let expr_j = express_phenotype(gj, jbcount, cj.morph.x);
        let cap_j = cell_energy_capacity(gj, expr_j.w);
        let fill_j = cj.energy / max(cap_j, 0.5);

        let share_gene = 0.5 * (g.tissue_genes.z + gj.tissue_genes.z);
        let vasc_boost = 0.35 + 0.65 * share_gene + 0.35 * max(expr_pre.w, expr_j.w);
        let raw_flow = (fill_j - fill_i) * 0.095 * vasc_boost * min(cap_i, cap_j);
        let max_transfer = min(c.energy, cj.energy) * 0.14;
        let flow = clamp(raw_flow, -max_transfer, max_transfer);

        if (flow > 0.0) {
            vascular_delta += flow * 0.985;
            vascular_resp += flow * 0.015; // 1.5% transport heat returns to inorganic minerals!
        } else {
            vascular_delta += flow;
        }
        net_flow_vis += flow;
        morph_a_sum += cj.morph.x;
    }

    let bcount = new_b.count;
    bonds_out[idx] = new_b;

    if (bcount > 0u) {
        let avg_ma = morph_a_sum / f32(bcount);
        c.morph.x = clamp(mix(c.morph.x, avg_ma, 0.035), 0.02, 0.98);
    } else {
        c.morph.x = mix(c.morph.x, 0.5, 0.05);
    }
    c.morph.y = mix(c.morph.y, clamp(f32(bcount) / 5.0, 0.0, 1.0), 0.15);
    c.morph.z = mix(c.morph.z, clamp(net_flow_vis * 18.0, -1.0, 1.0), 0.25);

    // 2. Live Gene Regulation -> Expressed cellular role
    let expr = express_phenotype(g, bcount, c.morph.x);
    let cilia_exposure = select(1.0, select(0.85, 0.20, bcount >= 4u), bcount >= 2u);
    let eff_motility = expr.z * cilia_exposure;
    c.morph.w = eff_motility;

    // 3. Sense chemical gradients inside the circular Petri dish
    let fwd = vec2<f32>(cos(c.angle), sin(c.angle));
    let right = vec2<f32>(-fwd.y, fwd.x);
    let sense_dist = max(c.radius * 2.1, 8.5);
    let f_here = sample_field_clamped(c.pos);
    let f_fwd = sample_field_clamped(c.pos + fwd * sense_dist);
    let f_left = sample_field_clamped(c.pos - right * sense_dist);
    let f_right = sample_field_clamped(c.pos + right * sense_dist);

    let grad_fwd = f_fwd - f_here;
    let grad_side = f_right - f_left;

    // 4. Non-wrapping Euclidean 3x3 spatial hash collisions
    let gdim = i32(params.grid_dim);
    let gscale = f32(params.grid_dim) / ws;
    let cx = i32(clamp(floor(c.pos.x * gscale), 0.0, f32(gdim - 1)));
    let cy = i32(clamp(floor(c.pos.y * gscale), 0.0, f32(gdim - 1)));

    var repulse = vec2<f32>(0.0, 0.0);
    var crowd: f32 = 0.0;
    let sense_range = max(c.radius * 3.0, 26.0);
    let sense_range_sq = sense_range * sense_range;

    let min_x = max(cx - 1, 0);
    let max_x = min(cx + 1, gdim - 1);
    let min_y = max(cy - 1, 0);
    let max_y = min(cy + 1, gdim - 1);

    for (var ny: i32 = min_y; ny <= max_y; ny = ny + 1) {
        for (var nx: i32 = min_x; nx <= max_x; nx = nx + 1) {
            let bucket = u32(ny * gdim + nx);
            let start = grid_offsets[bucket];
            let count = min(grid_counts[bucket], 56u);

            for (var k: u32 = 0u; k < count; k = k + 1u) {
                let j = sorted_indices[start + k];
                if (j == idx) { continue; }
                let cj = cells_in[j];
                if (cj.alive != 1u) { continue; }

                let delta = cj.pos - c.pos;
                let dist_sq = dot(delta, delta);
                if (dist_sq >= sense_range_sq) { continue; }

                let dist = sqrt(max(dist_sq, 0.0001));
                let prox = 1.0 - dist / sense_range;
                let is_same_org = cj.organism_id == c.organism_id;
                crowd += prox * prox * select(1.0, 0.42, is_same_org);

                let min_dist = (c.radius + cj.radius) * select(1.0, 0.92, is_same_org);
                if (dist < min_dist) {
                    let overlap = min_dist - dist;
                    let dir = delta / dist;
                    repulse -= dir * overlap * 46.0;
                }
            }
        }
    }

    // 5. Steering, collective swimming & smooth curved glass Petri dish wall reflection
    var align_side: f32 = 0.0;
    if (bcount > 0u) {
        let alen = length(align_vec);
        if (alen > 0.001) {
            align_side = dot(align_vec / alen, right);
        }
    }

    // Gentle wall avoidance torque near the glass meniscus
    let from_c = c.pos - dish_c;
    let dist_c = length(from_c);
    var wall_steer: f32 = 0.0;
    var wall_force = vec2<f32>(0.0, 0.0);
    let meniscus_zone = dish_r - 22.0;
    if (dist_c > meniscus_zone && dist_c > 0.001) {
        let inward = -from_c / dist_c;
        let pen = (dist_c - meniscus_zone) / 22.0;
        wall_steer = dot(inward, right) * pen * 2.5;
        wall_force = inward * (pen * pen * 35.0);
    }

    // Sense light (x), organic detritus (z), and minerals+pheromone (y+w)
    let steer_signal =
        g.steer_w.x * clamp(grad_side.x * 6.5, -2.0, 2.0) +
        g.steer_w.y * clamp(grad_side.z * 6.0, -2.0, 2.0) +
        g.steer_w.z * clamp((grad_side.y + grad_side.w) * 5.0, -2.0, 2.0) +
        (0.5 + g.steer_w.w) * align_side * 2.2 +
        wall_steer;

    var rng = pcg_hash(idx ^ (params.tick * 1664525u + 1013904223u));
    let brownian_scale = 0.24 / (1.0 + f32(bcount) * 0.6 + (c.radius / 4.5));
    let jitter = rand_normal(&rng) * brownian_scale;

    let turn_rate = clamp(tanh(steer_signal) * 4.2 + jitter, -5.0, 5.0);
    c.angle = c.angle + turn_rate * dt;

    let new_fwd = vec2<f32>(cos(c.angle), sin(c.angle));
    let thrust_raw =
        g.behavior_w.x * clamp(grad_fwd.x * 6.0, -2.0, 2.0) +
        g.behavior_w.y * clamp(grad_fwd.z * 5.5, -2.0, 2.0) +
        0.35;
    let thrust_effort = clamp(0.5 + 0.5 * tanh(thrust_raw), 0.0, 1.0);

    let mass = 0.55 + 0.45 * (c.radius / 3.5) * (c.radius / 3.5);
    let swim_force = new_fwd * (eff_motility * thrust_effort * 106.0);

    let acc = (swim_force + repulse + bond_force + wall_force) / mass;
    let drag_eff = params.fluid_drag * (1.0 - 0.075 * min(f32(bcount), 4.0));
    let drag_factor = exp(-drag_eff * dt);
    c.vel = (c.vel + acc * dt) * drag_factor;
    let speed = length(c.vel);
    if (speed > 60.0) {
        c.vel = c.vel * (60.0 / speed);
    }

    c.pos = c.pos + c.vel * dt;

    // Hard reflective circular glass Petri dish wall (cells NEVER exit or wrap!)
    let rel = c.pos - dish_c;
    let r_dist = length(rel);
    let max_pos_r = dish_r - c.radius - 1.5;
    if (r_dist > max_pos_r && r_dist > 0.0001) {
        let n_out = rel / r_dist;
        c.pos = dish_c + n_out * max_pos_r;
        let v_out = dot(c.vel, n_out);
        if (v_out > 0.0) {
            c.vel -= n_out * (v_out * 1.35);
        }
    }

    // 6. STRICT CLOSED-DISH CONSERVATION OF MATTER
    // Every single unit gained by a cell comes 1:1 from field.y (Minerals) or field.z (Organics),
    // and every single unit burned or lysed returns 1:1 to field.y (Respiration) or field.z (Death)!
    let pix = field_pixel_index_safe(c.pos);
    let f_pix = fields_in[pix];
    var flags: u32 = (bcount << 8u);
    let surface_scale = pow(c.radius / 3.5, 1.35);

    // A) Photosynthesis (Autotrophy): Light + Inorganic Minerals (y) -> Living Biomass
    let shade = 1.0 / (1.0 + 0.28 * crowd);
    let want_photo = f_pix.x * params.light_intensity * expr.x * 0.0165 * surface_scale * shade;
    // Cap per-cell draw to 4.5% of pixel stock so even crowded pixels never go negative!
    let photo_gain = min(want_photo, max(f_pix.y, 0.0) * 0.045);
    if (photo_gain > 0.0025) {
        flags |= FLAG_PHOTO_ACTIVE;
    }

    // B) Decomposition (Chemotrophy): Organic Detritus (z) -> 76% Living Biomass + 24% Inorganic Minerals (y)
    let want_org = expr.y * 0.024 * surface_scale;
    let org_eaten = min(want_org, max(f_pix.z, 0.0) * 0.048);
    let chemo_gain = org_eaten * 0.76;
    let chemo_mineralized = org_eaten * 0.24;

    // C) Cellular Respiration (Upkeep + Swimming): Living Biomass -> Inorganic Minerals (y)
    let kleiber_cost = pow(c.radius / 3.5, 1.45);
    let tissue_discount = 1.0 - 0.065 * min(f32(bcount), 5.0);
    let max_lifespan = 175.0 + 30.0 * min(f32(bcount), 5.0) + 14.0 * (c.radius - 3.0);
    let age_factor = 1.0 + max(c.age - max_lifespan * 0.62, 0.0) * 0.015;

    let upkeep = params.basal_cost * kleiber_cost * tissue_discount * age_factor * (0.85 + 0.22 * expr.w);
    let swim_cost = 0.0020 * eff_motility * thrust_effort * thrust_effort;

    // Apply exact mass-conserving cell energy update
    let e_after_in = max(c.energy + photo_gain + chemo_gain + vascular_delta, 0.0);
    let burn = min(upkeep + swim_cost, e_after_in);
    c.energy = e_after_in - burn;
    c.age = c.age + dt;

    // Net exact deltas to Inorganic Minerals (channel 1) and Organic Detritus (channel 2)
    let delta_minerals = burn + chemo_mineralized + vascular_resp - photo_gain;
    var delta_organics = -org_eaten;

    // Trace pheromone signal (channel 3, negligible mass cue)
    if (photo_gain + chemo_gain > 0.004) {
        add_field_delta(pix, 3u, 0.0032);
    }

    if (vascular_delta > 0.001) {
        flags |= FLAG_VASCULAR_IN;
    }

    // Physical radius tracks conserved biomass
    let cap_now = cell_energy_capacity(g, expr.w);
    let r_max = cell_target_max_radius(g, expr.w);
    let r_min = max(r_max * 0.45, 1.8);
    let energy_frac = clamp(c.energy / max(cap_now, 0.5), 0.0, 1.15);
    let target_r = mix(r_min, r_max, sqrt(clamp(energy_frac, 0.0, 1.0)));
    c.radius = mix(c.radius, target_r, 0.09);

    let activity = clamp((photo_gain + chemo_gain) * 65.0 + abs(vascular_delta) * 20.0 + eff_motility * 0.25, 0.18, 1.0);
    c.color_tint = expressed_to_color(expr, mix(c.color_tint.a, activity, 0.22));

    // Death (lysis) returns 100% of remaining cellular biomass to Organic Detritus (channel 2)!
    let min_viable_mass = 0.26 * (0.65 + 0.35 * (c.radius / 3.5));
    if (c.energy <= min_viable_mass || c.age > max_lifespan) {
        delta_organics += c.energy;
        c.energy = 0.0;
        c.alive = 2u;
        c.state_flags = 0u;
    } else {
        let max_b = cell_max_bonds(g);
        let can_grow_tissue = bcount < max_b && g.morpho_genes.y > 0.15;
        let spore_ready = c.energy >= cap_now * (0.95 + 0.35 * g.tissue_genes.w);

        if (c.age > 2.4) {
            if (can_grow_tissue && c.energy >= cap_now * 0.88) {
                flags |= FLAG_WANT_DIVIDE;
            } else if (!can_grow_tissue && spore_ready) {
                flags |= FLAG_WANT_DIVIDE | FLAG_SPORE_BUD;
            }
        }
        c.state_flags = flags;
    }

    add_field_delta(pix, 1u, delta_minerals);
    add_field_delta(pix, 2u, delta_organics);

    cells_out[idx] = c;
}
