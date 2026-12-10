// Phase 2 main simulation step: tissue springs, vascular ATP sharing, morphogen signaling,
// gene-regulated differentiation, Kleiber-law size metabolism, and collective swimming.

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

    return mix(mix(f00, f10, fx), mix(f01, f11, fx), fy);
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

    // 1. Validate tissue bonds, compute spring-damper mechanics, vascular ATP sharing & morphogen diffusion
    let old_b = bonds_in[idx];
    var new_b: BondList;
    new_b.count = 0u;
    for (var k: u32 = 0u; k < MAX_BONDS; k = k + 1u) {
        new_b.peers[k] = INVALID_CELL;
    }

    // Current expressed phenotype from previous bond count
    let prev_bcount = (c.state_flags >> 8u) & 15u;
    let expr_pre = express_phenotype(g, prev_bcount, c.morph.x);
    let cap_i = cell_energy_capacity(g, expr_pre.w);
    let fill_i = c.energy / max(cap_i, 0.5);

    var bond_force = vec2<f32>(0.0, 0.0);
    var align_vec = vec2<f32>(0.0, 0.0);
    var vascular_delta: f32 = 0.0;
    var net_flow_vis: f32 = 0.0;
    var morph_a_sum: f32 = 0.0;

    let k_spring = (28.0 + 52.0 * clamp(g.tissue_genes.x, 0.0, 1.0)) * params.bond_stiffness_scale;

    for (var k: u32 = 0u; k < old_b.count; k = k + 1u) {
        let j = old_b.peers[k];
        if (j == INVALID_CELL || j >= params.max_cells || j == idx) { continue; }
        let cj = cells_in[j];
        if (cj.alive != 1u || cj.organism_id != c.organism_id) { continue; }

        let delta = wrap_delta(cj.pos - c.pos, ws);
        let dist = length(delta);
        let sum_r = c.radius + cj.radius;
        // Sever overstretched or asymmetric bonds cleanly
        if (dist > sum_r * 2.55) { continue; }
        if (!bond_list_contains(bonds_in[j], idx)) { continue; }

        // Keep valid bond
        new_b.peers[new_b.count] = j;
        new_b.count = new_b.count + 1u;

        let dir = delta / max(dist, 0.0001);
        let rest_dist = sum_r * 0.94; // gentle epithelial membrane adhesion flattening
        let stretch = dist - rest_dist;

        // Hooke spring + viscoelastic tissue damping
        let rel_vel = cj.vel - c.vel;
        bond_force += dir * (stretch * k_spring + dot(rel_vel, dir) * 4.8);

        // Collective swimming alignment across bonded tissue
        align_vec += vec2<f32>(cos(cj.angle), sin(cj.angle));

        // Gap-junction vascular ATP sharing (100% symmetric & energy-conserving)
        let gj = genomes[j];
        let jbcount = (cj.state_flags >> 8u) & 15u;
        let expr_j = express_phenotype(gj, jbcount, cj.morph.x);
        let cap_j = cell_energy_capacity(gj, expr_j.w);
        let fill_j = cj.energy / max(cap_j, 0.5);

        let share_gene = 0.5 * (g.tissue_genes.z + gj.tissue_genes.z);
        let vasc_boost = 0.35 + 0.65 * share_gene + 0.35 * max(expr_pre.w, expr_j.w);
        let raw_flow = (fill_j - fill_i) * 0.095 * vasc_boost * min(cap_i, cap_j);
        let max_transfer = min(c.energy, cj.energy) * 0.14 + 0.02;
        let flow = clamp(raw_flow, -max_transfer, max_transfer);

        if (flow > 0.0) {
            vascular_delta += flow * 0.985; // 1.5% transport heat loss
        } else {
            vascular_delta += flow;
        }
        net_flow_vis += flow;

        // Morphogen A diffuses gently across tissue bonds
        morph_a_sum += cj.morph.x;
    }

    let bcount = new_b.count;
    bonds_out[idx] = new_b;

    // Update morphogen A (smooth tissue diffusion + slight anchor at endpoints) & morphogen B (core depth)
    if (bcount > 0u) {
        let avg_ma = morph_a_sum / f32(bcount);
        c.morph.x = clamp(mix(c.morph.x, avg_ma, 0.035), 0.02, 0.98);
    } else {
        c.morph.x = mix(c.morph.x, 0.5, 0.05);
    }
    let core_depth = clamp(f32(bcount) / 5.0, 0.0, 1.0);
    c.morph.y = mix(c.morph.y, core_depth, 0.15);
    c.morph.z = mix(c.morph.z, clamp(net_flow_vis * 18.0, -1.0, 1.0), 0.25);

    // 2. Live Gene Regulation -> Expressed cellular role!
    let expr = express_phenotype(g, bcount, c.morph.x);
    // Interior core cells suppress flagella to save energy; outer/solitary cells swim!
    let cilia_exposure = select(1.0, select(0.85, 0.20, bcount >= 4u), bcount >= 2u);
    let eff_motility = expr.z * cilia_exposure;
    c.morph.w = eff_motility;

    // 3. Sense chemical fields + spatial gradients
    let fwd = vec2<f32>(cos(c.angle), sin(c.angle));
    let right = vec2<f32>(-fwd.y, fwd.x);
    let sense_dist = max(c.radius * 2.1, 8.5);
    let f_here = sample_field_bilinear(c.pos);
    let f_fwd = sample_field_bilinear(wrap_pos(c.pos + fwd * sense_dist, ws));
    let f_left = sample_field_bilinear(wrap_pos(c.pos - right * sense_dist, ws));
    let f_right = sample_field_bilinear(wrap_pos(c.pos + right * sense_dist, ws));

    let grad_fwd = f_fwd - f_here;
    let grad_side = f_right - f_left;

    // 4. Spatial hash 3x3 soft-body collisions & local crowding
    let gdim = i32(params.grid_dim);
    let gscale = f32(params.grid_dim) / ws;
    let cx = i32(clamp(floor(c.pos.x * gscale), 0.0, f32(gdim - 1)));
    let cy = i32(clamp(floor(c.pos.y * gscale), 0.0, f32(gdim - 1)));

    var repulse = vec2<f32>(0.0, 0.0);
    var crowd: f32 = 0.0;
    let sense_range = max(c.radius * 3.0, 26.0);
    let sense_range_sq = sense_range * sense_range;

    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let ny = ((cy + dy) % gdim + gdim) % gdim;
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let nx = ((cx + dx) % gdim + gdim) % gdim;
            let bucket = u32(ny * gdim + nx);
            let start = grid_offsets[bucket];
            let count = min(grid_counts[bucket], 56u);

            for (var k: u32 = 0u; k < count; k = k + 1u) {
                let j = sorted_indices[start + k];
                if (j == idx) { continue; }
                let cj = cells_in[j];
                if (cj.alive != 1u) { continue; }

                let delta = wrap_delta(cj.pos - c.pos, ws);
                let dist_sq = dot(delta, delta);
                if (dist_sq >= sense_range_sq) { continue; }

                let dist = sqrt(max(dist_sq, 0.0001));
                let prox = 1.0 - dist / sense_range;
                // Bonded kin shade each other less than foreign competitors (cohesive leaf/tissue bonus!)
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

    // 5. Steering & collective swimming (phototaxis + chemotaxis + tissue heading alignment)
    var align_side: f32 = 0.0;
    if (bcount > 0u) {
        let alen = length(align_vec);
        if (alen > 0.001) {
            align_side = dot(align_vec / alen, right);
        }
    }

    let steer_signal =
        g.steer_w.x * clamp(grad_side.x * 6.5, -2.0, 2.0) +
        g.steer_w.y * clamp(grad_side.y * 5.5, -2.0, 2.0) +
        g.steer_w.z * clamp(grad_side.z * 5.5, -2.0, 2.0) +
        (0.5 + g.steer_w.w) * align_side * 2.2;

    var rng = pcg_hash(idx ^ (params.tick * 1664525u + 1013904223u));
    // Bigger & bonded cells experience less chaotic Brownian rotation!
    let brownian_scale = 0.24 / (1.0 + f32(bcount) * 0.6 + (c.radius / 4.5));
    let jitter = rand_normal(&rng) * brownian_scale;

    let turn_rate = clamp(tanh(steer_signal) * 4.2 + jitter, -5.0, 5.0);
    c.angle = c.angle + turn_rate * dt;

    let new_fwd = vec2<f32>(cos(c.angle), sin(c.angle));
    let thrust_raw =
        g.behavior_w.x * clamp(grad_fwd.x * 6.0, -2.0, 2.0) +
        g.behavior_w.y * clamp(grad_fwd.y * 5.5, -2.0, 2.0) +
        0.35;
    let thrust_effort = clamp(0.5 + 0.5 * tanh(thrust_raw), 0.0, 1.0);

    // Cooperative cilia propulsion: bonded organisms push cleanly against fluid drag
    let mass = 0.55 + 0.45 * (c.radius / 3.5) * (c.radius / 3.5);
    let swim_force = new_fwd * (eff_motility * thrust_effort * 108.0);

    let acc = (swim_force + repulse + bond_force) / mass;
    // Streamlining bonus for bonded tissue swimming together
    let drag_eff = params.fluid_drag * (1.0 - 0.075 * min(f32(bcount), 4.0));
    let drag_factor = exp(-drag_eff * dt);
    c.vel = (c.vel + acc * dt) * drag_factor;
    let speed = length(c.vel);
    if (speed > 62.0) {
        c.vel = c.vel * (62.0 / speed);
    }
    c.pos = wrap_pos(c.pos + c.vel * dt, ws);

    // 6. Metabolism & Kleiber-law Thermodynamics (bigger cells & cohesive tissue win naturally!)
    let pix = field_pixel_index(c.pos);
    var flags: u32 = (bcount << 8u);

    // Surface area scales photosynthesis & nutrient uptake
    let surface_scale = pow(c.radius / 3.5, 1.35);

    // Photosynthesis (self-shaded by crowding, but bonded kin self-shade gently)
    let shade = 1.0 / (1.0 + 0.28 * crowd);
    let photo_gain = f_here.x * params.light_intensity * expr.x * 0.0135 * surface_scale * shade;
    if (photo_gain > 0.003) {
        flags |= FLAG_PHOTO_ACTIVE;
    }

    // Chemotrophy (absorbs dissolved nutrients from soup)
    let want_nutr = expr.y * 0.0195 * surface_scale;
    let chemo_gain = min(max(f_here.y, 0.0) * 0.17, want_nutr);
    if (chemo_gain > 0.0001) {
        add_field_delta(pix, 1u, -chemo_gain * 1.12);
    }

    // Pheromone trail emission (helps colonies & spores sense rich thriving zones)
    if (photo_gain + chemo_gain > 0.005) {
        add_field_delta(pix, 2u, 0.0035 * (0.4 + 0.6 * expr.y));
    }

    // Basal upkeep: Kleiber's 3/4-ish power law (radius^1.45 < area^2) + tissue membrane stabilization discount!
    let kleiber_cost = pow(c.radius / 3.5, 1.45);
    let tissue_discount = 1.0 - 0.065 * min(f32(bcount), 5.0);
    // Larger & bonded organisms live longer before senescence!
    let max_lifespan = 165.0 + 28.0 * min(f32(bcount), 5.0) + 14.0 * (c.radius - 3.0);
    let age_factor = 1.0 + max(c.age - max_lifespan * 0.62, 0.0) * 0.015;

    let upkeep = params.basal_cost * kleiber_cost * tissue_discount * age_factor * (0.85 + 0.25 * expr.w);
    let swim_cost = 0.0022 * eff_motility * thrust_effort * thrust_effort;

    // Ambient toxin damage: strongly buffered by structural walls AND multicellular shielding!
    let toxin_shield = clamp(0.58 * expr.w + 0.11 * f32(bcount), 0.0, 0.92);
    let toxin_dmg = max(f_here.w, 0.0) * params.toxin_potency * (1.0 - toxin_shield);

    c.energy = c.energy + photo_gain + chemo_gain + vascular_delta - upkeep - swim_cost - toxin_dmg;
    c.age = c.age + dt;

    if (vascular_delta > 0.001) {
        flags |= FLAG_VASCULAR_IN;
    }

    // Gentle metabolic waste excretion (drains into soup)
    if ((params.tick + idx) % 4u == 0u) {
        add_field_delta(pix, 3u, upkeep * 0.30);
    }

    // Smooth physical growth up to the cell's genetically encoded max radius (2.5 .. 10.0!)
    let cap_now = cell_energy_capacity(g, expr.w);
    let r_max = cell_target_max_radius(g, expr.w);
    let r_min = max(r_max * 0.48, 1.8);
    let energy_frac = clamp(c.energy / max(cap_now, 0.5), 0.0, 1.15);
    let target_r = mix(r_min, r_max, sqrt(clamp(energy_frac, 0.0, 1.0)));
    c.radius = mix(c.radius, target_r, 0.09);

    // Live color reflects differentiated cellular role + metabolic activity
    let activity = clamp((photo_gain + chemo_gain) * 65.0 + abs(vascular_delta) * 20.0 + eff_motility * 0.25, 0.18, 1.0);
    c.color_tint = expressed_to_color(expr, mix(c.color_tint.a, activity, 0.22));

    // Death (lysis) or Mitosis / Spore Budding trigger
    if (c.energy <= 0.0 || c.age > max_lifespan) {
        let biomass = 0.42 * (c.radius / 3.5) * (c.radius / 3.5) + max(c.energy, 0.0) * 0.85;
        add_field_delta(pix, 1u, biomass);
        c.alive = 2u;
        c.energy = 0.0;
        c.state_flags = 0u;
    } else {
        // Divide once ATP reaches cell capacity (bigger cells store huge energy before budding!)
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

    cells_out[idx] = c;
}
