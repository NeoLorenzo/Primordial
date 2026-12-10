// Exact zero-sum GPU mitosis & spore budding inside the circular glass Petri dish.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> cells: array<CellState>;
@group(0) @binding(2) var<storage, read_write> genomes: array<Genome>;
@group(0) @binding(3) var<storage, read_write> bonds: array<BondList>;
@group(0) @binding(4) var<storage, read_write> free_list: array<u32>;
@group(0) @binding(5) var<storage, read_write> free_top: array<atomic<i32>>;
@group(0) @binding(6) var<storage, read_write> stats: StatsGpu;

fn mutate_genome(parent: Genome, seed_in: u32, mut_scale: f32) -> Genome {
    var seed = seed_in;
    var g = parent;
    let base_rate = clamp(parent.behavior_w.z, 0.018, 0.18) * mut_scale;
    let jump = select(1.0, 2.6, rand01(&seed) < 0.06);
    let r = base_rate * jump;

    var bm = g.base_metab + vec4<f32>(
        rand_normal(&seed), rand_normal(&seed), rand_normal(&seed), rand_normal(&seed)
    ) * (r * 0.7);
    bm = max(bm, vec4<f32>(0.02));
    g.base_metab = bm / max(bm.x + bm.y + bm.z + bm.w, 0.001);

    g.reg_edge = clamp(
        g.reg_edge + vec4<f32>(
            rand_normal(&seed), rand_normal(&seed), rand_normal(&seed), rand_normal(&seed)
        ) * (r * 1.1),
        vec4<f32>(-1.6),
        vec4<f32>(1.6),
    );
    g.reg_morph = clamp(
        g.reg_morph + vec4<f32>(
            rand_normal(&seed), rand_normal(&seed), rand_normal(&seed), rand_normal(&seed)
        ) * (r * 1.1),
        vec4<f32>(-1.6),
        vec4<f32>(1.6),
    );

    g.morpho_genes = vec4<f32>(
        clamp(g.morpho_genes.x + rand_normal(&seed) * r * 0.85, 0.0, 1.0),
        clamp(g.morpho_genes.y + rand_normal(&seed) * r * 0.80, 0.0, 1.0),
        clamp(g.morpho_genes.z + rand_normal(&seed) * r * 0.75, 0.0, 1.0),
        clamp(g.morpho_genes.w + rand_normal(&seed) * r * 0.90, -1.0, 1.0),
    );

    g.tissue_genes = clamp(
        g.tissue_genes + vec4<f32>(
            rand_normal(&seed), rand_normal(&seed), rand_normal(&seed), rand_normal(&seed)
        ) * (r * 0.75),
        vec4<f32>(0.0),
        vec4<f32>(1.0),
    );

    g.steer_w = clamp(
        g.steer_w + vec4<f32>(
            rand_normal(&seed), rand_normal(&seed), rand_normal(&seed), rand_normal(&seed)
        ) * (r * 1.25),
        vec4<f32>(-2.5),
        vec4<f32>(2.5),
    );
    g.behavior_w = vec4<f32>(
        clamp(g.behavior_w.x + rand_normal(&seed) * r * 1.1, -2.0, 2.0),
        clamp(g.behavior_w.y + rand_normal(&seed) * r * 1.1, -2.0, 2.0),
        clamp(g.behavior_w.z + rand_normal(&seed) * r * 0.15, 0.018, 0.18),
        clamp(g.behavior_w.w + rand_normal(&seed) * r * 0.7, -1.0, 1.0),
    );
    return g;
}

@compute @workgroup_size(256)
fn reclaim_dead(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.max_cells) { return; }
    if (cells[idx].alive != 2u) { return; }

    cells[idx].alive = 0u;
    var empty_b: BondList;
    empty_b.count = 0u;
    for (var k: u32 = 0u; k < MAX_BONDS; k = k + 1u) {
        empty_b.peers[k] = INVALID_CELL;
    }
    bonds[idx] = empty_b;

    let slot = atomicAdd(&free_top[0], 1);
    if (slot >= 0 && u32(slot) < params.max_cells) {
        free_list[u32(slot)] = idx;
    }
    atomicAdd(&stats.deaths, 1u);
}

@compute @workgroup_size(256)
fn spawn_mitosis(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.max_cells) { return; }

    var parent = cells[idx];
    if (parent.alive != 1u || (parent.state_flags & FLAG_WANT_DIVIDE) == 0u) {
        return;
    }

    let slot = atomicSub(&free_top[0], 1) - 1;
    if (slot < 0) {
        parent.state_flags &= ~(FLAG_WANT_DIVIDE | FLAG_SPORE_BUD);
        cells[idx] = parent;
        return;
    }

    let child_idx = free_list[u32(slot)];
    let parent_g = genomes[idx];
    var seed = pcg_hash(idx * 2654435761u ^ (params.tick * 2246822519u) ^ child_idx);

    var p_bonds = bonds[idx];
    let max_b = cell_max_bonds(parent_g);
    let wants_spore = (parent.state_flags & FLAG_SPORE_BUD) != 0u;
    let stay_bonded = !wants_spore
        && p_bonds.count < max_b
        && p_bonds.count < MAX_BONDS
        && (rand01(&seed) < parent_g.morpho_genes.y);

    var child_g = parent_g;
    if (!stay_bonded) {
        child_g = mutate_genome(parent_g, seed, params.mutation_scale);
    }

    // Exact zero-sum biomass conservation across parent -> parent + child!
    let total_m = parent.energy;
    let child_frac = select(select(0.48, 0.36, parent.radius > 5.2), 0.48, stay_bonded);
    let child_energy = total_m * child_frac;
    let parent_energy = total_m - child_energy;

    let angle_offset = parent_g.morpho_genes.w * 2.35 + (rand01(&seed) - 0.5) * 0.25;
    let bud_angle = parent.angle + angle_offset;
    let axis = vec2<f32>(cos(bud_angle), sin(bud_angle));

    let child_r = max(parent.radius * select(0.68, 0.78, stay_bonded), 2.0);
    let parent_r = max(parent.radius * select(0.84, 0.80, stay_bonded), 2.0);
    let sep = (parent_r + child_r) * select(0.88, 0.92, stay_bonded);

    var child = parent;
    child.pos = clamp_inside_dish(parent.pos + axis * sep, params.world_size, params.dish_radius - child_r - 2.0);
    child.vel = parent.vel + axis * select(11.0, 2.5, stay_bonded);
    child.angle = bud_angle;
    child.radius = child_r;
    child.energy = child_energy;
    child.age = 0.0;
    child.alive = 1u;

    var c_bonds: BondList;
    c_bonds.count = 0u;
    for (var k: u32 = 0u; k < MAX_BONDS; k = k + 1u) {
        c_bonds.peers[k] = INVALID_CELL;
    }

    if (stay_bonded) {
        p_bonds.peers[p_bonds.count] = child_idx;
        p_bonds.count = p_bonds.count + 1u;
        c_bonds.peers[0u] = idx;
        c_bonds.count = 1u;

        child.organism_id = parent.organism_id;
        child.generation = parent.generation;
        let polarity_shift = parent_g.behavior_w.w * 0.28;
        child.morph = vec4<f32>(
            clamp(parent.morph.x + polarity_shift, 0.04, 0.96),
            0.2,
            0.0,
            parent.morph.w,
        );
        child.state_flags = (1u << 8u);
    } else {
        child.organism_id = pcg_hash(child_idx ^ (params.tick * 747796405u + 1337u));
        child.generation = parent.generation + 1u;
        child.morph = vec4<f32>(0.5, 0.0, 0.0, 0.5);
        child.state_flags = 0u;
    }

    let c_expr = express_phenotype(child_g, c_bonds.count, child.morph.x);
    child.color_tint = expressed_to_color(c_expr, 0.85);

    parent.pos = clamp_inside_dish(parent.pos - axis * (sep * 0.25), params.world_size, params.dish_radius - parent_r - 2.0);
    parent.vel = parent.vel - axis * select(2.5, 1.5, stay_bonded);
    parent.radius = parent_r;
    parent.energy = parent_energy;
    parent.state_flags = (p_bonds.count << 8u);

    genomes[child_idx] = child_g;
    bonds[child_idx] = c_bonds;
    bonds[idx] = p_bonds;
    cells[child_idx] = child;
    cells[idx] = parent;
    atomicAdd(&stats.births, 1u);
}

@compute @workgroup_size(1)
fn clamp_free_top() {
    let cur = atomicLoad(&free_top[0]);
    if (cur < 0) {
        atomicStore(&free_top[0], 0);
    } else if (cur > i32(params.max_cells)) {
        atomicStore(&free_top[0], i32(params.max_cells));
    }
}
