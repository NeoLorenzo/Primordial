// Lock-free GPU cell lifecycle: reclaim dead slots -> spawn mitosis daughters -> clamp stack.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> cells: array<CellState>;
@group(0) @binding(2) var<storage, read_write> genomes: array<Genome>;
@group(0) @binding(3) var<storage, read_write> free_list: array<u32>;
@group(0) @binding(4) var<storage, read_write> free_top: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read_write> stats: StatsGpu;

fn mutate_genome(parent: Genome, seed_in: u32, mut_scale: f32) -> Genome {
    var seed = seed_in;
    var g = parent;
    let base_rate = clamp(parent.traits1.z, 0.015, 0.18) * mut_scale;
    // Occasional larger evolutionary jump (5% chance)
    let jump = select(1.0, 2.8, rand01(&seed) < 0.05);
    let r = base_rate * jump;

    // Mutate metabolic budget and re-normalize to simplex (sum = 1.0)
    var t0 = g.traits0 + vec4<f32>(
        rand_normal(&seed),
        rand_normal(&seed),
        rand_normal(&seed),
        rand_normal(&seed),
    ) * (r * 0.75);
    t0 = max(t0, vec4<f32>(0.01));
    let sum0 = t0.x + t0.y + t0.z + t0.w;
    g.traits0 = t0 / max(sum0, 0.001);

    // Mutate life history & morphology
    g.traits1 = vec4<f32>(
        clamp(g.traits1.x + rand_normal(&seed) * r * 0.8, 0.0, 1.0),
        clamp(g.traits1.y + rand_normal(&seed) * r * 0.7, 0.05, 0.98),
        clamp(g.traits1.z + rand_normal(&seed) * r * 0.15, 0.015, 0.18),
        fract(g.traits1.w + rand_normal(&seed) * r * 0.35 + 1.0),
    );

    // Mutate sensor-to-motor micro-brain
    g.steer_w = clamp(
        g.steer_w + vec4<f32>(
            rand_normal(&seed), rand_normal(&seed), rand_normal(&seed), rand_normal(&seed)
        ) * (r * 1.4),
        vec4<f32>(-3.0),
        vec4<f32>(3.0),
    );
    g.thrust_w = clamp(
        g.thrust_w + vec4<f32>(
            rand_normal(&seed), rand_normal(&seed), rand_normal(&seed), rand_normal(&seed)
        ) * (r * 1.2),
        vec4<f32>(-2.5),
        vec4<f32>(2.5),
    );
    g.secret_w = clamp(
        g.secret_w + vec4<f32>(
            rand_normal(&seed), rand_normal(&seed), rand_normal(&seed), rand_normal(&seed)
        ) * (r * 0.9),
        vec4<f32>(-1.5),
        vec4<f32>(1.5),
    );
    g.extra_w = clamp(
        g.extra_w + vec4<f32>(
            rand_normal(&seed), rand_normal(&seed), rand_normal(&seed), rand_normal(&seed)
        ) * (r * 0.8),
        vec4<f32>(-1.0),
        vec4<f32>(1.5),
    );
    return g;
}

@compute @workgroup_size(256)
fn reclaim_dead(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.max_cells) { return; }
    if (cells[idx].alive != 2u) { return; }

    cells[idx].alive = 0u;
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

    // Pop a free slot atomically (no pushes happen in this pass)
    let slot = atomicSub(&free_top[0], 1) - 1;
    if (slot < 0) {
        // World at max capacity; clear divide flag and continue living
        parent.state_flags &= ~FLAG_WANT_DIVIDE;
        cells[idx] = parent;
        return;
    }

    let child_idx = free_list[u32(slot)];
    let parent_g = genomes[idx];
    let seed = pcg_hash(idx * 2654435761u ^ (params.tick * 2246822519u) ^ child_idx);
    let child_g = mutate_genome(parent_g, seed, params.mutation_scale);

    // Thermodynamic mitosis cost
    let mitosis_cost = 0.14;
    let half_energy = max((parent.energy - mitosis_cost) * 0.5, 0.25);

    let split_angle = parent.angle + 1.5707963 + parent_g.extra_w.x * 0.5;
    let axis = vec2<f32>(cos(split_angle), sin(split_angle));
    let sep = max(parent.radius * 0.62, 1.8);
    let new_radius = max(parent.radius * 0.74, 2.0);

    var child = parent;
    child.pos = wrap_pos(parent.pos + axis * sep, params.world_size);
    child.vel = parent.vel + axis * 4.5;
    child.angle = parent.angle + (f32(seed & 255u) / 255.0 - 0.5) * 0.6;
    child.radius = new_radius;
    child.energy = half_energy;
    child.age = 0.0;
    child.alive = 1u;
    child.generation = parent.generation + 1u;
    child.state_flags = 0u;
    child.color_tint = genome_to_color(child_g, 0.85);

    // Update parent cell
    parent.pos = wrap_pos(parent.pos - axis * sep, params.world_size);
    parent.vel = parent.vel - axis * 4.5;
    parent.radius = new_radius;
    parent.energy = half_energy;
    parent.age = parent.age * 0.5;
    parent.state_flags &= ~FLAG_WANT_DIVIDE;

    genomes[child_idx] = child_g;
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
