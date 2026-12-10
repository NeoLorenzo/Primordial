// GPU ecosystem stats reduction (runs once per rendered frame into a 64-byte buffer).

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells: array<CellState>;
@group(0) @binding(2) var<storage, read> genomes: array<Genome>;
@group(0) @binding(3) var<storage, read> fields: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> stats: StatsGpu;

@compute @workgroup_size(1)
fn stats_clear() {
    atomicStore(&stats.live_count, 0u);
    atomicStore(&stats.max_generation, 0u);
    atomicStore(&stats.sum_energy_fp, 0u);
    atomicStore(&stats.sum_photo_fp, 0u);
    atomicStore(&stats.sum_chemo_fp, 0u);
    atomicStore(&stats.sum_pred_fp, 0u);
    atomicStore(&stats.sum_armor_fp, 0u);
    atomicStore(&stats.sum_motility_fp, 0u);
    atomicStore(&stats.sum_nutrients_fp, 0u);
    atomicStore(&stats.photo_specialists, 0u);
    atomicStore(&stats.chemo_specialists, 0u);
    atomicStore(&stats.pred_specialists, 0u);
    atomicStore(&stats.armor_specialists, 0u);
    // births & deaths accumulate across sub-steps and are cleared explicitly after readback
}

@compute @workgroup_size(1)
fn stats_clear_events() {
    atomicStore(&stats.births, 0u);
    atomicStore(&stats.deaths, 0u);
}

@compute @workgroup_size(256)
fn stats_reduce_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.max_cells) { return; }
    let c = cells[idx];
    if (c.alive != 1u) { return; }

    let g = genomes[idx];
    atomicAdd(&stats.live_count, 1u);
    atomicMax(&stats.max_generation, c.generation);
    atomicAdd(&stats.sum_energy_fp, u32(clamp(c.energy * 64.0, 0.0, 65535.0)));
    atomicAdd(&stats.sum_photo_fp, u32(clamp(g.traits0.x * 1024.0, 0.0, 1024.0)));
    atomicAdd(&stats.sum_chemo_fp, u32(clamp(g.traits0.y * 1024.0, 0.0, 1024.0)));
    atomicAdd(&stats.sum_pred_fp, u32(clamp(g.traits0.z * 1024.0, 0.0, 1024.0)));
    atomicAdd(&stats.sum_armor_fp, u32(clamp(g.traits0.w * 1024.0, 0.0, 1024.0)));
    atomicAdd(&stats.sum_motility_fp, u32(clamp(g.traits1.x * 1024.0, 0.0, 1024.0)));

    if (g.traits0.x > 0.45) { atomicAdd(&stats.photo_specialists, 1u); }
    if (g.traits0.y > 0.45) { atomicAdd(&stats.chemo_specialists, 1u); }
    if (g.traits0.z > 0.35) { atomicAdd(&stats.pred_specialists, 1u); }
    if (g.traits0.w > 0.35) { atomicAdd(&stats.armor_specialists, 1u); }
}

@compute @workgroup_size(16, 16)
fn stats_reduce_fields(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = params.field_res;
    if (gid.x >= res || gid.y >= res) { return; }
    let f = fields[gid.y * res + gid.x];
    let n_fp = u32(clamp(f.y * 64.0, 0.0, 65535.0));
    if (n_fp > 0u) {
        atomicAdd(&stats.sum_nutrients_fp, n_fp);
    }
}
