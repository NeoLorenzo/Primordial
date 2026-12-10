// Sealed Petri Dish GPU Telemetry & Exact Closed-Mass Balance Reduction (64 bytes).

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells: array<CellState>;
@group(0) @binding(2) var<storage, read> genomes: array<Genome>;
@group(0) @binding(3) var<storage, read> fields: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> stats: StatsGpu;

@compute @workgroup_size(1)
fn stats_clear() {
    atomicStore(&stats.live_count, 0u);
    atomicStore(&stats.max_generation, 0u);
    atomicStore(&stats.bonded_cells, 0u);
    atomicStore(&stats.total_bonds_x2, 0u);
    atomicStore(&stats.giant_cells, 0u);
    atomicStore(&stats.multi_core_cells, 0u);
    atomicStore(&stats.sum_radius_fp, 0u);
    atomicStore(&stats.sum_biomass_fp, 0u);
    atomicStore(&stats.sum_minerals_fp, 0u);
    atomicStore(&stats.sum_organics_fp, 0u);
    atomicStore(&stats.sum_photo_fp, 0u);
    atomicStore(&stats.sum_chemo_fp, 0u);
    atomicStore(&stats.sum_motil_fp, 0u);
    atomicStore(&stats.sum_store_fp, 0u);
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
    let bcount = (c.state_flags >> 8u) & 15u;
    let expr = express_phenotype(g, bcount, c.morph.x);

    atomicAdd(&stats.live_count, 1u);
    atomicMax(&stats.max_generation, c.generation);
    if (bcount >= 1u) {
        atomicAdd(&stats.bonded_cells, 1u);
        atomicAdd(&stats.total_bonds_x2, bcount);
    }
    if (bcount >= 3u) {
        atomicAdd(&stats.multi_core_cells, 1u);
    }
    if (c.radius > 5.2) {
        atomicAdd(&stats.giant_cells, 1u);
    }

    atomicAdd(&stats.sum_radius_fp, u32(clamp(round(c.radius * 64.0), 0.0, 65535.0)));
    atomicAdd(&stats.sum_biomass_fp, u32(clamp(round(c.energy * 64.0), 0.0, 65535.0)));
    atomicAdd(&stats.sum_photo_fp, u32(clamp(round(expr.x * 1024.0), 0.0, 1024.0)));
    atomicAdd(&stats.sum_chemo_fp, u32(clamp(round(expr.y * 1024.0), 0.0, 1024.0)));
    atomicAdd(&stats.sum_motil_fp, u32(clamp(round(expr.z * 1024.0), 0.0, 1024.0)));
    atomicAdd(&stats.sum_store_fp, u32(clamp(round(expr.w * 1024.0), 0.0, 1024.0)));
}

@compute @workgroup_size(16, 16)
fn stats_reduce_fields(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = params.field_res;
    if (gid.x >= res || gid.y >= res) { return; }
    if (!pixel_inside_dish(i32(gid.x), i32(gid.y), i32(res), params.world_size, params.dish_radius)) {
        return;
    }
    let f = fields[gid.y * res + gid.x];
    let m_fp = u32(clamp(round(f.y * 64.0), 0.0, 65535.0));
    let o_fp = u32(clamp(round(f.z * 64.0), 0.0, 65535.0));
    if (m_fp > 0u) { atomicAdd(&stats.sum_minerals_fp, m_fp); }
    if (o_fp > 0u) { atomicAdd(&stats.sum_organics_fp, o_fp); }
}
