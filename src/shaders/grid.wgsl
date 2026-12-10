// GPU Uniform Spatial Hash Grid (Counting Sort + Hillis-Steele Prefix Sum)

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells_in: array<CellState>;
@group(0) @binding(2) var<storage, read_write> grid_counts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> grid_offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> grid_block_sums: array<u32>;
@group(0) @binding(5) var<storage, read_write> grid_cursors: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> sorted_indices: array<u32>;

fn pos_to_bucket(pos: vec2<f32>) -> u32 {
    let dim = params.grid_dim;
    let scale = f32(dim) / params.world_size;
    let gx = u32(clamp(floor(pos.x * scale), 0.0, f32(dim - 1u)));
    let gy = u32(clamp(floor(pos.y * scale), 0.0, f32(dim - 1u)));
    return gy * dim + gx;
}

@compute @workgroup_size(256)
fn grid_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.grid_dim * params.grid_dim;
    if (idx >= total) { return; }
    atomicStore(&grid_counts[idx], 0u);
    grid_offsets[idx] = 0u;
}

@compute @workgroup_size(256)
fn grid_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.max_cells) { return; }
    let c = cells_in[idx];
    if (c.alive != 1u) { return; }
    let b = pos_to_bucket(c.pos);
    atomicAdd(&grid_counts[b], 1u);
}

var<workgroup> wg_scan: array<u32, 256>;

@compute @workgroup_size(256)
fn scan_blocks(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wg_v: vec3<u32>,
) {
    let idx = gid.x;
    let lid = lid_v.x;
    let total = params.grid_dim * params.grid_dim;

    if (idx < total) {
        wg_scan[lid] = atomicLoad(&grid_counts[idx]);
    } else {
        wg_scan[lid] = 0u;
    }
    workgroupBarrier();

    // 8-step inclusive Hillis-Steele scan in shared memory
    for (var offset: u32 = 1u; offset < 256u; offset = offset << 1u) {
        var v = wg_scan[lid];
        if (lid >= offset) {
            v = v + wg_scan[lid - offset];
        }
        workgroupBarrier();
        wg_scan[lid] = v;
        workgroupBarrier();
    }

    let excl = select(0u, wg_scan[lid - 1u], lid > 0u);
    if (idx < total) {
        grid_offsets[idx] = excl;
    }
    if (lid == 255u) {
        grid_block_sums[wg_v.x] = wg_scan[255u];
    }
}

var<workgroup> wg_block_scan: array<u32, 16>;

@compute @workgroup_size(16)
fn scan_block_sums(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    wg_block_scan[lid] = grid_block_sums[lid];
    workgroupBarrier();

    for (var offset: u32 = 1u; offset < 16u; offset = offset << 1u) {
        var v = wg_block_scan[lid];
        if (lid >= offset) {
            v = v + wg_block_scan[lid - offset];
        }
        workgroupBarrier();
        wg_block_scan[lid] = v;
        workgroupBarrier();
    }

    let excl = select(0u, wg_block_scan[lid - 1u], lid > 0u);
    grid_block_sums[lid] = excl;
}

@compute @workgroup_size(256)
fn scan_add_offsets(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wg_v: vec3<u32>,
) {
    let idx = gid.x;
    let total = params.grid_dim * params.grid_dim;
    if (idx >= total) { return; }
    let off = grid_offsets[idx] + grid_block_sums[wg_v.x];
    grid_offsets[idx] = off;
    atomicStore(&grid_cursors[idx], off);
}

@compute @workgroup_size(256)
fn grid_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.max_cells) { return; }
    let c = cells_in[idx];
    if (c.alive != 1u) { return; }
    let b = pos_to_bucket(c.pos);
    let slot = atomicAdd(&grid_cursors[b], 1u);
    if (slot < params.max_cells) {
        sorted_indices[slot] = idx;
    }
}
