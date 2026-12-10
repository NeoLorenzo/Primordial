// Non-wrapping Euclidean GPU kin cross-linking inside the circular Petri dish.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells: array<CellState>;
@group(0) @binding(2) var<storage, read> genomes: array<Genome>;
@group(0) @binding(3) var<storage, read_write> bonds: array<BondList>;
@group(0) @binding(4) var<storage, read_write> proposals: array<u32>;
@group(0) @binding(5) var<storage, read> grid_offsets: array<u32>;
@group(0) @binding(6) var<storage, read> grid_counts: array<u32>;
@group(0) @binding(7) var<storage, read> sorted_indices: array<u32>;

fn already_bonded(bl: BondList, peer: u32) -> bool {
    for (var k: u32 = 0u; k < bl.count; k = k + 1u) {
        if (bl.peers[k] == peer) { return true; }
    }
    return false;
}

@compute @workgroup_size(256)
fn bond_propose(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.max_cells) { return; }

    proposals[idx] = INVALID_CELL;
    let c = cells[idx];
    if (c.alive != 1u) { return; }

    let g = genomes[idx];
    if (g.tissue_genes.y < 0.25) { return; }
    let max_b = cell_max_bonds(g);
    let my_b = bonds[idx];
    if (my_b.count >= max_b || my_b.count >= MAX_BONDS) { return; }

    let ws = params.world_size;
    let gdim = i32(params.grid_dim);
    let gscale = f32(params.grid_dim) / ws;
    let cx = i32(clamp(floor(c.pos.x * gscale), 0.0, f32(gdim - 1)));
    let cy = i32(clamp(floor(c.pos.y * gscale), 0.0, f32(gdim - 1)));

    let min_x = max(cx - 1, 0);
    let max_x = min(cx + 1, gdim - 1);
    let min_y = max(cy - 1, 0);
    let max_y = min(cy + 1, gdim - 1);

    var best_j = INVALID_CELL;
    var best_d2: f32 = 1e9;

    for (var ny: i32 = min_y; ny <= max_y; ny = ny + 1) {
        for (var nx: i32 = min_x; nx <= max_x; nx = nx + 1) {
            let bucket = u32(ny * gdim + nx);
            let start = grid_offsets[bucket];
            let count = min(grid_counts[bucket], 48u);

            for (var k: u32 = 0u; k < count; k = k + 1u) {
                let j = sorted_indices[start + k];
                if (j == idx) { continue; }
                let cj = cells[j];
                if (cj.alive != 1u || cj.organism_id != c.organism_id) { continue; }

                let gj = genomes[j];
                if (gj.tissue_genes.y < 0.25) { continue; }
                let jb = bonds[j];
                if (jb.count >= cell_max_bonds(gj) || jb.count >= MAX_BONDS) { continue; }
                if (already_bonded(my_b, j)) { continue; }

                let d = cj.pos - c.pos;
                let d2 = dot(d, d);
                let max_d = (c.radius + cj.radius) * 1.48;
                if (d2 < max_d * max_d && d2 < best_d2) {
                    best_d2 = d2;
                    best_j = j;
                }
            }
        }
    }

    proposals[idx] = best_j;
}

@compute @workgroup_size(256)
fn bond_accept(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.max_cells) { return; }

    let j = proposals[idx];
    if (j == INVALID_CELL || j >= params.max_cells) { return; }

    if (proposals[j] == idx) {
        var my_b = bonds[idx];
        if (my_b.count < MAX_BONDS && !already_bonded(my_b, j)) {
            my_b.peers[my_b.count] = j;
            my_b.count = my_b.count + 1u;
            bonds[idx] = my_b;
        }
    }
}
