// Sealed Circular Glass Petri Dish Darkfield Microscope Renderer:
// 1) Dark microscope stage, borosilicate glass rim, liquid meniscus & closed chemical fields
// 2) Procedural organic cells (microbes up to giant macro-cells)
// 3) Luminous internal vascular bridges & traveling ATP pulses

struct CameraUniforms {
    center: vec2<f32>,
    viewport: vec2<f32>,
    zoom: f32,
    world_size: f32,
    dish_radius: f32,
    time: f32,
    lens_mode: u32,
    field_res: u32,
    selected_cell: u32,
    selected_organism: u32,
    show_fields: f32,
    glow_intensity: f32,
    show_bonds: f32,
    brush_active: f32,
    brush_pos_rad: vec4<f32>, // xy = brush pos, z = brush rad, w = lamp_angle
};

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var<storage, read> fields: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> cells: array<CellState>;
@group(0) @binding(3) var<storage, read> genomes: array<Genome>;
@group(0) @binding(4) var<storage, read> bonds: array<BondList>;

// ===================== 1. CIRCULAR GLASS PETRI DISH & OPTICAL FIELDS =====================

struct BgOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bg(@builtin(vertex_index) vid: u32) -> BgOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 3.0,  1.0),
    );
    let p = pos[vid];
    var out: BgOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn sample_field_dish(world_pos: vec2<f32>) -> vec4<f32> {
    let clamped = clamp_inside_dish(world_pos, cam.world_size, cam.dish_radius - 5.0);
    let fres = f32(cam.field_res);
    let u = clamp((clamped.x / cam.world_size) * fres - 0.5, 0.0, fres - 1.001);
    let v = clamp((clamped.y / cam.world_size) * fres - 0.5, 0.0, fres - 1.001);
    let x0 = u32(floor(u));
    let y0 = u32(floor(v));
    let fx = u - f32(x0);
    let fy = v - f32(y0);
    let x1 = min(x0 + 1u, cam.field_res - 1u);
    let y1 = min(y0 + 1u, cam.field_res - 1u);
    let res = cam.field_res;

    let f00 = fields[y0 * res + x0];
    let f10 = fields[y0 * res + x1];
    let f01 = fields[y1 * res + x0];
    let f11 = fields[y1 * res + x1];

    return mix(mix(f00, f10, fx), mix(f01, f11, fx), fy);
}

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

@fragment
fn fs_bg(in: BgOut) -> @location(0) vec4<f32> {
    let screen_px = (in.uv - vec2<f32>(0.5, 0.5)) * cam.viewport;
    let world_pos = cam.center + screen_px / cam.zoom;

    let dish_c = dish_center_vec(cam.world_size);
    let rel = world_pos - dish_c;
    let dist_c = length(rel);
    let dish_r = cam.dish_radius;
    let rim_dir = rel / max(dist_c, 0.0001);
    let lamp_angle = cam.brush_pos_rad.w;
    let lamp_dir = vec2<f32>(cos(lamp_angle), sin(lamp_angle));
    let rim_sun = dot(rim_dir, lamp_dir) * 0.5 + 0.5; // 1 on sunlit edge, 0 on shaded edge

    // Dark anodized microscope stage outside the glass dish
    var stage_col = vec3<f32>(0.004, 0.006, 0.010);
    // Subtle dark stage aperture & drop shadow beneath dish
    let outside_d = max(dist_c - dish_r, 0.0);
    let dish_shadow = exp(-outside_d * 0.014) * 0.020;
    let stage_ring = exp(-pow((dist_c - (dish_r + 120.0)) / 3.0, 2.0)) * 0.018;
    stage_col += vec3<f32>(0.06, 0.11, 0.16) * (dish_shadow + stage_ring);

    // Interior fluid & closed chemical fields
    var dish_col = vec3<f32>(0.008, 0.014, 0.024);
    if (dist_c < dish_r + 12.0) {
        let f = sample_field_dish(world_pos);
        let light = clamp(f.x, 0.0, 1.5);
        let minerals = clamp(f.y, 0.0, 4.0);
        let organics = clamp(f.z, 0.0, 4.0);
        let pher = clamp(f.w, 0.0, 2.5);

        // Subtle optical depth caustics inside the illuminated liquid
        let c1 = sin(world_pos.x * 0.022 + cam.time * 0.25 + sin(world_pos.y * 0.018 - cam.time * 0.18));
        let c2 = cos(world_pos.y * 0.024 - cam.time * 0.20 + cos(world_pos.x * 0.017 + cam.time * 0.22));
        let caustic = pow(clamp((c1 * c2) * 0.5 + 0.5, 0.0, 1.0), 2.5);

        if (cam.lens_mode == 0u) {
            let fv = cam.show_fields;
            let sun_tint = vec3<f32>(0.022, 0.068, 0.088) * light * (0.82 + 0.28 * caustic);
            let min_tint = vec3<f32>(0.012, 0.060, 0.082) * (1.0 - exp(-minerals * 0.85));
            let org_tint = vec3<f32>(0.21, 0.145, 0.032) * (1.0 - exp(-organics * 0.85));
            let phr_tint = vec3<f32>(0.03, 0.08, 0.19) * (1.0 - exp(-pher * 1.4));
            dish_col += (sun_tint + min_tint + org_tint + phr_tint) * fv;
        } else if (cam.lens_mode == 1u) {
            // Chemistry Lens: Cyan-teal = Inorganic Minerals (CO2), Warm Gold = Organic Detritus, Dim = Light
            dish_col += vec3<f32>(0.05, 0.14, 0.16) * light;
            dish_col += vec3<f32>(0.06, 0.42, 0.56) * (1.0 - exp(-minerals * 1.1));
            dish_col += vec3<f32>(0.68, 0.44, 0.06) * (1.0 - exp(-organics * 1.1));
            dish_col += vec3<f32>(0.22, 0.16, 0.58) * (1.0 - exp(-pher * 2.0));
        } else if (cam.lens_mode == 2u) {
            dish_col = vec3<f32>(0.007, 0.011, 0.018) + vec3<f32>(0.014, 0.032, 0.042) * light * cam.show_fields;
        } else {
            dish_col = vec3<f32>(0.006, 0.009, 0.022) + vec3<f32>(0.05, 0.038, 0.012) * (1.0 - exp(-organics * 0.8)) * cam.show_fields;
        }

        // Subtle suspended micro-bokeh specks inside fluid
        let tile_size = 44.0;
        let cell_id = floor(world_pos / tile_size);
        let cell_uv = fract(world_pos / tile_size) - 0.5;
        let rnd = hash21(cell_id);
        if (rnd > 0.74) {
            let jitter = vec2<f32>(hash21(cell_id + 17.1), hash21(cell_id + 91.7)) - 0.5;
            let drift = vec2<f32>(sin(cam.time * 0.22 + rnd * 12.0), cos(cam.time * 0.18 + rnd * 9.0)) * 0.05;
            let d = length(cell_uv - jitter * 0.55 + drift);
            let speck = smoothstep(0.14, 0.0, d) * (rnd - 0.74) * 0.10 * (0.35 + 0.65 * light);
            dish_col += vec3<f32>(0.35, 0.65, 0.78) * speck;
        }

        // Subtle microscope coordinate grid only when zoomed in close
        if (cam.zoom > 3.2) {
            let grid_alpha = clamp((cam.zoom - 3.2) * 0.06, 0.0, 0.055);
            let g = abs(fract(world_pos / 64.0) - 0.5);
            let line = smoothstep(0.495, 0.5, max(g.x, g.y));
            dish_col += vec3<f32>(0.24, 0.44, 0.54) * line * grid_alpha;
        }

        // Inner liquid meniscus optical glow hugging the curved glass wall
        let meniscus_d = dish_r - dist_c;
        if (meniscus_d > 0.0 && meniscus_d < 36.0) {
            let men = exp(-meniscus_d * 0.12) * (0.28 + 0.72 * rim_sun);
            dish_col += vec3<f32>(0.16, 0.36, 0.46) * men * 0.35;
        }
    }

    // Smooth anti-aliased transition at inner glass boundary
    let aa = max(1.6 / cam.zoom, 1.2);
    let inside_mask = 1.0 - smoothstep(dish_r - aa, dish_r + aa, dist_c);
    var col = mix(stage_col, dish_col, inside_mask);

    // Photorealistic borosilicate glass Petri dish rim (wall thickness ~26 world units)
    let glass_outer_r = dish_r + 26.0;
    let glass_body = smoothstep(dish_r - aa, dish_r + 3.0, dist_c)
                   * (1.0 - smoothstep(glass_outer_r - 3.0, glass_outer_r + aa, dist_c));
    let inner_bevel = exp(-pow((dist_c - dish_r) / max(3.2, 2.2 / cam.zoom), 2.0));
    let outer_bevel = exp(-pow((dist_c - glass_outer_r) / max(3.6, 2.5 / cam.zoom), 2.0));
    let mid_refract = exp(-pow((dist_c - (dish_r + 12.0)) / 6.0, 2.0));

    // Specular glints where the overhead lamp hits the curved borosilicate glass
    let glint = pow(rim_sun, 3.0) * 0.85 + pow(1.0 - rim_sun, 4.0) * 0.28;
    let glass_tint = vec3<f32>(0.26, 0.48, 0.58);
    let glint_col = vec3<f32>(0.78, 0.94, 1.00);

    col += glass_tint * glass_body * (0.14 + 0.16 * rim_sun);
    col += mix(glass_tint, glint_col, 0.45 + 0.55 * glint) * inner_bevel * (0.42 + 0.55 * glint);
    col += mix(glass_tint, glint_col, 0.35 + 0.55 * glint) * outer_bevel * (0.34 + 0.48 * glint);
    col += vec3<f32>(0.18, 0.34, 0.42) * mid_refract * (0.12 + 0.18 * glint);

    // Interactive pipette ring overlay
    if (cam.brush_active > 0.5) {
        let bd = length(world_pos - cam.brush_pos_rad.xy);
        let ring_w = max(1.6 / cam.zoom, 0.6);
        let ring = exp(-pow((bd - cam.brush_pos_rad.z) / ring_w, 2.0));
        col += vec3<f32>(0.75, 0.92, 1.0) * ring * 0.48;
    }

    // Subtle darkfield eyepiece vignette
    let vig_d = length((in.uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.12, 1.0));
    let vignette = 1.0 - smoothstep(0.52, 0.98, vig_d) * 0.28;
    col *= vignette;

    return vec4<f32>(col, 1.0);
}

// ===================== 2. PROCEDURAL ORGANIC CELL RENDERER =====================

struct CellOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) tint: vec4<f32>,
    @location(2) params0: vec4<f32>, // x=energy_norm, y=eff_motility, z=expr_store, w=bond_count_norm
    @location(3) params1: vec4<f32>, // x=phase, y=speed_norm, z=screen_radius, w=sel_flags
};

@vertex
fn vs_cell(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> CellOut {
    var out: CellOut;
    let c = cells[iid];
    if (c.alive != 1u) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    // Pure Euclidean camera projection (NO wrapping, NO repeating copies!)
    let delta = c.pos - cam.center;
    let screen_center = delta * cam.zoom;
    let screen_r = max(c.radius * cam.zoom, 1.15);

    let margin = screen_r * 3.0 + 10.0;
    if (abs(screen_center.x) > cam.viewport.x * 0.5 + margin ||
        abs(screen_center.y) > cam.viewport.y * 0.5 + margin) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let quad_scale = 2.65;
    let local = corners[vid] * quad_scale;

    let fwd = vec2<f32>(cos(c.angle), sin(c.angle));
    let right = vec2<f32>(-fwd.y, fwd.x);
    let world_off = (fwd * local.x + right * local.y) * max(c.radius, 1.15 / cam.zoom);

    let px = (delta + world_off) * cam.zoom;
    let ndc = vec2<f32>(
        px.x / (cam.viewport.x * 0.5),
        -px.y / (cam.viewport.y * 0.5),
    );

    let g = genomes[iid];
    let bcount = (c.state_flags >> 8u) & 15u;
    let expr = express_phenotype(g, bcount, c.morph.x);
    let cap = cell_energy_capacity(g, expr.w);
    let energy_norm = clamp(c.energy / max(cap, 0.5), 0.0, 1.25);

    var col = c.color_tint.rgb;
    if (cam.lens_mode == 2u) {
        col = normalize(col + vec3<f32>(0.04)) * 1.18;
    } else if (cam.lens_mode == 3u) {
        let e = clamp(energy_norm, 0.0, 1.0);
        let vasc = clamp(c.morph.z * 0.5 + 0.5, 0.0, 1.0);
        col = mix(
            mix(vec3<f32>(0.14, 0.22, 0.72), vec3<f32>(0.10, 0.85, 0.76), smoothstep(0.0, 0.45, e)),
            mix(vec3<f32>(0.98, 0.74, 0.16), vec3<f32>(1.00, 0.96, 0.86), smoothstep(0.75, 1.0, e)),
            smoothstep(0.40, 0.82, e)
        );
        col = mix(col, vec3<f32>(0.95, 0.45, 0.95), abs(vasc - 0.5) * 0.45);
    }

    var sel_flags: f32 = 0.0;
    if (iid == cam.selected_cell) {
        sel_flags = 2.0;
    } else if (cam.selected_organism != INVALID_CELL && c.organism_id == cam.selected_organism) {
        sel_flags = 1.0;
    }

    let phase = f32(iid % 1024u) * 0.0061359 * 6.2831853;
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local = local;
    out.tint = vec4<f32>(col, c.color_tint.a);
    out.params0 = vec4<f32>(energy_norm, c.morph.w, expr.w, clamp(f32(bcount) / 6.0, 0.0, 1.0));
    out.params1 = vec4<f32>(phase, clamp(length(c.vel) / 26.0, 0.0, 1.0), screen_r, sel_flags);
    return out;
}

@fragment
fn fs_cell(in: CellOut) -> @location(0) vec4<f32> {
    let p = in.local;
    let base_col = in.tint.rgb;
    let activity = in.tint.a;
    let energy_norm = in.params0.x;
    let eff_motility = in.params0.y;
    let expr_store = in.params0.z;
    let bond_norm = in.params0.w;
    let phase = in.params1.x;
    let speed_norm = in.params1.y;
    let screen_r = in.params1.z;
    let sel_flags = in.params1.w;

    if (screen_r < 2.3) {
        let r = length(p);
        let core = smoothstep(1.25, 0.15, r);
        let halo = exp(-r * 1.65) * 0.42 * cam.glow_intensity;
        let alpha = clamp(core * 0.88 + halo, 0.0, 1.0);
        if (alpha < 0.01) { discard; }
        var lum = mix(base_col * 0.85, vec3<f32>(0.96, 1.0, 0.98), core * 0.35 * energy_norm);
        if (sel_flags > 0.5) {
            lum = mix(lum, vec3<f32>(1.0, 1.0, 1.0), 0.55);
        }
        return vec4<f32>(lum * (core + halo * 1.1), alpha);
    }

    let stretch = 1.0 + speed_norm * 0.14 * (1.0 - 0.5 * bond_norm);
    let ps = vec2<f32>(p.x / stretch, p.y * sqrt(stretch));

    let r_raw = length(ps);
    let theta = atan2(ps.y, ps.x);
    let t = cam.time;

    let wobble = sin(theta * 3.0 + t * 2.0 + phase) * 0.034
               + cos(theta * 5.0 - t * 1.5 + phase * 1.7) * 0.018;
    let pre_div = smoothstep(0.84, 1.08, energy_norm);
    let pinch = -cos(theta * 2.0) * 0.08 * pre_div;

    let membrane_r = 1.0 + wobble + pinch;
    let d = r_raw / membrane_r;

    let aa = max(1.15 / screen_r, 0.016);
    let inside = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, d);
    let halo = exp(-max(d - 0.88, 0.0) * 2.8) * 0.24 * (0.65 + 0.55 * activity) * cam.glow_intensity;

    var col = vec3<f32>(0.0);
    var alpha = halo;

    if (eff_motility > 0.14 && screen_r > 4.5 && p.x < -0.78 && p.x > -2.55) {
        let tail_t = clamp((-p.x - 0.82) / 1.65, 0.0, 1.0);
        let wave_freq = 7.5 + speed_norm * 6.5;
        let tail_y = sin(tail_t * 7.0 - t * wave_freq + phase) * (0.06 + 0.24 * tail_t) * (0.45 + 0.65 * eff_motility);
        let dist_tail = abs(p.y - tail_y);
        let tail_w = mix(0.115, 0.028, tail_t) + aa * 0.7;
        let tail_mask = smoothstep(tail_w, 0.0, dist_tail) * (1.0 - tail_t * 0.85) * smoothstep(0.14, 0.40, eff_motility);
        col += mix(base_col, vec3<f32>(0.84, 0.98, 1.0), 0.62) * tail_mask * 0.92;
        alpha = max(alpha, tail_mask * 0.78);
    }

    if (inside > 0.001) {
        let fresnel = pow(clamp(d, 0.0, 1.0), 2.5);
        let rim = exp(-pow((1.0 - d) * 9.5, 2.0));
        let wall_ring = exp(-pow((0.84 - d) * 14.0, 2.0)) * smoothstep(0.24, 0.65, expr_store);

        let oblique = clamp(dot(normalize(ps + vec2<f32>(0.0001)), vec2<f32>(-0.55, -0.75)) * 0.5 + 0.5, 0.0, 1.0);
        let cyto_col = base_col * (0.20 + 0.42 * fresnel + 0.16 * oblique);

        let pulse = 0.5 + 0.5 * sin(t * (2.4 + energy_norm * 1.8) + phase);
        let nuc_pos = vec2<f32>(0.14, 0.03 * sin(t + phase));
        let nuc_r = 0.26 + 0.10 * clamp(energy_norm, 0.0, 1.0) + 0.06 * expr_store;
        let nuc_d = length(ps - nuc_pos) / nuc_r;
        let nuc_core = smoothstep(1.0, 0.18, nuc_d);
        let nuc_rim = exp(-pow((1.0 - nuc_d) * 5.2, 2.0));
        let nuc_col = mix(base_col * 0.52, vec3<f32>(0.97, 0.99, 1.0), 0.48 + 0.26 * pulse);

        var org_glow: f32 = 0.0;
        if (screen_r > 5.0) {
            let org_count = select(3, 5, screen_r > 24.0);
            for (var k: i32 = 0; k < org_count; k = k + 1) {
                let fk = f32(k);
                let a = phase * 1.3 + fk * (6.2831853 / f32(org_count)) + t * (0.42 + fk * 0.11);
                let orb_r = 0.45 + 0.15 * sin(t * 0.65 + fk * 2.1 + phase);
                let op = vec2<f32>(cos(a), sin(a)) * orb_r;
                let od = length(ps - op);
                org_glow += smoothstep(0.15, 0.02, od);
            }
            org_glow *= clamp(energy_norm, 0.18, 1.15);
        }

        var inner = cyto_col;
        inner = mix(inner, nuc_col, nuc_core * 0.45 + nuc_rim * 0.36);
        inner += mix(base_col, vec3<f32>(1.0, 0.96, 0.84), 0.62) * org_glow * 0.40;

        let rim_col = mix(base_col * 1.25, vec3<f32>(0.95, 0.99, 1.0), 0.52 + 0.25 * oblique);
        inner += rim_col * (rim * (0.78 + 0.35 * activity) + wall_ring * 0.58);

        let body_alpha = inside * clamp(0.46 + 0.44 * fresnel + 0.25 * nuc_core + 0.35 * rim, 0.0, 0.96);
        col = col + inner * inside;
        alpha = max(alpha, body_alpha);
    }

    col += base_col * halo * 0.85;

    if (sel_flags > 1.5) {
        let sel_r = 1.46 + 0.07 * sin(t * 5.0);
        let sel_w = max(1.7 / screen_r, 0.045);
        let sel_ring = exp(-pow((r_raw - sel_r) / sel_w, 2.0));
        col += vec3<f32>(0.98, 1.0, 1.0) * sel_ring * 0.95;
        alpha = max(alpha, sel_ring * 0.95);
    } else if (sel_flags > 0.5) {
        let sel_r = 1.26;
        let sel_w = max(1.3 / screen_r, 0.038);
        let org_ring = exp(-pow((r_raw - sel_r) / sel_w, 2.0));
        col += vec3<f32>(0.62, 0.94, 1.0) * org_ring * 0.55;
        alpha = max(alpha, org_ring * 0.55);
    }

    if (alpha < 0.008) {
        discard;
    }
    return vec4<f32>(col, clamp(alpha, 0.0, 1.0));
}

// ===================== 3. INTERNAL VASCULAR BRIDGES & ATP PULSES =====================

struct BondOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) col_a: vec3<f32>,
    @location(2) col_b: vec3<f32>,
    @location(3) bdata: vec4<f32>,
};

@vertex
fn vs_bond(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> BondOut {
    var out: BondOut;
    if (cam.show_bonds < 0.05) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    let cell_i = iid / MAX_BONDS;
    let slot = iid % MAX_BONDS;
    let bl = bonds[cell_i];
    if (slot >= bl.count) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }
    let cell_j = bl.peers[slot];
    if (cell_j == INVALID_CELL || cell_i >= cell_j) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    let ci = cells[cell_i];
    let cj = cells[cell_j];
    if (ci.alive != 1u || cj.alive != 1u || ci.organism_id != cj.organism_id) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    let bond_vec = cj.pos - ci.pos;
    let dist = length(bond_vec);
    if (dist < 0.05 || dist > (ci.radius + cj.radius) * 2.6) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    let mid_world = ci.pos + bond_vec * 0.5;
    let mid_delta = mid_world - cam.center;
    let screen_mid = mid_delta * cam.zoom;
    let half_len = dist * 0.5 + max(ci.radius, cj.radius) * 0.35;
    let half_w = max(min(ci.radius, cj.radius) * 1.15, 2.4 / cam.zoom);

    let margin = (half_len + half_w) * cam.zoom + 8.0;
    if (abs(screen_mid.x) > cam.viewport.x * 0.5 + margin ||
        abs(screen_mid.y) > cam.viewport.y * 0.5 + margin) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let uv = corners[vid];
    let axis = bond_vec / dist;
    let perp = vec2<f32>(-axis.y, axis.x);
    let world_off = axis * (uv.x * half_len) + perp * (uv.y * half_w);
    let px = (mid_delta + world_off) * cam.zoom;
    let ndc = vec2<f32>(
        px.x / (cam.viewport.x * 0.5),
        -px.y / (cam.viewport.y * 0.5),
    );

    let flow = clamp((cj.energy / max(cj.radius, 1.5) - ci.energy / max(ci.radius, 1.5)) * 2.2, -1.0, 1.0);
    let org_hl = select(0.0, 1.0, cam.selected_organism != INVALID_CELL && ci.organism_id == cam.selected_organism);
    let phase = f32((cell_i ^ cell_j) % 1024u) * 0.0061359 * 6.2831853;

    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.uv = uv;
    out.col_a = ci.color_tint.rgb;
    out.col_b = cj.color_tint.rgb;
    out.bdata = vec4<f32>(flow, half_w * cam.zoom, org_hl, phase);
    return out;
}

@fragment
fn fs_bond(in: BondOut) -> @location(0) vec4<f32> {
    let x = in.uv.x;
    let y = in.uv.y;
    let flow = in.bdata.x;
    let screen_w = in.bdata.y;
    let org_hl = in.bdata.z;
    let phase = in.bdata.w;

    let base_col = mix(in.col_a, in.col_b, x * 0.5 + 0.5);
    let pinch = 0.58 + 0.42 * x * x;
    let ey = y / pinch;
    let end_fade = 1.0 - smoothstep(0.68, 1.0, abs(x));

    let sheath = exp(-ey * ey * 5.2) * end_fade * 0.14;
    let core_fiber = exp(-pow(ey * 8.5, 2.0)) * end_fade * 0.42;
    let twin_strands = (exp(-pow((abs(ey) - 0.30) * 12.0, 2.0))) * end_fade * 0.18 * smoothstep(3.0, 9.0, screen_w);

    let flow_speed = select(-3.0, 3.0, flow >= 0.0) * (0.45 + 0.95 * abs(flow));
    let wave_pos = fract(x * 0.75 + cam.time * flow_speed * 0.35 + phase);
    let pulse = pow(sin(wave_pos * 3.14159265), 8.0) * exp(-ey * ey * 14.0) * end_fade * (0.40 + 0.95 * abs(flow));

    var col = base_col * (sheath + core_fiber + twin_strands);
    let pulse_col = mix(base_col, vec3<f32>(1.0, 0.97, 0.78), 0.80);
    col += pulse_col * pulse * 1.15;

    if (org_hl > 0.5) {
        col += vec3<f32>(0.80, 0.96, 1.0) * (core_fiber * 0.65 + sheath * 0.35);
    }

    let alpha = clamp((sheath + core_fiber * 0.62 + twin_strands * 0.45 + pulse * 0.80) * cam.show_bonds, 0.0, 0.82);
    if (alpha < 0.01) { discard; }
    return vec4<f32>(col * cam.glow_intensity, alpha);
}
