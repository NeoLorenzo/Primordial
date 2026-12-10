// Hyper-realistic darkfield / fluorescence microscope renderer (fluid fields + procedural organic cells).

struct CameraUniforms {
    center: vec2<f32>,
    viewport: vec2<f32>,
    zoom: f32,
    world_size: f32,
    time: f32,
    lens_mode: u32,
    field_res: u32,
    selected_cell: u32,
    show_fields: f32,
    glow_intensity: f32,
    brush_pos_rad: vec3<f32>,
    brush_active: f32,
};

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var<storage, read> fields: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> cells: array<CellState>;
@group(0) @binding(3) var<storage, read> genomes: array<Genome>;

// ===================== BACKGROUND FLUID & OPTICAL FIELDS =====================

struct BgOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bg(@builtin(vertex_index) vid: u32) -> BgOut {
    // Fullscreen triangle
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

fn sample_field_render(world_pos: vec2<f32>) -> vec4<f32> {
    let wp = wrap_pos(world_pos, cam.world_size);
    let fres = f32(cam.field_res);
    let u = (wp.x / cam.world_size) * fres - 0.5;
    let v = (wp.y / cam.world_size) * fres - 0.5;
    let x0 = i32(floor(u));
    let y0 = i32(floor(v));
    let fx = u - f32(x0);
    let fy = v - f32(y0);

    let res = i32(cam.field_res);
    let ix0 = ((x0 % res) + res) % res;
    let iy0 = ((y0 % res) + res) % res;
    let ix1 = (ix0 + 1) % res;
    let iy1 = (iy0 + 1) % res;

    let f00 = fields[u32(iy0 * res + ix0)];
    let f10 = fields[u32(iy0 * res + ix1)];
    let f01 = fields[u32(iy1 * res + ix0)];
    let f11 = fields[u32(iy1 * res + ix1)];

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
    let f = sample_field_render(world_pos);

    let light = clamp(f.x, 0.0, 1.5);
    let nutr = clamp(f.y, 0.0, 4.0);
    let pher = clamp(f.z, 0.0, 2.5);
    let toxn = clamp(f.w, 0.0, 2.5);

    // Subtle animated optical caustics inside sunlight pools
    let wp = wrap_pos(world_pos, cam.world_size);
    let c1 = sin(wp.x * 0.025 + cam.time * 0.35 + sin(wp.y * 0.021 - cam.time * 0.25));
    let c2 = cos(wp.y * 0.029 - cam.time * 0.28 + cos(wp.x * 0.019 + cam.time * 0.31));
    let caustic = pow(clamp((c1 * c2) * 0.5 + 0.5, 0.0, 1.0), 2.4);

    // Deep darkfield microscope slide base
    var col = vec3<f32>(0.009, 0.017, 0.029);

    if (cam.lens_mode == 0u) {
        // Microscope Realistic: subtle optical lighting & translucent nutrient clouds
        let field_vis = cam.show_fields;
        let sun_tint = vec3<f32>(0.026, 0.088, 0.105) * light * (0.78 + 0.38 * caustic);
        let nutr_tint = vec3<f32>(0.18, 0.135, 0.035) * (1.0 - exp(-nutr * 0.65));
        let pher_tint = vec3<f32>(0.03, 0.10, 0.22) * (1.0 - exp(-pher * 1.4));
        let toxn_tint = vec3<f32>(0.16, 0.03, 0.16) * (1.0 - exp(-toxn * 1.1));
        col += (sun_tint + nutr_tint + pher_tint + toxn_tint) * field_vis;
    } else if (cam.lens_mode == 1u) {
        // Chemical Soup lens: high-contrast field readout
        col += vec3<f32>(0.04, 0.22, 0.24) * light;
        col += vec3<f32>(0.55, 0.38, 0.06) * (1.0 - exp(-nutr * 0.9));
        col += vec3<f32>(0.08, 0.34, 0.72) * (1.0 - exp(-pher * 2.0));
        col += vec3<f32>(0.52, 0.08, 0.42) * (1.0 - exp(-toxn * 1.6));
    } else if (cam.lens_mode == 2u) {
        // Niche/Diet lens: quiet dark backdrop with faint light contours
        col = vec3<f32>(0.008, 0.012, 0.020) + vec3<f32>(0.014, 0.035, 0.042) * light * cam.show_fields;
    } else {
        // Energy Heatmap lens
        col = vec3<f32>(0.007, 0.010, 0.024) + vec3<f32>(0.05, 0.04, 0.01) * (1.0 - exp(-nutr * 0.6)) * cam.show_fields;
    }

    // Subtle out-of-focus suspended fluid micro-bokeh (gives physical depth when panning)
    let tile_size = 44.0;
    let cell_id = floor(wp / tile_size);
    let cell_uv = fract(wp / tile_size) - 0.5;
    let rnd = hash21(cell_id);
    if (rnd > 0.72) {
        let jitter = vec2<f32>(hash21(cell_id + 17.1), hash21(cell_id + 91.7)) - 0.5;
        let drift = vec2<f32>(sin(cam.time * 0.25 + rnd * 12.0), cos(cam.time * 0.2 + rnd * 9.0)) * 0.06;
        let d = length(cell_uv - jitter * 0.55 + drift);
        let speck = smoothstep(0.14, 0.0, d) * (rnd - 0.72) * 0.12 * (0.4 + 0.6 * light);
        col += vec3<f32>(0.35, 0.65, 0.78) * speck;
    }

    // Subtle microscope reticle grid when zoomed in close
    if (cam.zoom > 3.0) {
        let grid_alpha = clamp((cam.zoom - 3.0) * 0.08, 0.0, 0.07);
        let g = abs(fract(wp / 64.0) - 0.5);
        let line = smoothstep(0.495, 0.5, max(g.x, g.y));
        col += vec3<f32>(0.25, 0.45, 0.55) * line * grid_alpha;
    }

    // Interactive brush ring overlay
    if (cam.brush_active > 0.5) {
        let bd = length(wrap_delta(world_pos - cam.brush_pos_rad.xy, cam.world_size));
        let ring_w = max(1.6 / cam.zoom, 0.6);
        let ring = exp(-pow((bd - cam.brush_pos_rad.z) / ring_w, 2.0));
        col += vec3<f32>(0.75, 0.92, 1.0) * ring * 0.45;
    }

    // Optical darkfield eyepiece vignette
    let vig_d = length((in.uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.15, 1.0));
    let vignette = 1.0 - smoothstep(0.45, 0.92, vig_d) * 0.36;
    col *= vignette;

    return vec4<f32>(col, 1.0);
}

// ===================== PROCEDURAL ORGANIC CELL RENDERER =====================

struct CellOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,          // cell-frame coords (x = forward, y = right), radius = 1.0
    @location(1) tint: vec4<f32>,           // rgb = color, a = activity
    @location(2) params0: vec4<f32>,        // x = energy_norm, y = motility, z = armor, w = pred
    @location(3) params1: vec4<f32>,        // x = phase, y = speed_norm, z = screen_radius, w = flags/selected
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

    // Toroidal camera-relative delta so cells wrap seamlessly across screen
    let delta = wrap_delta(c.pos - cam.center, cam.world_size);
    let screen_center = delta * cam.zoom;
    let screen_r = max(c.radius * cam.zoom, 1.15);

    // Quick frustum cull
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

    // Align quad with cell heading so local.x points forward and -local.x points to flagellum tail
    let fwd = vec2<f32>(cos(c.angle), sin(c.angle));
    let right = vec2<f32>(-fwd.y, fwd.x);
    let world_off = (fwd * local.x + right * local.y) * max(c.radius, 1.15 / cam.zoom);

    let px = (delta + world_off) * cam.zoom;
    let ndc = vec2<f32>(
        px.x / (cam.viewport.x * 0.5),
        -px.y / (cam.viewport.y * 0.5),
    );

    let g = genomes[iid];
    let split_e = mix(1.35, 2.75, clamp(g.traits1.y, 0.0, 1.0));
    let energy_norm = clamp(c.energy / split_e, 0.0, 1.25);

    // Lens-specific coloring
    var col = c.color_tint.rgb;
    if (cam.lens_mode == 2u) {
        // Niche/Diet high-saturation readout
        col = normalize(col + vec3<f32>(0.04)) * 1.15;
    } else if (cam.lens_mode == 3u) {
        // Energy heatmap (deep indigo -> cyan -> amber -> white-hot)
        let e = clamp(energy_norm, 0.0, 1.0);
        col = mix(
            mix(vec3<f32>(0.14, 0.22, 0.72), vec3<f32>(0.10, 0.85, 0.76), smoothstep(0.0, 0.45, e)),
            mix(vec3<f32>(0.98, 0.74, 0.16), vec3<f32>(1.00, 0.96, 0.86), smoothstep(0.75, 1.0, e)),
            smoothstep(0.40, 0.82, e)
        );
    }

    let is_sel = select(0.0, 1.0, iid == cam.selected_cell);
    let phase = f32(iid % 1024u) * 0.0061359 * 6.2831853;

    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local = local;
    out.tint = vec4<f32>(col, c.color_tint.a);
    out.params0 = vec4<f32>(energy_norm, g.traits1.x, g.traits0.w, g.traits0.z);
    out.params1 = vec4<f32>(phase, clamp(length(c.vel) / 28.0, 0.0, 1.0), screen_r, is_sel);
    return out;
}

@fragment
fn fs_cell(in: CellOut) -> @location(0) vec4<f32> {
    let p = in.local;
    let base_col = in.tint.rgb;
    let activity = in.tint.a;
    let energy_norm = in.params0.x;
    let motility = in.params0.y;
    let armor = in.params0.z;
    let pred = in.params0.w;
    let phase = in.params1.x;
    let speed_norm = in.params1.y;
    let screen_r = in.params1.z;
    let is_selected = in.params1.w;

    // Macro zoom fast path (crisp anti-aliased glowing microbe dots with zero aliasing)
    if (screen_r < 2.3) {
        let r = length(p);
        let core = smoothstep(1.25, 0.15, r);
        let halo = exp(-r * 1.65) * 0.42 * cam.glow_intensity;
        let alpha = clamp(core * 0.88 + halo, 0.0, 1.0);
        if (alpha < 0.01) { discard; }
        let lum = mix(base_col * 0.85, vec3<f32>(0.96, 1.0, 0.98), core * 0.35 * energy_norm);
        return vec4<f32>(lum * (core + halo * 1.1), alpha);
    }

    // Swimming squash-and-stretch along heading axis
    let stretch = 1.0 + speed_norm * 0.16;
    let ps = vec2<f32>(p.x / stretch, p.y * sqrt(stretch));

    let r_raw = length(ps);
    let theta = atan2(ps.y, ps.x);
    let t = cam.time;

    // Subtle organic membrane wobble + pre-mitosis cleavage pinch!
    let wobble = sin(theta * 3.0 + t * 2.1 + phase) * 0.036
               + cos(theta * 5.0 - t * 1.6 + phase * 1.7) * 0.020;
    let pre_div = smoothstep(0.82, 1.05, energy_norm);
    let pinch = -cos(theta * 2.0) * 0.085 * pre_div;
    // Slight predatory front-tip extension
    let pred_beak = max(cos(theta), 0.0) * pred * 0.10;

    let membrane_r = 1.0 + wobble + pinch + pred_beak;
    let d = r_raw / membrane_r; // < 1.0 inside cell

    let aa = max(1.15 / screen_r, 0.018);
    let inside = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, d);

    // Soft outer darkfield scatter halo
    let halo = exp(-max(d - 0.88, 0.0) * 2.9) * 0.24 * (0.65 + 0.55 * activity) * cam.glow_intensity;

    var col = vec3<f32>(0.0);
    var alpha = halo;

    // 1. Undulating flagellum tail behind motile cells (local.x < -0.82)
    if (motility > 0.16 && screen_r > 4.5 && p.x < -0.78 && p.x > -2.55) {
        let tail_t = clamp((-p.x - 0.82) / 1.65, 0.0, 1.0);
        let wave_freq = 7.5 + speed_norm * 6.5;
        let tail_y = sin(tail_t * 7.0 - t * wave_freq + phase) * (0.06 + 0.24 * tail_t) * (0.45 + 0.65 * motility);
        let dist_tail = abs(p.y - tail_y);
        let tail_w = mix(0.115, 0.028, tail_t) + aa * 0.7;
        let tail_mask = smoothstep(tail_w, 0.0, dist_tail) * (1.0 - tail_t * 0.85) * smoothstep(0.16, 0.42, motility);
        col += mix(base_col, vec3<f32>(0.84, 0.98, 1.0), 0.62) * tail_mask * 0.92;
        alpha = max(alpha, tail_mask * 0.78);
    }

    if (inside > 0.001) {
        // Translucent darkfield cytoplasm (deeper center, brighter edges = real microscope optics!)
        let fresnel = pow(clamp(d, 0.0, 1.0), 2.6);
        let rim = exp(-pow((1.0 - d) * 9.5, 2.0));
        // Double-walled refractive shell for armored cells
        let armor_ring = exp(-pow((0.83 - d) * 14.0, 2.0)) * smoothstep(0.22, 0.65, armor);

        // Oblique darkfield condenser specular sheen
        let oblique = clamp(dot(normalize(ps + vec2<f32>(0.0001)), vec2<f32>(-0.55, -0.75)) * 0.5 + 0.5, 0.0, 1.0);
        let cyto_col = base_col * (0.20 + 0.42 * fresnel + 0.16 * oblique);

        // Internal Nucleus (slightly forward of center, pulsing gently with energy)
        let pulse = 0.5 + 0.5 * sin(t * (2.6 + energy_norm * 2.0) + phase);
        let nuc_pos = vec2<f32>(0.16, 0.03 * sin(t + phase));
        let nuc_r = 0.28 + 0.08 * clamp(energy_norm, 0.0, 1.0);
        let nuc_d = length(ps - nuc_pos) / nuc_r;
        let nuc_core = smoothstep(1.0, 0.15, nuc_d);
        let nuc_rim = exp(-pow((1.0 - nuc_d) * 5.0, 2.0));
        let nuc_col = mix(base_col * 0.55, vec3<f32>(0.96, 0.99, 1.0), 0.45 + 0.25 * pulse);

        // Orbiting mitochondria / energy vacuoles
        var org_glow: f32 = 0.0;
        if (screen_r > 5.0) {
            for (var k: i32 = 0; k < 3; k = k + 1) {
                let a = phase * 1.3 + f32(k) * 2.094395 + t * (0.45 + f32(k) * 0.15);
                let orb_r = 0.44 + 0.14 * sin(t * 0.7 + f32(k) * 2.1 + phase);
                let op = vec2<f32>(cos(a), sin(a)) * orb_r;
                let od = length(ps - op);
                org_glow += smoothstep(0.16, 0.02, od);
            }
            org_glow *= clamp(energy_norm, 0.15, 1.15);
        }

        // Compose interior
        var inner = cyto_col;
        inner = mix(inner, nuc_col, nuc_core * 0.46 + nuc_rim * 0.34);
        inner += mix(base_col, vec3<f32>(1.0, 0.96, 0.85), 0.6) * org_glow * 0.42;

        // Luminous glass-like membrane rim
        let rim_col = mix(base_col * 1.25, vec3<f32>(0.95, 0.99, 1.0), 0.52 + 0.25 * oblique);
        inner += rim_col * (rim * (0.78 + 0.35 * activity) + armor_ring * 0.55);

        // Predator front-tip shimmer
        if (pred > 0.25) {
            let front = pow(max(cos(theta), 0.0), 6.0) * rim;
            inner += vec3<f32>(1.0, 0.32, 0.55) * front * pred * 0.85;
        }

        let body_alpha = inside * clamp(0.46 + 0.44 * fresnel + 0.25 * nuc_core + 0.35 * rim, 0.0, 0.96);
        col = col + inner * inside;
        alpha = max(alpha, body_alpha);
    }

    // Add soft halo color outside the membrane
    col += base_col * halo * 0.85;

    // Inspected cell reticle
    if (is_selected > 0.5) {
        let sel_r = 1.48 + 0.08 * sin(t * 5.0);
        let sel_w = max(1.6 / screen_r, 0.045);
        let sel_ring = exp(-pow((r_raw - sel_r) / sel_w, 2.0));
        col += vec3<f32>(0.95, 0.98, 1.0) * sel_ring * 0.95;
        alpha = max(alpha, sel_ring * 0.95);
    }

    if (alpha < 0.008) {
        discard;
    }
    return vec4<f32>(col, clamp(alpha, 0.0, 1.0));
}
