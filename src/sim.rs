use crate::types::*;
use bytemuck::Zeroable;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use wgpu::util::DeviceExt;

const MAX_BATCH_STEPS: u32 = 64;

pub struct Simulation {
    pub params: SimParams,
    params_stride: u32,
    params_buf: wgpu::Buffer,

    // Double-buffered cells & fields
    cells_a: wgpu::Buffer,
    cells_b: wgpu::Buffer,
    genomes: wgpu::Buffer,
    fields_a: wgpu::Buffer,
    fields_b: wgpu::Buffer,
    field_delta: wgpu::Buffer,

    // Spatial hash grid buffers (kept alive via bind groups)
    _grid_counts: wgpu::Buffer,
    _grid_offsets: wgpu::Buffer,
    _grid_block_sums: wgpu::Buffer,
    _grid_cursors: wgpu::Buffer,
    _sorted_indices: wgpu::Buffer,

    // Lock-free allocator & stats
    free_list: wgpu::Buffer,
    free_top: wgpu::Buffer,
    stats_buf: wgpu::Buffer,
    stats_staging: wgpu::Buffer,

    // Pipelines
    p_grid_clear: wgpu::ComputePipeline,
    p_grid_count: wgpu::ComputePipeline,
    p_scan_blocks: wgpu::ComputePipeline,
    p_scan_block_sums: wgpu::ComputePipeline,
    p_scan_add_offsets: wgpu::ComputePipeline,
    p_grid_scatter: wgpu::ComputePipeline,
    p_sim_step: wgpu::ComputePipeline,
    p_reclaim_dead: wgpu::ComputePipeline,
    p_spawn_mitosis: wgpu::ComputePipeline,
    p_clamp_free_top: wgpu::ComputePipeline,
    p_field_step: wgpu::ComputePipeline,
    p_stats_clear: wgpu::ComputePipeline,
    p_stats_clear_events: wgpu::ComputePipeline,
    p_stats_reduce_cells: wgpu::ComputePipeline,
    p_stats_reduce_fields: wgpu::ComputePipeline,

    // Ping-pong bind groups: index 0 reads A -> writes B, index 1 reads B -> writes A
    bg_grid: [wgpu::BindGroup; 2],
    bg_sim: [wgpu::BindGroup; 2],
    bg_lifecycle: [wgpu::BindGroup; 2], // operates on cells_out (B when ping=0, A when ping=1)
    bg_field: [wgpu::BindGroup; 2],
    bg_stats: [wgpu::BindGroup; 2],

    pub ping: usize, // 0 => active state is in *_a, 1 => active state is in *_b
    pub initial_count: u32,
}

impl Simulation {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, initial_count: u32, seed: u64) -> Self {
        let initial_count = initial_count.min(MAX_CELLS - 1024);
        let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
        let params_size = std::mem::size_of::<SimParams>() as u32;
        let params_stride = ((params_size + align - 1) / align) * align;

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sim_params_ring"),
            size: (params_stride * MAX_BATCH_STEPS) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (init_cells, init_genomes, init_free_list, init_free_top) =
            Self::generate_primordial_soup(initial_count, seed);
        let init_fields = Self::generate_initial_fields();

        let cells_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cells_a"),
            contents: bytemuck::cast_slice(&init_cells),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let cells_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cells_b"),
            contents: bytemuck::cast_slice(&init_cells),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let genomes = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("genomes"),
            contents: bytemuck::cast_slice(&init_genomes),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let fields_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fields_a"),
            contents: bytemuck::cast_slice(&init_fields),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let fields_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fields_b"),
            contents: bytemuck::cast_slice(&init_fields),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let field_delta = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("field_delta"),
            size: (FIELD_CELLS as u64) * 4 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let grid_counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grid_counts"),
            size: (GRID_CELLS as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let grid_offsets = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grid_offsets"),
            size: (GRID_CELLS as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let grid_block_sums = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grid_block_sums"),
            size: (GRID_BLOCKS as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let grid_cursors = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grid_cursors"),
            size: (GRID_CELLS as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let sorted_indices = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sorted_indices"),
            size: (MAX_CELLS as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let free_list = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("free_list"),
            contents: bytemuck::cast_slice(&init_free_list),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let free_top = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("free_top"),
            contents: bytemuck::bytes_of(&init_free_top),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let zero_stats = StatsGpu::default();
        let stats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stats_buf"),
            contents: bytemuck::bytes_of(&zero_stats),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let stats_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats_staging"),
            size: std::mem::size_of::<StatsGpu>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Compile WGSL compute shaders with shared common header
        let common = include_str!("shaders/common.wgsl");
        let grid_src = format!("{common}\n{}", include_str!("shaders/grid.wgsl"));
        let sim_src = format!("{common}\n{}", include_str!("shaders/sim_step.wgsl"));
        let life_src = format!("{common}\n{}", include_str!("shaders/lifecycle.wgsl"));
        let field_src = format!("{common}\n{}", include_str!("shaders/field_step.wgsl"));
        let stats_src = format!("{common}\n{}", include_str!("shaders/stats.wgsl"));

        let sm_grid = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("grid_shader"),
            source: wgpu::ShaderSource::Wgsl(grid_src.into()),
        });
        let sm_sim = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sim_step_shader"),
            source: wgpu::ShaderSource::Wgsl(sim_src.into()),
        });
        let sm_life = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lifecycle_shader"),
            source: wgpu::ShaderSource::Wgsl(life_src.into()),
        });
        let sm_field = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("field_step_shader"),
            source: wgpu::ShaderSource::Wgsl(field_src.into()),
        });
        let sm_stats = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stats_shader"),
            source: wgpu::ShaderSource::Wgsl(stats_src.into()),
        });

        let dyn_uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(params_size as u64),
            },
            count: None,
        };
        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        // --- Layouts ---
        let bgl_grid = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_grid"),
            entries: &[
                dyn_uniform(0),
                storage_ro(1),
                storage_rw(2),
                storage_rw(3),
                storage_rw(4),
                storage_rw(5),
                storage_rw(6),
            ],
        });
        let bgl_sim = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_sim"),
            entries: &[
                dyn_uniform(0),
                storage_ro(1),
                storage_rw(2),
                storage_ro(3),
                storage_ro(4),
                storage_rw(5),
                storage_ro(6),
                storage_ro(7),
                storage_ro(8),
            ],
        });
        let bgl_life = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_life"),
            entries: &[
                dyn_uniform(0),
                storage_rw(1),
                storage_rw(2),
                storage_rw(3),
                storage_rw(4),
                storage_rw(5),
            ],
        });
        let bgl_field = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_field"),
            entries: &[
                dyn_uniform(0),
                storage_ro(1),
                storage_rw(2),
                storage_rw(3),
            ],
        });
        let bgl_stats = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_stats"),
            entries: &[
                dyn_uniform(0),
                storage_ro(1),
                storage_ro(2),
                storage_ro(3),
                storage_rw(4),
            ],
        });

        let make_pipe = |label: &str,
                         bgl: &wgpu::BindGroupLayout,
                         module: &wgpu::ShaderModule,
                         entry: &str| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[bgl],
                push_constant_ranges: &[],
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let p_grid_clear = make_pipe("grid_clear", &bgl_grid, &sm_grid, "grid_clear");
        let p_grid_count = make_pipe("grid_count", &bgl_grid, &sm_grid, "grid_count");
        let p_scan_blocks = make_pipe("scan_blocks", &bgl_grid, &sm_grid, "scan_blocks");
        let p_scan_block_sums =
            make_pipe("scan_block_sums", &bgl_grid, &sm_grid, "scan_block_sums");
        let p_scan_add_offsets =
            make_pipe("scan_add_offsets", &bgl_grid, &sm_grid, "scan_add_offsets");
        let p_grid_scatter = make_pipe("grid_scatter", &bgl_grid, &sm_grid, "grid_scatter");

        let p_sim_step = make_pipe("sim_step", &bgl_sim, &sm_sim, "sim_step");

        let p_reclaim_dead = make_pipe("reclaim_dead", &bgl_life, &sm_life, "reclaim_dead");
        let p_spawn_mitosis = make_pipe("spawn_mitosis", &bgl_life, &sm_life, "spawn_mitosis");
        let p_clamp_free_top = make_pipe("clamp_free_top", &bgl_life, &sm_life, "clamp_free_top");

        let p_field_step = make_pipe("field_step", &bgl_field, &sm_field, "field_step");

        let p_stats_clear = make_pipe("stats_clear", &bgl_stats, &sm_stats, "stats_clear");
        let p_stats_clear_events = make_pipe(
            "stats_clear_events",
            &bgl_stats,
            &sm_stats,
            "stats_clear_events",
        );
        let p_stats_reduce_cells = make_pipe(
            "stats_reduce_cells",
            &bgl_stats,
            &sm_stats,
            "stats_reduce_cells",
        );
        let p_stats_reduce_fields = make_pipe(
            "stats_reduce_fields",
            &bgl_stats,
            &sm_stats,
            "stats_reduce_fields",
        );

        let params_binding = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &params_buf,
            offset: 0,
            size: wgpu::BufferSize::new(params_size as u64),
        });

        let make_bg_grid = |cells_in: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_grid"),
                layout: &bgl_grid,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_binding.clone(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cells_in.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: grid_counts.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: grid_offsets.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: grid_block_sums.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: grid_cursors.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: sorted_indices.as_entire_binding(),
                    },
                ],
            })
        };

        let make_bg_sim =
            |cells_in: &wgpu::Buffer, cells_out: &wgpu::Buffer, fields_in: &wgpu::Buffer| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_sim"),
                    layout: &bgl_sim,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params_binding.clone(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: cells_in.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: cells_out.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: genomes.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: fields_in.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: field_delta.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: grid_offsets.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: grid_counts.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: sorted_indices.as_entire_binding(),
                        },
                    ],
                })
            };

        let make_bg_life = |cells_out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_life"),
                layout: &bgl_life,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_binding.clone(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cells_out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: genomes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: free_list.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: free_top.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: stats_buf.as_entire_binding(),
                    },
                ],
            })
        };

        let make_bg_field = |fields_in: &wgpu::Buffer, fields_out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_field"),
                layout: &bgl_field,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_binding.clone(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: fields_in.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: fields_out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: field_delta.as_entire_binding(),
                    },
                ],
            })
        };

        let make_bg_stats = |cells: &wgpu::Buffer, fields: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_stats"),
                layout: &bgl_stats,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_binding.clone(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cells.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: genomes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: fields.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: stats_buf.as_entire_binding(),
                    },
                ],
            })
        };

        let bg_grid = [make_bg_grid(&cells_a), make_bg_grid(&cells_b)];
        let bg_sim = [
            make_bg_sim(&cells_a, &cells_b, &fields_a),
            make_bg_sim(&cells_b, &cells_a, &fields_b),
        ];
        // Note: lifecycle runs on cells_out of the current step!
        let bg_lifecycle = [make_bg_life(&cells_b), make_bg_life(&cells_a)];
        let bg_field = [
            make_bg_field(&fields_a, &fields_b),
            make_bg_field(&fields_b, &fields_a),
        ];
        let bg_stats = [
            make_bg_stats(&cells_a, &fields_a),
            make_bg_stats(&cells_b, &fields_b),
        ];

        let sim = Self {
            params: SimParams::default(),
            params_stride,
            params_buf,
            cells_a,
            cells_b,
            genomes,
            fields_a,
            fields_b,
            field_delta,
            _grid_counts: grid_counts,
            _grid_offsets: grid_offsets,
            _grid_block_sums: grid_block_sums,
            _grid_cursors: grid_cursors,
            _sorted_indices: sorted_indices,
            free_list,
            free_top,
            stats_buf,
            stats_staging,
            p_grid_clear,
            p_grid_count,
            p_scan_blocks,
            p_scan_block_sums,
            p_scan_add_offsets,
            p_grid_scatter,
            p_sim_step,
            p_reclaim_dead,
            p_spawn_mitosis,
            p_clamp_free_top,
            p_field_step,
            p_stats_clear,
            p_stats_clear_events,
            p_stats_reduce_cells,
            p_stats_reduce_fields,
            bg_grid,
            bg_sim,
            bg_lifecycle,
            bg_field,
            bg_stats,
            ping: 0,
            initial_count,
        };

        // Upload initial params slot 0
        queue.write_buffer(&sim.params_buf, 0, bytemuck::bytes_of(&sim.params));
        sim
    }

    pub fn active_cells_buffer(&self) -> &wgpu::Buffer {
        if self.ping == 0 {
            &self.cells_a
        } else {
            &self.cells_b
        }
    }

    pub fn cells_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.cells_a, &self.cells_b)
    }

    pub fn fields_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.fields_a, &self.fields_b)
    }

    pub fn genomes_buffer(&self) -> &wgpu::Buffer {
        &self.genomes
    }

    /// Re-seed the entire petri dish with a fresh primordial soup.
    pub fn reset(&mut self, queue: &wgpu::Queue, count: u32, seed: u64) {
        let count = count.min(MAX_CELLS - 1024);
        self.initial_count = count;
        let (init_cells, init_genomes, init_free_list, init_free_top) =
            Self::generate_primordial_soup(count, seed);
        let init_fields = Self::generate_initial_fields();

        queue.write_buffer(&self.cells_a, 0, bytemuck::cast_slice(&init_cells));
        queue.write_buffer(&self.cells_b, 0, bytemuck::cast_slice(&init_cells));
        queue.write_buffer(&self.genomes, 0, bytemuck::cast_slice(&init_genomes));
        queue.write_buffer(&self.fields_a, 0, bytemuck::cast_slice(&init_fields));
        queue.write_buffer(&self.fields_b, 0, bytemuck::cast_slice(&init_fields));
        queue.write_buffer(&self.free_list, 0, bytemuck::cast_slice(&init_free_list));
        queue.write_buffer(&self.free_top, 0, bytemuck::bytes_of(&init_free_top));
        let zeros = vec![0i32; (FIELD_CELLS as usize) * 4];
        queue.write_buffer(&self.field_delta, 0, bytemuck::cast_slice(&zeros));
        let zero_stats = StatsGpu::default();
        queue.write_buffer(&self.stats_buf, 0, bytemuck::bytes_of(&zero_stats));

        self.ping = 0;
        self.params.tick = 0;
        self.params.time = 0.0;
        self.params.selected_cell = u32::MAX;
    }

    /// Run `steps` GPU simulation ticks in a single command encoder submission.
    pub fn step_batch(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mut steps: u32) {
        if steps == 0 {
            return;
        }
        while steps > 0 {
            let chunk = steps.min(MAX_BATCH_STEPS);
            steps -= chunk;

            // Pack `chunk` SimParams into our aligned dynamic uniform ring buffer
            let mut ring_bytes = vec![0u8; (self.params_stride * chunk) as usize];
            for i in 0..chunk {
                self.params.tick = self.params.tick.wrapping_add(1);
                self.params.time += self.params.dt;
                let off = (i * self.params_stride) as usize;
                let bytes = bytemuck::bytes_of(&self.params);
                ring_bytes[off..off + bytes.len()].copy_from_slice(bytes);
            }
            queue.write_buffer(&self.params_buf, 0, &ring_bytes);

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sim_batch_encoder"),
            });

            let cell_wg = (MAX_CELLS + 255) / 256;
            let grid_wg = (GRID_CELLS + 255) / 256;
            let field_wg = (FIELD_RES + 15) / 16;

            for i in 0..chunk {
                let dyn_off = i * self.params_stride;
                let p = self.ping;

                // 1. Spatial hash grid build
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("grid_build"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, &self.bg_grid[p], &[dyn_off]);

                    pass.set_pipeline(&self.p_grid_clear);
                    pass.dispatch_workgroups(grid_wg, 1, 1);

                    pass.set_pipeline(&self.p_grid_count);
                    pass.dispatch_workgroups(cell_wg, 1, 1);

                    pass.set_pipeline(&self.p_scan_blocks);
                    pass.dispatch_workgroups(GRID_BLOCKS, 1, 1);

                    pass.set_pipeline(&self.p_scan_block_sums);
                    pass.dispatch_workgroups(1, 1, 1);

                    pass.set_pipeline(&self.p_scan_add_offsets);
                    pass.dispatch_workgroups(grid_wg, 1, 1);

                    pass.set_pipeline(&self.p_grid_scatter);
                    pass.dispatch_workgroups(cell_wg, 1, 1);
                }

                // 2. Main cellular physics + metabolism + sensing + predation
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("sim_step"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, &self.bg_sim[p], &[dyn_off]);
                    pass.set_pipeline(&self.p_sim_step);
                    pass.dispatch_workgroups(cell_wg, 1, 1);
                }

                // 3. Race-free lifecycle: reclaim dead -> spawn mitosis -> clamp free_top
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("lifecycle"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, &self.bg_lifecycle[p], &[dyn_off]);

                    pass.set_pipeline(&self.p_reclaim_dead);
                    pass.dispatch_workgroups(cell_wg, 1, 1);

                    pass.set_pipeline(&self.p_spawn_mitosis);
                    pass.dispatch_workgroups(cell_wg, 1, 1);

                    pass.set_pipeline(&self.p_clamp_free_top);
                    pass.dispatch_workgroups(1, 1, 1);
                }

                // 4. Chemical field diffusion, sunlight caustics, and delta apply
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("field_step"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, &self.bg_field[p], &[dyn_off]);
                    pass.set_pipeline(&self.p_field_step);
                    pass.dispatch_workgroups(field_wg, field_wg, 1);
                }

                self.ping = 1 - self.ping;
            }

            queue.submit(Some(enc.finish()));
        }
    }

    /// Reduce current ecosystem statistics on GPU and read back 64 bytes synchronously.
    pub fn read_stats(&self, device: &wgpu::Device, queue: &wgpu::Queue, clear_events: bool) -> SimStats {
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("stats_encoder"),
        });

        let cell_wg = (MAX_CELLS + 255) / 256;
        let field_wg = (FIELD_RES + 15) / 16;

        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("stats_reduce"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bg_stats[self.ping], &[0]);

            pass.set_pipeline(&self.p_stats_clear);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.p_stats_reduce_cells);
            pass.dispatch_workgroups(cell_wg, 1, 1);

            pass.set_pipeline(&self.p_stats_reduce_fields);
            pass.dispatch_workgroups(field_wg, field_wg, 1);
        }

        enc.copy_buffer_to_buffer(
            &self.stats_buf,
            0,
            &self.stats_staging,
            0,
            std::mem::size_of::<StatsGpu>() as u64,
        );

        if clear_events {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("stats_clear_events"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bg_stats[self.ping], &[0]);
            pass.set_pipeline(&self.p_stats_clear_events);
            pass.dispatch_workgroups(1, 1, 1);
        }

        queue.submit(Some(enc.finish()));

        let slice = self.stats_staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().ok();

        let data = slice.get_mapped_range();
        let gpu_stats: StatsGpu = *bytemuck::from_bytes(&data);
        drop(data);
        self.stats_staging.unmap();
        SimStats::from(gpu_stats)
    }

    /// Read back a single cell + its genome (160 bytes total) for the live microscope inspector.
    pub fn read_cell(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cell_idx: u32,
    ) -> Option<(CellState, Genome)> {
        if cell_idx >= MAX_CELLS {
            return None;
        }
        let c_size = std::mem::size_of::<CellState>() as u64;
        let g_size = std::mem::size_of::<Genome>() as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("single_cell_staging"),
            size: c_size + g_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("read_cell_enc"),
        });
        enc.copy_buffer_to_buffer(
            self.active_cells_buffer(),
            (cell_idx as u64) * c_size,
            &staging,
            0,
            c_size,
        );
        enc.copy_buffer_to_buffer(
            &self.genomes,
            (cell_idx as u64) * g_size,
            &staging,
            c_size,
            g_size,
        );
        queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;

        let data = slice.get_mapped_range();
        let cell: CellState = *bytemuck::from_bytes(&data[..c_size as usize]);
        let genome: Genome = *bytemuck::from_bytes(&data[c_size as usize..]);
        drop(data);
        staging.unmap();
        if cell.alive == 1 {
            Some((cell, genome))
        } else {
            None
        }
    }

    /// Pick the closest live cell to `world_pos` within `max_dist` (only called on user click).
    pub fn pick_nearest_cell(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world_pos: [f32; 2],
        max_dist: f32,
    ) -> Option<(u32, CellState, Genome)> {
        let total_bytes = (MAX_CELLS as u64) * (std::mem::size_of::<CellState>() as u64);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pick_cells_staging"),
            size: total_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pick_enc"),
        });
        enc.copy_buffer_to_buffer(self.active_cells_buffer(), 0, &staging, 0, total_bytes);
        queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;

        let data = slice.get_mapped_range();
        let cells: &[CellState] = bytemuck::cast_slice(&data);

        let mut best_idx = None;
        let mut best_d2 = max_dist * max_dist;
        for (i, c) in cells.iter().enumerate() {
            if c.alive != 1 {
                continue;
            }
            let mut dx = c.pos[0] - world_pos[0];
            let mut dy = c.pos[1] - world_pos[1];
            if dx > WORLD_SIZE * 0.5 {
                dx -= WORLD_SIZE;
            }
            if dx < -WORLD_SIZE * 0.5 {
                dx += WORLD_SIZE;
            }
            if dy > WORLD_SIZE * 0.5 {
                dy -= WORLD_SIZE;
            }
            if dy < -WORLD_SIZE * 0.5 {
                dy += WORLD_SIZE;
            }
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = Some(i as u32);
            }
        }
        drop(data);
        staging.unmap();

        let idx = best_idx?;
        let (cell, genome) = self.read_cell(device, queue, idx)?;
        Some((idx, cell, genome))
    }

    fn generate_primordial_soup(
        count: u32,
        seed: u64,
    ) -> (Vec<CellState>, Vec<Genome>, Vec<u32>, i32) {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut cells = vec![CellState::zeroed(); MAX_CELLS as usize];
        let mut genomes = vec![Genome::zeroed(); MAX_CELLS as usize];
        let mut free_list = vec![0u32; MAX_CELLS as usize];

        for i in 0..count as usize {
            // Diverse randomized primordial genomes across the metabolic simplex
            let mut t0 = [
                rng.gen_range(0.05f32..1.0f32).powf(1.4),
                rng.gen_range(0.05f32..1.0f32).powf(1.4),
                rng.gen_range(0.02f32..0.95f32).powf(1.8),
                rng.gen_range(0.02f32..0.85f32).powf(1.8),
            ];
            let s: f32 = t0.iter().sum();
            for v in &mut t0 {
                *v /= s;
            }

            let g = Genome {
                traits0: t0,
                traits1: [
                    rng.gen_range(0.05..0.95),  // motility
                    rng.gen_range(0.15..0.85),  // split_threshold
                    rng.gen_range(0.03..0.11),  // mutation_rate
                    rng.gen_range(0.0..1.0),    // kin_marker
                ],
                steer_w: [
                    rng.gen_range(-1.5..1.5),
                    rng.gen_range(-1.5..1.5),
                    rng.gen_range(-1.2..1.2),
                    rng.gen_range(-1.5..1.5),
                ],
                thrust_w: [
                    rng.gen_range(-1.0..1.0),
                    rng.gen_range(-1.0..1.0),
                    rng.gen_range(-0.8..0.8),
                    rng.gen_range(-0.4..0.9),
                ],
                secret_w: [
                    rng.gen_range(-0.6..0.6),
                    rng.gen_range(-0.5..0.5),
                    rng.gen_range(-0.3..0.35),
                    rng.gen_range(-0.3..0.4),
                ],
                extra_w: [
                    rng.gen_range(-0.5..0.5),
                    rng.gen_range(0.2..1.0),
                    rng.gen_range(0.4..1.4),
                    rng.gen_range(-0.5..1.0),
                ],
            };

            let energy = rng.gen_range(0.75..1.45);
            let angle = rng.gen_range(0.0..std::f32::consts::TAU);
            let tint = genome_color_tint(&g);

            genomes[i] = g;
            cells[i] = CellState {
                pos: [
                    rng.gen_range(0.0..WORLD_SIZE),
                    rng.gen_range(0.0..WORLD_SIZE),
                ],
                vel: [angle.cos() * 2.0, angle.sin() * 2.0],
                angle,
                radius: rng.gen_range(2.4..3.8),
                energy,
                age: rng.gen_range(0.0..15.0),
                alive: 1,
                generation: 1,
                species_id: (i as u32) % 1024,
                state_flags: 0,
                color_tint: tint,
            };
        }

        // Populate free_list stack with all remaining empty slots
        let free_count = (MAX_CELLS - count) as usize;
        for k in 0..free_count {
            free_list[k] = count + (k as u32);
        }

        (cells, genomes, free_list, free_count as i32)
    }

    fn generate_initial_fields() -> Vec<[f32; 4]> {
        let mut fields = vec![[0.0f32; 4]; FIELD_CELLS as usize];
        let tau = std::f32::consts::TAU;
        for y in 0..FIELD_RES {
            for x in 0..FIELD_RES {
                let u = (x as f32 + 0.5) / FIELD_RES as f32;
                let v = (y as f32 + 0.5) / FIELD_RES as f32;
                let px = u * tau;
                let py = v * tau;
                let w1 = px.sin() * py.cos();
                let w2 = (px * 2.0 - py).sin() * 0.55;
                let w3 = (px + py * 2.0).cos() * 0.45;
                let raw_light = (w1 + w2 + w3) * 0.34 + 0.48;
                let t = ((raw_light - 0.18) / (0.86 - 0.18)).clamp(0.0, 1.0);
                let light = t * t * (3.0 - 2.0 * t);

                // Seed rich organic nutrient pockets especially in darker regions
                let nutr_patch = ((px * 3.0 + py * 2.0).sin() * (py * 3.0 - px).cos() * 0.5 + 0.5)
                    * (1.0 - light * 0.4);
                let nutr = 0.25 + nutr_patch * 0.95;

                fields[(y * FIELD_RES + x) as usize] = [light, nutr, 0.0, 0.0];
            }
        }
        fields
    }
}
