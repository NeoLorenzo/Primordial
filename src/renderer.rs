use crate::sim::Simulation;
use crate::types::*;
use wgpu::util::DeviceExt;

pub struct MicroscopeRenderer {
    cam_buf: wgpu::Buffer,
    bg_pipeline: wgpu::RenderPipeline,
    bond_pipeline: wgpu::RenderPipeline,
    cell_pipeline: wgpu::RenderPipeline,
    bind_groups: [wgpu::BindGroup; 2], // matches sim.ping (0 => *_a, 1 => *_b)
    pub target_format: wgpu::TextureFormat,
}

impl MicroscopeRenderer {
    pub fn new(
        device: &wgpu::Device,
        sim: &Simulation,
        target_format: wgpu::TextureFormat,
    ) -> Self {
        let init_cam = CameraUniforms {
            center: DISH_CENTER,
            viewport: [1280.0, 800.0],
            zoom: 0.42,
            world_size: WORLD_SIZE,
            dish_radius: DISH_RADIUS,
            time: 0.0,
            lens_mode: 0,
            field_res: FIELD_RES,
            selected_cell: INVALID_CELL,
            selected_organism: INVALID_CELL,
            show_fields: 1.0,
            glow_intensity: 1.0,
            show_bonds: 1.0,
            brush_active: 0.0,
            brush_pos_rad: [0.0, 0.0, 0.0, -0.65],
        };

        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera_uniforms"),
            contents: bytemuck::bytes_of(&init_cam),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let common = include_str!("shaders/common.wgsl");
        let render_src = format!("{common}\n{}", include_str!("shaders/render.wgsl"));
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("microscope_render_shader"),
            source: wgpu::ShaderSource::Wgsl(render_src.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_render"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_render"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let bg_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bg_render_pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_bg"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_bg"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let bond_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bond_render_pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_bond"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_bond"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let cell_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cell_render_pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_cell"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_cell"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let (cells_a, cells_b) = sim.cells_buffers();
        let (bonds_a, bonds_b) = sim.bonds_buffers();
        let (fields_a, fields_b) = sim.fields_buffers();
        let genomes = sim.genomes_buffer();

        let make_bg = |fields: &wgpu::Buffer, cells: &wgpu::Buffer, bonds: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_render"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: cam_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: fields.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: cells.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: genomes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: bonds.as_entire_binding(),
                    },
                ],
            })
        };

        let bind_groups = [
            make_bg(fields_a, cells_a, bonds_a),
            make_bg(fields_b, cells_b, bonds_b),
        ];

        Self {
            cam_buf,
            bg_pipeline,
            bond_pipeline,
            cell_pipeline,
            bind_groups,
            target_format,
        }
    }

    pub fn render_into(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        sim: &Simulation,
        cam: &CameraUniforms,
    ) {
        queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(cam));
        let bg = &self.bind_groups[sim.ping];

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("microscope_render_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.008,
                        g: 0.014,
                        b: 0.024,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        pass.set_bind_group(0, bg, &[]);

        // 1. Darkfield optical fluid & chemical fields
        pass.set_pipeline(&self.bg_pipeline);
        pass.draw(0..3, 0..1);

        // 2. Procedural organic cells
        pass.set_pipeline(&self.cell_pipeline);
        pass.draw(0..6, 0..MAX_CELLS);

        // 3. Translucent internal vascular bridges & traveling ATP pulses
        pass.set_pipeline(&self.bond_pipeline);
        pass.draw(0..6, 0..(MAX_CELLS * MAX_BONDS));
    }

    pub fn render_to_png(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sim: &Simulation,
        cam: &CameraUniforms,
        width: u32,
        height: u32,
        path: &str,
    ) -> Result<(), String> {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_capture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());

        let bytes_per_pixel = 4u32;
        let unpadded_bpr = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = ((unpadded_bpr + align - 1) / align) * align;

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("png_staging"),
            size: (padded_bpr * height) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("png_capture_enc"),
        });
        self.render_into(queue, &mut enc, &view, sim, cam);
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("map recv failed: {e}"))?
            .map_err(|e| format!("map failed: {e:?}"))?;

        let data = slice.get_mapped_range();
        let mut rgba = vec![0u8; (width * height * 4) as usize];
        let is_bgra = matches!(
            self.target_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );

        for y in 0..height as usize {
            let src_row =
                &data[y * padded_bpr as usize..y * padded_bpr as usize + unpadded_bpr as usize];
            let dst_row = &mut rgba[y * unpadded_bpr as usize..(y + 1) * unpadded_bpr as usize];
            if is_bgra {
                for x in 0..width as usize {
                    let i = x * 4;
                    dst_row[i] = src_row[i + 2];
                    dst_row[i + 1] = src_row[i + 1];
                    dst_row[i + 2] = src_row[i];
                    dst_row[i + 3] = 255;
                }
            } else {
                dst_row.copy_from_slice(src_row);
                for x in 0..width as usize {
                    dst_row[x * 4 + 3] = 255;
                }
            }
        }
        drop(data);
        staging.unmap();

        image::save_buffer(path, &rgba, width, height, image::ColorType::Rgba8)
            .map_err(|e| format!("save_buffer failed: {e}"))
    }
}
