//! This module contains the core part of interaction with the graphics API. It is tied closely
//! to the WGPU library. We set up pipelines, populate vertex and index buffers, define shaders,
//! and create render passes.
//!
//! See [Official WGPU examples](https://github.com/gfx-rs/wgpu/tree/master/wgpu/examples)
//! See [Bevy Garphics](https://github.com/bevyengine/bevy/blob/main/crates/bevy_render) for
//! a full graphics engine example that uses Wgpu.
//! https://sotrh.github.io/learn-wgpu/
//!
//! https://github.com/sotrh/learn-wgpu/tree/master/code/intermediate/tutorial12-camera/src
//! https://github.com/gfx-rs/wgpu/tree/master/wgpu/examples/shadow
//!
//! 2022-08-21: https://github.com/gfx-rs/wgpu/blob/master/wgpu/examples/cube/main.rs

use std::{collections::HashSet, sync::Arc, time::Duration};

use egui::Ui;
use lin_alg::f32::{Mat4, Vec3};
use wgpu::{
    self, BindGroup, BindGroupLayout, BindingType, BlendState, Buffer, BufferBindingType,
    BufferUsages, CommandEncoder, CommandEncoderDescriptor, DepthStencilState, Device, Face,
    FragmentState, FrontFace, PipelineCache, Queue, RenderPass, RenderPassDepthStencilAttachment,
    RenderPassDescriptor, RenderPipeline, ShaderStages, StoreOp, SurfaceConfiguration,
    SurfaceTexture, TextureDescriptor, TextureView, VertexBufferLayout, VertexState,
    util::{BufferInitDescriptor, DeviceExt},
};
use winit::{
    event::{DeviceEvent, WindowEvent},
    window::Window,
};

use crate::{
    Camera, Handedness,
    camera::CAMERA_SIZE,
    floor_shadows::{CasterDraws, FloorShadowPass},
    gauss::{CAM_BASIS_SIZE, CameraBasis, GAUSS_INST_LAYOUT, QUAD_VERTEX_LAYOUT, QUAD_VERTICES},
    gui::GuiState,
    input::{self, InputsCommanded},
    outline::OutlineState,
    system::{COLOR_FORMAT, DEPTH_FORMAT, SSAO_FORMAT, process_engine_updates},
    texture::Texture,
    types::{
        AmbientOcclusion, ControlScheme, EngineUpdates, FramerateDisplay, GraphicsSettings,
        INSTANCE_LAYOUT, INSTANCE_SIZE, InputSettings, Instance, Mesh, Scene, UiSettings,
        VERTEX_LAYOUT, VERTEX_SIZE,
    },
    viewport_rect,
};

// Camera-local axes. With `Handedness::Right`, `RIGHT_VEC` points to the left of the screen;
// see `Camera::screen_x_sign`.
pub const UP_VEC: Vec3 = Vec3 {
    x: 0.,
    y: 1.,
    z: 0.,
};
pub const RIGHT_VEC: Vec3 = Vec3 {
    x: 1.,
    y: 0.,
    z: 0.,
};
pub const FWD_VEC: Vec3 = Vec3 {
    x: 0.,
    y: 0.,
    z: 1.,
};

/// We use this to define the extent of entity updates, and its effect on the instance buffer.
/// For example, rebuild all entities, or update specific ones in-place.
#[derive(Clone, Debug, PartialEq, Default)]
pub enum EntityUpdate {
    #[default]
    None,
    /// Performs a complete rebuild of the instance buffer. This is a safe default
    /// whenever entities changes, but updating specific IDs or classes can be more
    /// efficient.
    All,
    /// Update specific classes in place, without changing the instance buffer size.
    Classes(Vec<u32>),
    /// Update specific IDs in place, without changing the instance buffer size.
    Ids(Vec<u32>),
    /// A range of start and end indexes.
    Indexes((usize, usize)),
    /// Append this many to the end
    Append(usize),
}

impl EntityUpdate {
    pub fn push_class(&mut self, class: u32) {
        match self {
            EntityUpdate::All => (),
            // todo: Support for updating both classes and IDs at once.
            EntityUpdate::Classes(v) => v.push(class),
            _ => *self = EntityUpdate::Classes(vec![class]),
        }
    }

    pub fn push_id(&mut self, id: u32) {
        match self {
            EntityUpdate::All => (),
            // todo: Support for updating both classes and IDs at once.
            EntityUpdate::Ids(v) => v.push(id),
            _ => *self = EntityUpdate::Ids(vec![id]),
        }
    }
}

/// Code related to our specific engine. Buffers, texture data etc.
pub(crate) struct GraphicsState {
    pub vertex_buf: Buffer,
    // pub vertex_buf_transparent: Buffer,
    pub vertex_buf_quad: Buffer, // For gaussians.
    pub index_buf: Buffer,
    // pub index_buf_transparent: Buffer,
    instance_buf: Buffer,
    instance_buf_transparent: Buffer,
    instance_buf_gauss: Buffer,
    /// For entities with outlines; drawn into the outline mask. See `outline.rs`.
    instance_buf_outline: Buffer,
    pub bind_groups: BindGroupData,
    pub camera_buf: Buffer,
    /// Separate camera buffer for the depth-aware halo prepass (halo_expansion > 0).
    camera_buf_halo: Buffer,
    /// Bind group pointing at camera_buf_halo, used during the halo prepass.
    bind_group_cam_halo: wgpu::BindGroup,
    pub cam_basis_buf: Buffer, // For gaussians
    lighting_buf: Buffer,
    /// For opaque meshes
    pub pipeline_mesh: RenderPipeline, // todo: Move to renderer.
    /// For transparent meshes: Disable back-culling.
    pub pipeline_mesh_transparent: RenderPipeline, // todo: Move to renderer.
    /// We use this two-pipeline approach for transparent meshes for rendering ones that
    /// are transparent, and double-sided.
    pub pipeline_mesh_transparent_back: RenderPipeline, // todo: Move to renderer.
    pub pipeline_gauss: Option<RenderPipeline>, // todo: Move to renderer.
    /// Depth-only, front-face-culled pipeline for the halo prepass.
    pipeline_halo: RenderPipeline,
    pub depth_texture: Texture,
    pub msaa_texture: Option<TextureView>, // MSAA Multisampled texture
    pub inputs_commanded: InputsCommanded,
    // staging_belt: wgpu::util::StagingBelt, // todo: Do we want this? Probably in sys, not here.
    pub scene: Scene,
    mesh_mappings: Vec<(i32, u32, u32)>,
    mesh_mappings_transparent: Vec<(i32, u32, u32)>,
    mesh_mappings_outline: Vec<(i32, u32, u32)>,
    floor_casters: [CasterDraws; 2],
    floor_shadow_pass: Option<FloorShadowPass>,
    pub window: Arc<Window>,
    /// World-space expansion (along normals) used in the halo prepass. 0 = disabled.
    pub halo_expansion: f32,
    /// 1-sample depth texture written by the contour depth prepass, sampled by the overlay.
    pub depth_texture_contour: Texture,
    /// Depth-only pipeline for populating depth_texture_contour (1-sample, back-face cull).
    pipeline_contour_depth: RenderPipeline,
    /// Full-screen pipeline that reads depth_texture_contour and overlays contour lines.
    pipeline_contour_overlay: Option<RenderPipeline>,
    /// Bind group for the contour overlay: depth texture + uniform buffer.
    pub bind_group_contour: wgpu::BindGroup,
    /// Layout reused when recreating the contour bind group on resize.
    pub layout_contour: wgpu::BindGroupLayout,
    pub contour_uniform_buf: Buffer,
    pub depth_revealing: f32,
    pub intersection_revealing: f32,
    /// 0.0 = SSAO disabled; > 0 enables the SSAO overlay.
    pub ssao_strength: f32,
    /// World-space SSAO sample radius. From `GraphicsSettings::ssao_radius`.
    pub ssao_radius: f32,
    /// Current MSAA sample count, kept in sync so resize and MSAA changes are consistent.
    pub msaa_samples: u32,
    /// When set, the event loop will recreate MSAA-dependent resources (pipelines, textures,
    /// GUI renderer) before the next frame, then clear this field.
    pub pending_msaa: Option<u32>,
    /// Cached surface configuration — updated on resize, used for resource recreation.
    pub surface_cfg: SurfaceConfiguration,
    render_target_state: Option<(u32, u32, u32, bool, bool, bool)>,
    /// Stored mesh shader (needed to recreate MSAA-dependent pipelines without re-parsing).
    shader_mesh: wgpu::ShaderModule,
    /// Stored contour shader so its optional overlay pipeline can be compiled on first use.
    shader_contour: wgpu::ShaderModule,
    /// Stored Gaussian shader (same reason).
    shader_gauss: wgpu::ShaderModule,
    /// Application-managed cache shared by all render-pipeline creation in this device session.
    pub pipeline_cache: Option<PipelineCache>,
    /// Full-screen SSAO pipeline; writes raw (noisy) occlusion into `ssao_texture`.
    pipeline_ssao: RenderPipeline,
    /// Bind-group layout for the SSAO pass (depth tex + uniform buf).
    pub layout_ssao: wgpu::BindGroupLayout,
    /// Bind group referencing depth_texture_contour and ssao_uniform_buf.
    pub bind_group_ssao: wgpu::BindGroup,
    /// Uniform buffer written every frame when SSAO is active.
    pub ssao_uniform_buf: Buffer,
    /// Offscreen 1-sample AO buffer sitting between the SSAO pass and the blur pass.
    /// SSAO is noisy by construction, so it cannot go straight onto the scene.
    pub ssao_texture: Texture,
    /// Full-screen pipeline that blurs `ssao_texture` and multiplies it into the scene.
    pipeline_ssao_blur: RenderPipeline,
    /// Bind-group layout for the blur pass (depth tex + uniform buf + AO tex).
    pub layout_ssao_blur: wgpu::BindGroupLayout,
    /// Bind group referencing depth_texture_contour, ssao_uniform_buf and ssao_texture.
    pub bind_group_ssao_blur: wgpu::BindGroup,
    /// Which corner (if any) to display the frame rate readout in.
    pub framerate_display: FramerateDisplay,
    /// The frame rate shown by the readout; averaged over `FPS_UPDATE_INTERVAL`.
    /// 0 until the first measurement window completes.
    pub fps_value: f32,
    /// Time elapsed in the current frame rate measurement window, in seconds.
    fps_accum_time: f32,
    /// Frames counted in the current frame rate measurement window.
    fps_accum_frames: u32,
    /// Created the first time the scene has outlined entities.
    pub outline: Option<OutlineState>,
    /// The thickest outline among entities, in logical pixels. Sets the outline search radius.
    outline_max_thickness: f32,
}

/// How often the frame rate readout updates, in seconds. Averaging over this window
/// keeps the displayed value steady enough to read.
const FPS_UPDATE_INTERVAL: f32 = 0.25;

fn opacity_cutoff(single_sided_meshes: &[usize], mesh: usize) -> f32 {
    if single_sided_meshes.contains(&mesh) {
        1.
    } else {
        0.99
    }
}

impl GraphicsState {
    pub(crate) fn new(
        device: &Device,
        queue: &Queue,
        surface_cfg: &SurfaceConfiguration,
        mut scene: Scene,
        window: Arc<Window>,
        msaa_samples: u32,
        pipeline_cache: Option<PipelineCache>,
    ) -> Self {
        let vertex_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("Vertex buffer"),
            contents: &[], // Populated later.
            usage: BufferUsages::VERTEX,
        });

        let mut quad_bytes = Vec::with_capacity(QUAD_VERTICES.len() * 8);
        for q in QUAD_VERTICES {
            quad_bytes.extend_from_slice(q.to_bytes().as_slice());
        }

        let vertex_buf_quad = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("Gauss quadVertex buffer"),
            contents: &quad_bytes,
            usage: BufferUsages::VERTEX,
        });

        let index_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("Index buffer"),
            contents: &[], // Populated later.
            usage: BufferUsages::INDEX,
        });

        scene.camera.update_proj_mat();

        let cam_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("Camera buffer"),
            contents: &scene.camera.to_bytes(),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });

        // for gauss
        let cam_basis_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera basis"),
            size: size_of::<CameraBasis>() as wgpu::BufferAddress,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let lighting_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("Lighting buffer"),
            contents: &scene.lighting.to_bytes(),
            // We use a storage buffer, since our lighting size is unknown by the shader;
            // this is due to the dynamic-sized point light array.
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });
        //

        let bind_groups = create_bindgroups(device, &cam_buf, &cam_basis_buf, &lighting_buf);

        // Halo prepass resources: a separate camera buffer (halo_expansion = 0 until
        // apply_graphics_settings writes the real value).
        let cam_halo_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("Camera halo buffer"),
            contents: &scene.camera.to_bytes(),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        let bind_group_cam_halo = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &bind_groups.layout_cam,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cam_halo_buf.as_entire_binding(),
            }],
            label: Some("Camera halo bind group"),
        });

        let mut empty_cfg = surface_cfg.clone();
        empty_cfg.width = 1;
        empty_cfg.height = 1;
        let depth_texture =
            Texture::create_depth_texture(device, &empty_cfg, "Depth texture", msaa_samples);

        let shader_mesh = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Graphics shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let pipeline_layout_mesh = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Render pipeline layout"),
            bind_group_layouts: &[
                Some(&bind_groups.layout_cam),
                Some(&bind_groups.layout_lighting),
            ],
            immediate_size: 0,
        });

        let depth_stencil_mesh = DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };

        let front_face = front_face_for(&scene.camera);

        // todo: You should probably, eventually, make two passes for meshes. One for
        // opaque objects, with no blending (blend_state = None), then a second pass
        // for transparent objects. You would set depth to write only, for opaque objects,
        // and read only, for alpha blending transparent meshes.

        let pipeline_mesh = create_render_pipeline(
            device,
            &pipeline_layout_mesh,
            shader_mesh.clone(),
            surface_cfg,
            msaa_samples,
            &[Some(VERTEX_LAYOUT), Some(INSTANCE_LAYOUT)],
            Some(depth_stencil_mesh.clone()),
            // Some(depth_stencil_mesh),
            None,
            Some(Face::Back),
            front_face,
            "Render pipeline mesh opaque",
            pipeline_cache.as_ref(),
        );

        // Separate mesh for transparent meshes, so we disable back culling.
        let pipeline_mesh_transparent = create_render_pipeline(
            device,
            &pipeline_layout_mesh,
            shader_mesh.clone(),
            surface_cfg,
            msaa_samples,
            &[Some(VERTEX_LAYOUT), Some(INSTANCE_LAYOUT)],
            // Some(depth_stencil_mesh_transparent.clone()),
            Some(depth_stencil_mesh.clone()),
            Some(BlendState::ALPHA_BLENDING),
            Some(Face::Back),
            front_face,
            "Render pipeline mesh transparent",
            pipeline_cache.as_ref(),
        );

        let pipeline_mesh_transparent_back = create_render_pipeline(
            device,
            &pipeline_layout_mesh,
            shader_mesh.clone(),
            surface_cfg,
            msaa_samples,
            &[Some(VERTEX_LAYOUT), Some(INSTANCE_LAYOUT)],
            // Some(depth_stencil_mesh_transparent),
            Some(depth_stencil_mesh.clone()),
            Some(BlendState::ALPHA_BLENDING),
            Some(Face::Front),
            front_face,
            "Render pipeline mesh transparent – backfaces",
            pipeline_cache.as_ref(),
        );

        // Halo prepass: depth-only, front-face culled, inflated by halo_expansion in vs.
        // Only needs the camera bind group (no fragment stage → no lighting needed).
        let pipeline_layout_halo = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Halo pipeline layout"),
            bind_group_layouts: &[
                Some(&bind_groups.layout_cam),
                Some(&bind_groups.layout_lighting),
            ],
            immediate_size: 0,
        });
        let pipeline_halo = create_render_pipeline_depth_only(
            device,
            &pipeline_layout_halo,
            shader_mesh.clone(),
            msaa_samples,
            &[Some(VERTEX_LAYOUT), Some(INSTANCE_LAYOUT)],
            depth_stencil_mesh.clone(),
            front_face,
            pipeline_cache.as_ref(),
        );

        // ── Contour lines ────────────────────────────────────────────────────────────
        // A 1-sample depth texture populated by a prepass; always 1-sample so it can
        // be bound as texture_depth_2d in the overlay shader regardless of MSAA setting.
        let depth_texture_contour =
            Texture::create_depth_texture(device, &empty_cfg, "Depth texture contour", 1);

        // Prepass pipeline: same shader, depth-only (fragment: None), 1-sample, back-face cull.
        let pipeline_contour_depth = {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Contour depth prepass layout"),
                bind_group_layouts: &[Some(&bind_groups.layout_cam)],
                immediate_size: 0,
            });
            create_contour_depth_pipeline(
                device,
                &layout,
                shader_mesh.clone(),
                &[Some(VERTEX_LAYOUT), Some(INSTANCE_LAYOUT)],
                front_face,
                pipeline_cache.as_ref(),
            )
        };

        // Overlay pipeline: full-screen triangle, alpha-blended, no depth attachment.
        let shader_contour = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Contour overlay shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader_contour.wgsl").into()),
        });
        let layout_contour = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Contour bind group layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(32),
                    },
                    count: None,
                },
            ],
        });
        let contour_uniform_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("Contour uniform buffer"),
            contents: &contour_uniform_bytes(0.1, 0., 0., scene.camera.near, scene.camera.far),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        let bind_group_contour = create_contour_bind_group(
            device,
            &layout_contour,
            &depth_texture_contour.view,
            &contour_uniform_buf,
        );
        // The overlay is optional and disabled by default. Retain its shader, but postpone render
        // pipeline compilation until contour settings first become non-zero.
        let pipeline_contour_overlay = None;
        // ── End contour ──────────────────────────────────────────────────────────────

        // ── SSAO ─────────────────────────────────────────────────────────────────────
        let shader_ssao = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("SSAO shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader_ssao.wgsl").into()),
        });
        let layout_ssao = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SSAO bind group layout"),
            entries: &[
                // Binding 0: 1-sample depth texture from geometry prepass.
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Binding 1: SSAO uniform buffer.
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(SSAO_UNIFORM_SIZE as u64),
                    },
                    count: None,
                },
            ],
        });
        let ssao_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("SSAO uniform buffer"),
            size: SSAO_UNIFORM_SIZE as wgpu::BufferAddress,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group_ssao = create_ssao_bind_group(
            device,
            &layout_ssao,
            &depth_texture_contour.view,
            &ssao_uniform_buf,
        );
        let pipeline_ssao = {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("SSAO pipeline layout"),
                bind_group_layouts: &[Some(&layout_ssao)],
                immediate_size: 0,
            });
            create_ssao_pipeline(device, &layout, shader_ssao, pipeline_cache.as_ref())
        };

        // Blur + composite. The SSAO pass jitters its kernel per-pixel, so its output is
        // noise-carrying by design; this pass integrates the noise back out and is what
        // actually touches the scene.
        let ssao_texture = Texture::create_ssao_texture(device, &empty_cfg, "SSAO texture");
        let shader_ssao_blur = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("SSAO blur shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader_ssao_blur.wgsl").into()),
        });
        let layout_ssao_blur = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SSAO blur bind group layout"),
            entries: &[
                // Binding 0: 1-sample depth texture from geometry prepass (edge-aware blur).
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Binding 1: SSAO uniform buffer (shared with the SSAO pass).
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(SSAO_UNIFORM_SIZE as u64),
                    },
                    count: None,
                },
                // Binding 2: raw AO buffer. Read with textureLoad, so no sampler is needed.
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let bind_group_ssao_blur = create_ssao_blur_bind_group(
            device,
            &layout_ssao_blur,
            &depth_texture_contour.view,
            &ssao_uniform_buf,
            &ssao_texture.view,
        );
        let pipeline_ssao_blur = {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("SSAO blur pipeline layout"),
                bind_group_layouts: &[Some(&layout_ssao_blur)],
                immediate_size: 0,
            });
            create_ssao_blur_pipeline(
                device,
                &layout,
                shader_ssao_blur,
                surface_cfg,
                pipeline_cache.as_ref(),
            )
        };
        // ── End SSAO ─────────────────────────────────────────────────────────────────

        // We initialize instances, the instance buffer and mesh mappings in `setup_entities`.
        // let instances = Vec::new();
        let instance_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("Instance buffer"),
            contents: &[], // empty on init
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
        });

        let instance_buf_transparent = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("Instance buffer transparent"),
            contents: &[], // empty on init
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
        });

        let instance_buf_outline = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("Instance buffer outline"),
            contents: &[], // empty on init
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
        });

        let shader_gauss = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Graphics shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader_gauss.wgsl").into()),
        });

        let pipeline_layout_gauss =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Gaussian pipeline layout"),
                bind_group_layouts: &[Some(&bind_groups.layout_cam_gauss)],
                immediate_size: 0,
            });

        let depth_stencil_gauss = Some(DepthStencilState {
            format: DEPTH_FORMAT,
            // Seems to be required to be false to prevent gaussians from popping in and out.
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });

        let pipeline_gauss = if scene.gaussians.is_empty() {
            None
        } else {
            Some(create_render_pipeline(
                device,
                &pipeline_layout_gauss,
                shader_gauss.clone(),
                surface_cfg,
                msaa_samples,
                &[Some(QUAD_VERTEX_LAYOUT), Some(GAUSS_INST_LAYOUT)],
                depth_stencil_gauss,
                Some(BlendState::ALPHA_BLENDING),
                None,
                front_face,
                "Render pipeline gaussian",
                pipeline_cache.as_ref(),
            ))
        };

        let instance_gauss_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("Gaussian Instance buffer"),
            contents: &[], // empty on init
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
        });

        // Placeholder value
        let mesh_mappings = Vec::new();
        let mesh_mappings_transparent = Vec::new();
        let mesh_mappings_outline = Vec::new();

        // todo: Logical (scaling by device?) vs physical pixels
        // let window_size = winit::dpi::LogicalSize::new(scene.window_size.0, scene.window_size.1);
        window.set_title(&scene.window_title);

        let msaa_texture = if msaa_samples > 1 {
            Some(Self::create_msaa_texture(device, &empty_cfg, msaa_samples))
        } else {
            None
        };

        let mut result = Self {
            vertex_buf,
            vertex_buf_quad,
            index_buf,
            instance_buf,
            instance_buf_transparent,
            instance_buf_gauss: instance_gauss_buf,
            instance_buf_outline,
            bind_groups,
            camera_buf: cam_buf,
            camera_buf_halo: cam_halo_buf,
            bind_group_cam_halo,
            cam_basis_buf,
            lighting_buf,
            pipeline_mesh,
            pipeline_mesh_transparent,
            pipeline_mesh_transparent_back,
            pipeline_gauss,
            pipeline_halo,
            depth_texture_contour,
            pipeline_contour_depth,
            pipeline_contour_overlay,
            bind_group_contour,
            layout_contour,
            contour_uniform_buf,
            depth_revealing: 0.,
            intersection_revealing: 0.,
            ssao_strength: 0.,
            // Overwritten by the first `apply_graphics_settings`; matches its default so a
            // scene rendered before then doesn't use a degenerate radius.
            ssao_radius: 0.7,
            msaa_samples,
            pending_msaa: None,
            surface_cfg: surface_cfg.clone(),
            render_target_state: None,
            shader_mesh,
            shader_contour,
            shader_gauss,
            pipeline_cache,
            pipeline_ssao,
            layout_ssao,
            bind_group_ssao,
            ssao_uniform_buf,
            ssao_texture,
            pipeline_ssao_blur,
            layout_ssao_blur,
            bind_group_ssao_blur,
            depth_texture,
            // staging_belt: wgpu::util::StagingBelt::new(0x100),
            scene,
            inputs_commanded: Default::default(),
            mesh_mappings,
            mesh_mappings_transparent,
            mesh_mappings_outline,
            floor_casters: Default::default(),
            floor_shadow_pass: None,
            window,
            msaa_texture,
            halo_expansion: 0.,
            framerate_display: Default::default(),
            fps_value: 0.,
            fps_accum_time: 0.,
            fps_accum_frames: 0,
            outline: None,
            outline_max_thickness: 0.,
        };

        result.setup_vertices_indices(device);
        result.setup_entities(device, queue);

        result
    }

    pub(crate) fn refresh_render_targets(&mut self, device: &Device) {
        let has_geometry = self.instance_buf.size() > 0
            || self.instance_buf_transparent.size() > 0
            || self.instance_buf_gauss.size() > 0;
        let has_opaque = self.instance_buf.size() > 0;
        let ssao = has_opaque && self.ssao_strength > 0.;
        let prepass =
            has_opaque && (ssao || self.depth_revealing > 0. || self.intersection_revealing > 0.);
        if self.instance_buf_outline.size() == 0 {
            self.outline = None;
        }

        let key = (
            self.surface_cfg.width,
            self.surface_cfg.height,
            self.msaa_samples,
            has_geometry,
            prepass,
            ssao,
        );
        if self.render_target_state == Some(key) {
            return;
        }

        let mut main_cfg = self.surface_cfg.clone();
        if !has_geometry {
            main_cfg.width = 1;
            main_cfg.height = 1;
        }
        self.depth_texture =
            Texture::create_depth_texture(device, &main_cfg, "Depth texture", self.msaa_samples);
        self.msaa_texture = (has_geometry && self.msaa_samples > 1)
            .then(|| Self::create_msaa_texture(device, &main_cfg, self.msaa_samples));

        let mut prepass_cfg = self.surface_cfg.clone();
        if !prepass {
            prepass_cfg.width = 1;
            prepass_cfg.height = 1;
        }
        self.depth_texture_contour =
            Texture::create_depth_texture(device, &prepass_cfg, "Depth texture contour", 1);
        self.bind_group_contour = create_contour_bind_group(
            device,
            &self.layout_contour,
            &self.depth_texture_contour.view,
            &self.contour_uniform_buf,
        );
        self.bind_group_ssao = create_ssao_bind_group(
            device,
            &self.layout_ssao,
            &self.depth_texture_contour.view,
            &self.ssao_uniform_buf,
        );

        let mut ao_cfg = self.surface_cfg.clone();
        if !ssao {
            ao_cfg.width = 1;
            ao_cfg.height = 1;
        }
        self.ssao_texture = Texture::create_ssao_texture(device, &ao_cfg, "SSAO texture");
        self.bind_group_ssao_blur = create_ssao_blur_bind_group(
            device,
            &self.layout_ssao_blur,
            &self.depth_texture_contour.view,
            &self.ssao_uniform_buf,
            &self.ssao_texture.view,
        );
        if let Some(outline) = &mut self.outline {
            outline.resize(device, &self.surface_cfg);
        }
        self.render_target_state = Some(key);
    }

    pub(crate) fn create_msaa_texture(
        device: &Device,
        surface_cfg: &SurfaceConfiguration,
        sample_count: u32,
    ) -> TextureView {
        let msaa_texture = device.create_texture(&TextureDescriptor {
            label: Some("Multisampled Texture"),
            size: wgpu::Extent3d {
                width: surface_cfg.width,
                height: surface_cfg.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: surface_cfg.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        msaa_texture.create_view(&wgpu::TextureViewDescriptor::default())
    }

    pub(crate) fn handle_input_device(
        &mut self,
        event: &DeviceEvent,
        input_settings: &InputSettings,
    ) {
        match input_settings.control_scheme {
            ControlScheme::FreeCamera
            | ControlScheme::Arc { .. }
            | ControlScheme::ArcLocked { .. } => input::add_input_cmd_device(
                event,
                &mut self.inputs_commanded,
                input_settings.device_events_for_cam_controls,
            ),
            _ => unimplemented!(),
        }
    }

    pub(crate) fn handle_input_window(
        &mut self,
        event: &WindowEvent,
        input_settings: &InputSettings,
    ) {
        match input_settings.control_scheme {
            ControlScheme::FreeCamera
            | ControlScheme::Arc { .. }
            | ControlScheme::ArcLocked { .. } => input::add_input_cmd_window(
                event,
                &mut self.inputs_commanded,
                input_settings.device_events_for_cam_controls,
            ),
            _ => unimplemented!(),
        }
    }

    /// Updates meshes.
    pub(crate) fn setup_vertices_indices(&mut self, device: &Device) {
        let mut n_vertices = 0;
        let mut n_indices = 0;
        for mesh in &self.scene.meshes {
            n_vertices += mesh.vertices.len();
            n_indices += mesh.indices.len();
        }

        // Convert the vertex and index data to u8 buffers.
        let mut vertex_data = Vec::with_capacity(n_vertices * VERTEX_SIZE);
        let mut index_data = Vec::with_capacity(n_indices * 4);

        for mesh in &self.scene.meshes {
            for vertex in &mesh.vertices {
                vertex_data.extend_from_slice(&vertex.to_bytes());
            }

            for index in &mesh.indices {
                index_data.extend_from_slice(&(*index as u32).to_ne_bytes());
            }
        }

        // We can't update using a queue due to buffer size mismatches.
        let vertex_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("Vertex buffer"),
            contents: &vertex_data,
            usage: BufferUsages::VERTEX,
        });

        let index_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("Index buffer"),
            contents: &index_data,
            usage: BufferUsages::INDEX,
        });

        self.vertex_buf = vertex_buf;
        // Note: Gauss vertex buf is static; we set it up at init, and don't change it.

        self.index_buf = index_buf;
    }

    /// Replace instance buffer entries directly for specific entities. This is cheaper than
    /// rebuilding the instance buffers whenever an entitity changes. This only supports in-place
    /// changes; no adding or removing instances.
    pub(crate) fn replace_instance_entries(
        &mut self,
        queue: &Queue,
        device: &Device,
        update_type: &EntityUpdate,
    ) {
        let classes_or_ids: HashSet<_> = match update_type {
            EntityUpdate::Classes(v) | EntityUpdate::Ids(v) => v.iter().copied().collect(),
            _ => HashSet::new(), // Unused
        };

        let mut needs_full_rebuild = false;

        let ents_to_update = match update_type {
            EntityUpdate::Indexes((start, end)) => &self.scene.entities[*start..*end],
            _ => &self.scene.entities,
        };

        // Gather updates first, so contiguous slots can be coalesced into a single
        // queue.write_buffer call each, rather than one call per entity.
        let mut writes_opaque: Vec<(usize, [u8; INSTANCE_SIZE])> = Vec::new();
        let mut writes_transparent: Vec<(usize, [u8; INSTANCE_SIZE])> = Vec::new();
        let mut writes_outline: Vec<(usize, [u8; INSTANCE_SIZE])> = Vec::new();

        // Only grows here; a full rebuild recomputes it from scratch.
        let mut outline_max_thickness = self.outline_max_thickness;

        for ent in ents_to_update {
            match update_type {
                EntityUpdate::Classes(_) => {
                    if !classes_or_ids.contains(&ent.class) {
                        continue;
                    }
                }
                EntityUpdate::Ids(_) => {
                    if !classes_or_ids.contains(&ent.id) {
                        continue;
                    }
                }
                _ => (),
            };

            let Some(slot) = ent.buf_i else {
                needs_full_rebuild = true;
                break;
            };

            // If opacity bucket changed since last rebuild, our slot is invalid → full rebuild.
            let now_is_transparent =
                ent.opacity < opacity_cutoff(&self.scene.single_sided_transparent_meshes, ent.mesh);
            if now_is_transparent != ent.buf_is_transparent {
                needs_full_rebuild = true;
                break;
            }

            // Likewise if the entity gained or lost its outline.
            if ent.outline.is_some() != ent.buf_i_outline.is_some() {
                needs_full_rebuild = true;
                break;
            }

            let instance: Instance = ent.into();
            if ent.buf_is_transparent {
                writes_transparent.push((slot, instance.to_bytes()));
            } else {
                writes_opaque.push((slot, instance.to_bytes()));
            }

            if let (Some(outline), Some(slot_outline)) = (&ent.outline, ent.buf_i_outline) {
                let instance_outline = Instance::new_outline(ent, outline);
                writes_outline.push((slot_outline, instance_outline.to_bytes()));

                outline_max_thickness = outline_max_thickness.max(outline.thickness);
            }
        }

        if needs_full_rebuild {
            // todo: Put back A/R to help diagnose problems.
            // println!("Performing a full entity rebuild; unable to update in-place");
            self.setup_entities(device, queue);
            return;
        }

        self.outline_max_thickness = outline_max_thickness;

        for (buf, mut writes) in [
            (&self.instance_buf, writes_opaque),
            (&self.instance_buf_transparent, writes_transparent),
            (&self.instance_buf_outline, writes_outline),
        ] {
            if writes.is_empty() {
                continue;
            }

            // Slots are unique per entity, so sorting then merging adjacent runs writes
            // the same bytes to the same offsets as individual writes would.
            writes.sort_unstable_by_key(|(slot, _)| *slot);

            let mut start = 0;
            while start < writes.len() {
                let mut end = start + 1;
                while end < writes.len() && writes[end].0 == writes[end - 1].0 + 1 {
                    end += 1;
                }

                let run = &writes[start..end];
                let mut data = Vec::with_capacity(run.len() * INSTANCE_SIZE);
                for (_, bytes) in run {
                    data.extend_from_slice(bytes);
                }
                queue.write_buffer(buf, (run[0].0 * INSTANCE_SIZE) as u64, &data);

                start = end;
            }
        }
    }

    /// Sets up entities (And the associated instance buffer), but doesn't change
    /// meshes, lights, or the camera. The vertex and index buffers aren't changed; only the instances.
    /// This rebuilds the instance buffers from scratch from entities.
    pub(crate) fn setup_entities(&mut self, device: &Device, queue: &Queue) {
        let scene = &mut self.scene;
        let n_meshes = scene.meshes.len();

        // Bucket entity indices by mesh in a single pass, instead of scanning every
        // entity once per mesh.
        let mut ents_by_mesh: Vec<Vec<usize>> = vec![Vec::new(); n_meshes];
        for (i, entity) in scene.entities.iter_mut().enumerate() {
            // Set below, if this entity is outlined, and its mesh is valid.
            entity.buf_i_outline = None;

            if entity.mesh < n_meshes {
                ents_by_mesh[entity.mesh].push(i);
            }
        }

        let mut instance_data = Vec::new();
        let mut instance_data_transparent = Vec::new();
        let mut instance_data_outline = Vec::new();

        let mut mesh_mappings = Vec::with_capacity(n_meshes);
        let mut mesh_mappings_transparent = Vec::with_capacity(n_meshes);
        let mut mesh_mappings_outline = Vec::with_capacity(n_meshes);
        let mut floor_casters: [CasterDraws; 2] = Default::default();

        let mut vertex_start_this_mesh = 0;
        let mut index_start_this_mesh = 0;

        let mut instance_start_this_mesh = 0;
        let mut instance_start_this_mesh_transparent = 0;
        let mut instance_start_this_mesh_outline = 0;

        let mut i_opaque = 0;
        let mut i_transparent = 0;
        let mut i_outline = 0;

        let mut outline_max_thickness: f32 = 0.;

        // Build mesh-based instances.
        for (i, mesh) in scene.meshes.iter().enumerate() {
            let index_end = index_start_this_mesh + mesh.indices.len() as u32;
            let caster_classes = scene
                .floor_shadows
                .as_ref()
                .filter(|shadows| i != shadows.receiver_mesh && !mesh.indices.is_empty())
                .map(|shadows| &shadows.caster_classes);
            let cutoff = opacity_cutoff(&scene.single_sided_transparent_meshes, i);
            let mut instance_count_this_mesh = 0;
            let mut instance_count_this_mesh_transparent = 0;
            let mut instance_count_this_mesh_outline = 0;

            for &ent_i in &ents_by_mesh[i] {
                let entity = &mut scene.entities[ent_i];
                let instance: Instance = (&*entity).into();

                // Outlined entities are drawn normally, below, and additionally into the
                // outline mask.
                if let Some(outline) = &entity.outline {
                    let instance_outline = Instance::new_outline(entity, outline);
                    instance_data_outline.extend_from_slice(&instance_outline.to_bytes());
                    instance_count_this_mesh_outline += 1;

                    outline_max_thickness = outline_max_thickness.max(outline.thickness);

                    entity.buf_i_outline = Some(i_outline);
                    i_outline += 1;
                }

                if entity.opacity < cutoff {
                    instance_data_transparent.extend_from_slice(&instance.to_bytes());
                    instance_count_this_mesh_transparent += 1;

                    // For our in-place replacement system.
                    entity.buf_i = Some(i_transparent);
                    entity.buf_is_transparent = true;
                    i_transparent += 1;
                } else {
                    instance_data.extend_from_slice(&instance.to_bytes());
                    instance_count_this_mesh += 1;

                    entity.buf_i = Some(i_opaque);
                    entity.buf_is_transparent = false;
                    i_opaque += 1;
                }

                if caster_classes.is_some_and(|classes| classes.contains(&entity.class)) {
                    floor_casters[usize::from(entity.buf_is_transparent)].push(
                        index_start_this_mesh..index_end,
                        vertex_start_this_mesh,
                        entity.buf_i.unwrap() as u32,
                    );
                }
            }

            mesh_mappings.push((
                vertex_start_this_mesh,
                instance_start_this_mesh,
                instance_count_this_mesh,
            ));

            mesh_mappings_transparent.push((
                vertex_start_this_mesh,
                instance_start_this_mesh_transparent,
                instance_count_this_mesh_transparent,
            ));

            mesh_mappings_outline.push((
                vertex_start_this_mesh,
                instance_start_this_mesh_outline,
                instance_count_this_mesh_outline,
            ));

            vertex_start_this_mesh += mesh.vertices.len() as i32;
            index_start_this_mesh = index_end;

            instance_start_this_mesh += instance_count_this_mesh;
            instance_start_this_mesh_transparent += instance_count_this_mesh_transparent;
            instance_start_this_mesh_outline += instance_count_this_mesh_outline;
        }

        self.mesh_mappings = mesh_mappings;
        self.mesh_mappings_transparent = mesh_mappings_transparent;
        self.mesh_mappings_outline = mesh_mappings_outline;
        self.floor_casters = floor_casters;
        self.outline_max_thickness = outline_max_thickness;

        // Build gaussian-based instances. (48 bytes per serialized GaussianInstance.)
        let mut instance_data_gauss = Vec::with_capacity(scene.gaussians.len() * 48);
        for gauss in &scene.gaussians {
            instance_data_gauss.extend_from_slice(&gauss.to_instance().to_bytes());
        }

        upload_instance_data(
            device,
            queue,
            &mut self.instance_buf,
            &instance_data,
            "Instance buffer",
        );
        upload_instance_data(
            device,
            queue,
            &mut self.instance_buf_transparent,
            &instance_data_transparent,
            "Instance buffer transparent",
        );
        upload_instance_data(
            device,
            queue,
            &mut self.instance_buf_gauss,
            &instance_data_gauss,
            "Instance buffer Gaussian",
        );
        upload_instance_data(
            device,
            queue,
            &mut self.instance_buf_outline,
            &instance_data_outline,
            "Instance buffer outline",
        );
    }

    pub(crate) fn update_camera(&mut self, queue: &Queue) {
        if matches!(
            self.scene.input_settings.control_scheme,
            ControlScheme::ArcLocked { .. }
        ) {
            self.scene.camera.level_horizon();
        }

        queue.write_buffer(&self.camera_buf, 0, &self.scene.camera.to_bytes());

        if self.halo_expansion > 0.0 {
            let mut halo_cam = self.scene.camera.clone();
            halo_cam.halo_expansion = self.halo_expansion;
            queue.write_buffer(&self.camera_buf_halo, 0, &halo_cam.to_bytes());
        }

        // Required due to not being able to take inverse of 4x4 matrices in shaders?
        if !self.scene.gaussians.is_empty() {
            queue.write_buffer(
                &self.cam_basis_buf,
                0,
                &CameraBasis::new(self.scene.camera.view_mat()).to_bytes(),
            );
        }
    }

    pub(crate) fn update_lighting(&mut self, queue: &Queue) {
        queue.write_buffer(&self.lighting_buf, 0, &self.scene.lighting.to_bytes());
    }

    /// Write SSAO uniform buffer from the current camera state.
    pub(crate) fn update_ssao_uniforms(&self, queue: &Queue) {
        let proj_view = self.scene.camera.proj_mat.clone() * self.scene.camera.view_mat();
        let proj_view_inv = proj_view.inverse().unwrap_or_else(Mat4::new_identity);
        let bytes = ssao_uniform_bytes(
            &proj_view,
            &proj_view_inv,
            self.scene.camera.position,
            self.scene.camera.near,
            self.scene.camera.far,
            // Raise the radius to make the SSAO more prominent. It's scene-scale dependent,
            // hence `GraphicsSettings::ssao_radius` rather than a constant.
            self.ssao_radius,
            0.01, // self-occlusion bias, as a fraction of the pixel's view distance
            self.ssao_strength,
        );
        queue.write_buffer(&self.ssao_uniform_buf, 0, &bytes);
    }

    fn ensure_contour_pipeline(&mut self, device: &Device) {
        if self.pipeline_contour_overlay.is_some() {
            return;
        }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Contour overlay pipeline layout"),
            bind_group_layouts: &[Some(&self.layout_contour)],
            immediate_size: 0,
        });
        self.pipeline_contour_overlay = Some(create_contour_overlay_pipeline(
            device,
            &layout,
            self.shader_contour.clone(),
            &self.surface_cfg,
            self.pipeline_cache.as_ref(),
        ));
    }

    fn ensure_gaussian_pipeline(&mut self, device: &Device) {
        if self.scene.gaussians.is_empty() || self.pipeline_gauss.is_some() {
            return;
        }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Gaussian pipeline layout"),
            bind_group_layouts: &[Some(&self.bind_groups.layout_cam_gauss)],
            immediate_size: 0,
        });
        let depth = Some(DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });
        let front_face = front_face_for(&self.scene.camera);

        self.pipeline_gauss = Some(create_render_pipeline(
            device,
            &layout,
            self.shader_gauss.clone(),
            &self.surface_cfg,
            self.msaa_samples,
            &[Some(QUAD_VERTEX_LAYOUT), Some(GAUSS_INST_LAYOUT)],
            depth,
            Some(BlendState::ALPHA_BLENDING),
            None,
            front_face,
            "Render pipeline gaussian",
            self.pipeline_cache.as_ref(),
        ));
    }

    /// Apply a complete `GraphicsSettings` snapshot to this state.
    /// Shared by init (via `system.rs`) and runtime updates (via `process_engine_updates`).
    /// MSAA is intentionally excluded – it requires pipeline recreation and is
    /// handled separately via `pending_msaa` / `apply_msaa_change`.
    pub(crate) fn apply_graphics_settings(
        &mut self,
        settings: &GraphicsSettings,
        device: &Device,
        queue: &Queue,
    ) {
        // ── Edge cueing ───────────────────────────────────────────────────────
        let new_edge = settings.edge_cueing.unwrap_or(0.0);
        if self.scene.camera.edge_cueing != new_edge {
            self.scene.camera.edge_cueing = new_edge;
            self.update_camera(queue);
        }

        // ── Depth-aware halos ─────────────────────────────────────────────────
        let new_halo = settings.depth_aware_halos.unwrap_or(0.0);
        if self.halo_expansion != new_halo {
            self.halo_expansion = new_halo;
            self.update_camera(queue);
        }

        // ── Contour lines ─────────────────────────────────────────────────────
        let new_depth_rev = settings.depth_revealing_contour_lines.unwrap_or(0.0);
        let new_isect_rev = settings.intersection_revealing_contour_lines.unwrap_or(0.0);
        if new_depth_rev > 0. || new_isect_rev > 0. {
            self.ensure_contour_pipeline(device);
        }
        if self.depth_revealing != new_depth_rev || self.intersection_revealing != new_isect_rev {
            self.depth_revealing = new_depth_rev;
            self.intersection_revealing = new_isect_rev;
            queue.write_buffer(
                &self.contour_uniform_buf,
                0,
                &contour_uniform_bytes(
                    0.1,
                    new_depth_rev,
                    new_isect_rev,
                    self.scene.camera.near,
                    self.scene.camera.far,
                ),
            );
        }

        // ── Ambient occlusion (SSAO) ──────────────────────────────────────────
        self.ssao_strength = match settings.ambient_occlusion {
            AmbientOcclusion::Ssao => 1.5,
            _ => 0.0,
        };
        // The shader divides by the radius when range-checking a sample against geometry at
        // the same depth, so a literal 0 yields 0/0. Clamping keeps that off the table
        // without a branch in the inner loop.
        self.ssao_radius = settings.ssao_radius.max(f32::EPSILON);

        // ── Frame rate display ────────────────────────────────────────────────
        if self.framerate_display != settings.display_framerate {
            self.framerate_display = settings.display_framerate;
            // Restart the measurement window, so a stale value isn't shown on re-enable.
            self.fps_value = 0.;
            self.fps_accum_time = 0.;
            self.fps_accum_frames = 0;
        }
    }

    /// Recreate all MSAA-dependent resources after a sample-count change.
    /// Call this from the event loop (which also has access to GuiState for its renderer).
    pub(crate) fn apply_msaa_change(&mut self, device: &Device) {
        self.floor_shadow_pass = None;
        let new_msaa = self.msaa_samples;

        self.render_target_state = None;
        self.refresh_render_targets(device);

        let depth_stencil_mesh = DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };

        let front_face = front_face_for(&self.scene.camera);

        let pipeline_layout_mesh = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Render pipeline layout"),
            bind_group_layouts: &[
                Some(&self.bind_groups.layout_cam),
                Some(&self.bind_groups.layout_lighting),
            ],
            immediate_size: 0,
        });

        self.pipeline_mesh = create_render_pipeline(
            device,
            &pipeline_layout_mesh,
            self.shader_mesh.clone(),
            &self.surface_cfg,
            new_msaa,
            &[Some(VERTEX_LAYOUT), Some(INSTANCE_LAYOUT)],
            Some(depth_stencil_mesh.clone()),
            None,
            Some(Face::Back),
            front_face,
            "Render pipeline mesh opaque",
            self.pipeline_cache.as_ref(),
        );
        self.pipeline_mesh_transparent = create_render_pipeline(
            device,
            &pipeline_layout_mesh,
            self.shader_mesh.clone(),
            &self.surface_cfg,
            new_msaa,
            &[Some(VERTEX_LAYOUT), Some(INSTANCE_LAYOUT)],
            Some(depth_stencil_mesh.clone()),
            Some(BlendState::ALPHA_BLENDING),
            Some(Face::Back),
            front_face,
            "Render pipeline mesh transparent",
            self.pipeline_cache.as_ref(),
        );
        self.pipeline_mesh_transparent_back = create_render_pipeline(
            device,
            &pipeline_layout_mesh,
            self.shader_mesh.clone(),
            &self.surface_cfg,
            new_msaa,
            &[Some(VERTEX_LAYOUT), Some(INSTANCE_LAYOUT)],
            Some(depth_stencil_mesh.clone()),
            Some(BlendState::ALPHA_BLENDING),
            Some(Face::Front),
            front_face,
            "Render pipeline mesh transparent – backfaces",
            self.pipeline_cache.as_ref(),
        );

        let pipeline_layout_halo = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Halo pipeline layout"),
            bind_group_layouts: &[
                Some(&self.bind_groups.layout_cam),
                Some(&self.bind_groups.layout_lighting),
            ],
            immediate_size: 0,
        });
        self.pipeline_halo = create_render_pipeline_depth_only(
            device,
            &pipeline_layout_halo,
            self.shader_mesh.clone(),
            new_msaa,
            &[Some(VERTEX_LAYOUT), Some(INSTANCE_LAYOUT)],
            depth_stencil_mesh,
            front_face,
            self.pipeline_cache.as_ref(),
        );

        if self.pipeline_gauss.take().is_some() || !self.scene.gaussians.is_empty() {
            self.ensure_gaussian_pipeline(device);
        }
    }

    /// `viewport` is the 3D sub-rect of the window (x, y, width, height, in physical
    /// pixels) that the GUI leaves free — see [`viewport_rect`]. The prepass and the
    /// overlay passes must be given the same rect, or their depth buffer lands in
    /// different screen pixels than the colour image.
    fn setup_render_pass<'a>(
        &mut self,
        encoder: &'a mut CommandEncoder,
        output_view: &TextureView,
        viewport: (f32, f32, f32, f32),
        floor_receiver_mesh: Option<usize>,
    ) -> RenderPass<'a> {
        let (x, y, eff_width, eff_height) = viewport;

        let color_attachment = if let Some(msaa_texture) = &self.msaa_texture {
            // Use MSAA texture as render target, resolve to the swap chain texture
            wgpu::RenderPassColorAttachment {
                view: msaa_texture,
                depth_slice: None, // todo: Introduced in GPU27. Should we use it?
                resolve_target: Some(output_view), // Resolve the multisample texture
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: StoreOp::Discard,
                },
            }
        } else {
            wgpu::RenderPassColorAttachment {
                view: output_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: self.scene.background_color.0 as f64,
                        g: self.scene.background_color.1 as f64,
                        b: self.scene.background_color.2 as f64,
                        a: 1.0,
                    }),
                    store: StoreOp::Store,
                },
            }
        };

        let mut rpass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Render pass"),
            color_attachments: &[Some(color_attachment)],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &self.depth_texture.view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        rpass.set_viewport(x, y, eff_width, eff_height, 0., 1.);

        // Depth-aware halo prepass: render opaque instances inflated along normals, front-face
        // culled, writing only to the depth buffer. Background fragments near a foreground
        // silhouette then fail the depth test in the main render, producing a halo ring.
        if self.halo_expansion > 0.0 && self.instance_buf.size() > 0 {
            rpass.set_pipeline(&self.pipeline_halo);
            rpass.set_bind_group(0, &self.bind_group_cam_halo, &[]);
            rpass.set_bind_group(1, &self.bind_groups.lighting, &[]);
            rpass.set_vertex_buffer(0, self.vertex_buf.slice(..));
            rpass.set_vertex_buffer(1, self.instance_buf.slice(..));
            rpass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);

            let mut start_ind = 0u32;
            for (i, mesh) in self.scene.meshes.iter().enumerate() {
                let (vertex_start, instance_start, instance_count) = self.mesh_mappings[i];
                if instance_count == 0 {
                    start_ind += mesh.indices.len() as u32;
                    continue;
                }
                rpass.draw_indexed(
                    start_ind..start_ind + mesh.indices.len() as u32,
                    vertex_start,
                    instance_start..instance_start + instance_count,
                );
                start_ind += mesh.indices.len() as u32;
            }
        }

        // Draw single-sided transparency after ordinary transparency, so it can
        // blend over translucent backgrounds such as the floor.
        let shadow_receiver = floor_receiver_mesh.zip(self.floor_shadow_pass.as_ref());
        for (inst_buf, pipeline, mappings, shadow_side, single_sided) in [
            (
                &self.instance_buf,
                &self.pipeline_mesh,
                &self.mesh_mappings,
                None,
                false,
            ),
            // The order might matter here, i.e. running the back transparent pipeline before
            // the front transparent one.
            (
                &self.instance_buf_transparent,
                &self.pipeline_mesh_transparent_back,
                &self.mesh_mappings_transparent,
                Some(0),
                false,
            ),
            (
                &self.instance_buf_transparent,
                &self.pipeline_mesh_transparent,
                &self.mesh_mappings_transparent,
                Some(1),
                false,
            ),
            (
                &self.instance_buf_transparent,
                &self.pipeline_mesh_transparent,
                &self.mesh_mappings_transparent,
                Some(1),
                true,
            ),
        ] {
            if inst_buf.size() == 0
                || (single_sided && self.scene.single_sided_transparent_meshes.is_empty())
            {
                continue;
            }

            rpass.set_pipeline(pipeline);
            rpass.set_bind_group(0, &self.bind_groups.cam, &[]);
            rpass.set_bind_group(1, &self.bind_groups.lighting, &[]);

            rpass.set_vertex_buffer(0, self.vertex_buf.slice(..));
            rpass.set_vertex_buffer(1, inst_buf.slice(..));
            rpass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);

            let mut start_ind = 0;
            for (i, mesh) in self.scene.meshes.iter().enumerate() {
                let (vertex_start_this_mesh, instance_start_this_mesh, instance_count_this_mesh) =
                    mappings[i];

                let skip = shadow_side.is_some()
                    && self.scene.single_sided_transparent_meshes.contains(&i) != single_sided;
                if instance_count_this_mesh == 0 || skip {
                    start_ind += mesh.indices.len() as u32;
                    continue;
                }

                let shadowed_floor = shadow_receiver
                    .filter(|(mesh, _)| *mesh == i)
                    .zip(shadow_side);
                if let Some(((_, shadow_pass), side)) = shadowed_floor {
                    shadow_pass.bind_receiver(&mut rpass, side);
                }

                rpass.draw_indexed(
                    start_ind..start_ind + mesh.indices.len() as u32,
                    vertex_start_this_mesh,
                    instance_start_this_mesh..instance_start_this_mesh + instance_count_this_mesh,
                );

                if shadowed_floor.is_some() {
                    rpass.set_pipeline(pipeline);
                }

                start_ind += mesh.indices.len() as u32;
            }
        }

        // Draw gaussians.
        if !self.scene.gaussians.is_empty()
            && let Some(pipeline) = &self.pipeline_gauss
        {
            rpass.set_pipeline(pipeline);

            rpass.set_bind_group(0, &self.bind_groups.cam_gauss, &[]);

            rpass.set_vertex_buffer(0, self.vertex_buf_quad.slice(..));
            rpass.set_vertex_buffer(1, self.instance_buf_gauss.slice(..)); // stride = 32 B

            rpass.draw(0..6, 0..self.scene.gaussians.len() as _); // 6 indices for the quad
        }

        rpass
    }

    /// The entry point to 3D and GUI rendering.
    /// Note: `resize_required`, the return, is to handle changes in GUI size.
    pub(crate) fn render<T>(
        &mut self,
        gui: &mut GuiState,
        surface_texture: SurfaceTexture,
        output_texture: &TextureView,
        device: &Device,
        queue: &Queue,
        dt: Duration,
        width: u32,
        height: u32,
        ui_settings: &mut UiSettings,
        gui_handler: impl FnMut(&mut T, &mut Ui, &mut Scene) -> EngineUpdates,
        user_state: &mut T,
    ) -> (bool, bool) {
        // Track the frame rate for the optional on-screen readout, averaging over
        // a fixed window to keep the displayed value steady.
        if self.framerate_display != FramerateDisplay::Disabled {
            self.fps_accum_time += dt.as_secs() as f32 + dt.subsec_micros() as f32 / 1_000_000.;
            self.fps_accum_frames += 1;

            if self.fps_accum_time >= FPS_UPDATE_INTERVAL {
                self.fps_value = self.fps_accum_frames as f32 / self.fps_accum_time;
                self.fps_accum_time = 0.;
                self.fps_accum_frames = 0;
            }
        }

        // Adjust camera inputs using the in-engine control scheme.
        // Note that camera settings adjusted by the application code are handled in
        // `update_camera`.

        if self.inputs_commanded.inputs_present() {
            let dt_secs = dt.as_secs() as f32 + dt.subsec_micros() as f32 / 1_000_000.;

            let cam_changed = match self.scene.input_settings.control_scheme {
                ControlScheme::FreeCamera => input::adjust_camera_free(
                    &mut self.scene.camera,
                    &mut self.inputs_commanded,
                    &self.scene.input_settings,
                    dt_secs,
                ),
                ControlScheme::Arc { center } => input::adjust_camera_arc(
                    &mut self.scene.camera,
                    &mut self.inputs_commanded,
                    &self.scene.input_settings,
                    center,
                    dt_secs,
                ),
                ControlScheme::ArcLocked { center } => input::adjust_camera_arc_locked(
                    &mut self.scene.camera,
                    &mut self.inputs_commanded,
                    &self.scene.input_settings,
                    center,
                    dt_secs,
                ),
                ControlScheme::None => false,
                ControlScheme::Fps => unimplemented!(),
            };

            if cam_changed {
                self.update_camera(queue);
            }

            // Reset the mouse inputs; keyboard inputs are reset by their release event.
            self.inputs_commanded.mouse_delta_x = 0.;
            self.inputs_commanded.mouse_delta_y = 0.;

            // Scroll is one-shot. The camera adjusters clear it, but they don't run under
            // `ControlScheme::None` (e.g. while the application is manipulating an object).
            // Without this, a scroll during that time stays latched, and moves the camera as soon
            // as a camera control scheme is restored.
            self.inputs_commanded.scroll_up = false;
            self.inputs_commanded.scroll_down = false;
        }

        // We create a CommandEncoder to create the actual commands to send to the
        // gpu. Most modern graphics frameworks expect commands to be stored in a command buffer
        // before being sent to the gpu. The encoder builds a command buffer that we can then
        // send to the gpu.
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Render encoder"),
        });

        let mut updates_gui = Default::default();

        let (mut gui_full_output, tris, screen_descriptor, resize_required) = gui
            .render_gui_pre_rpass(
                self,
                user_state,
                device,
                gui_handler,
                &mut encoder,
                queue,
                ui_settings,
                width,
                height,
                &mut updates_gui,
            );

        // Note: If we process engine updates after setting up the render pass, we will not be
        // able to add meshes at runtime; code run from the `engine_updates.meshes` flag must be
        // done along with a mesh change prior to setting up the render pass, or else we will get
        // an error about an index being out of bounds.
        process_engine_updates(&updates_gui, self, device, queue);
        self.ensure_gaussian_pipeline(device);
        self.refresh_render_targets(device);
        let has_geometry = self.render_target_state.is_some_and(|key| key.3);
        let request_redraw = updates_gui.request_redraw;

        // Calculate the actual 3D viewport restricted by the GUI. `width` and `height` are in
        // physical pixels, so the GUI size must be too.
        let (vp_x, vp_y, vp_width, vp_height) =
            viewport_rect(gui.size_px, width, height, ui_settings, 0.);

        // Geometry prepass: render opaque geometry into the 1-sample depth texture used
        // by both contour lines and SSAO.
        let contours_active = self.instance_buf.size() > 0
            && (self.depth_revealing > 0. || self.intersection_revealing > 0.);
        let ssao_active = self.instance_buf.size() > 0 && self.ssao_strength > 0.;
        let prepass_active = contours_active || ssao_active;
        if prepass_active && self.instance_buf.size() > 0 {
            let mut pre = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Contour depth prepass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &self.depth_texture_contour.view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            pre.set_viewport(vp_x, vp_y, vp_width, vp_height, 0., 1.);
            pre.set_pipeline(&self.pipeline_contour_depth);
            pre.set_bind_group(0, &self.bind_groups.cam, &[]);
            pre.set_vertex_buffer(0, self.vertex_buf.slice(..));
            pre.set_vertex_buffer(1, self.instance_buf.slice(..));
            pre.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
            let mut start_ind = 0u32;
            for (i, mesh) in self.scene.meshes.iter().enumerate() {
                let (vertex_start, instance_start, instance_count) = self.mesh_mappings[i];
                if instance_count == 0 {
                    start_ind += mesh.indices.len() as u32;
                    continue;
                }
                pre.draw_indexed(
                    start_ind..start_ind + mesh.indices.len() as u32,
                    vertex_start,
                    instance_start..instance_start + instance_count,
                );
                start_ind += mesh.indices.len() as u32;
            }
            drop(pre);
        }

        let viewport = (vp_x, vp_y, vp_width, vp_height);
        let floor_receiver_mesh = self.prepare_floor_shadows(device, queue, &mut encoder, viewport);
        if has_geometry {
            drop(self.setup_render_pass(
                &mut encoder,
                output_texture,
                viewport,
                floor_receiver_mesh,
            ));
        } else {
            drop(encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Empty scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: output_texture,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: self.scene.background_color.0 as f64,
                            g: self.scene.background_color.1 as f64,
                            b: self.scene.background_color.2 as f64,
                            a: 1.,
                        }),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            }));
        }

        // Aspect ratio comes from the ACTUAL 3D viewport, not the window: the same rect
        // the passes above are scissored to, so the projection and the pixels agree.
        self.scene.camera.aspect = vp_width / vp_height;
        self.scene.camera.update_proj_mat();
        self.update_camera(queue);

        // Contour overlay: alpha-blend dark lines on top of the resolved scene.
        if contours_active && let Some(pipeline) = &self.pipeline_contour_overlay {
            let mut overlay = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Contour overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: output_texture,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load, // preserve the rendered scene
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            overlay.set_viewport(vp_x, vp_y, vp_width, vp_height, 0., 1.);
            overlay.set_pipeline(pipeline);
            overlay.set_bind_group(0, &self.bind_group_contour, &[]);
            overlay.draw(0..3, 0..1); // full-screen triangle
            drop(overlay);
        }

        // SSAO, in two passes. The occlusion estimate jitters its sample kernel per
        // pixel, so writing it straight onto the scene shows up as speckle; it goes to
        // an offscreen buffer first, and the blur pass below both smooths it and
        // composites it.
        if ssao_active {
            self.update_ssao_uniforms(queue);

            // 1. Estimate occlusion into the AO buffer. Clearing to white leaves the
            // region outside the viewport unoccluded, which is what the blur's edge taps
            // should see there.
            {
                let mut ao = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("SSAO"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.ssao_texture.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });

                ao.set_viewport(vp_x, vp_y, vp_width, vp_height, 0., 1.);
                ao.set_pipeline(&self.pipeline_ssao);
                ao.set_bind_group(0, &self.bind_group_ssao, &[]);
                ao.draw(0..3, 0..1); // full-screen triangle
            }

            // 2. Blur the AO buffer and darken the scene with it (multiplicative blend).
            {
                let mut overlay = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("SSAO blur overlay"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: output_texture,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load, // preserve the rendered scene
                            store: StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });

                overlay.set_viewport(vp_x, vp_y, vp_width, vp_height, 0., 1.);
                overlay.set_pipeline(&self.pipeline_ssao_blur);
                overlay.set_bind_group(0, &self.bind_group_ssao_blur, &[]);
                overlay.draw(0..3, 0..1); // full-screen triangle
            }
        }

        // Outlines. After SSAO, so ambient occlusion doesn't darken them.
        if self.instance_buf_outline.size() > 0 {
            let outline = self.outline.get_or_insert_with(|| {
                OutlineState::new(
                    device,
                    &self.surface_cfg,
                    &self.shader_mesh,
                    &self.bind_groups.layout_cam,
                    self.pipeline_cache.as_ref(),
                )
            });

            outline.render(
                &mut encoder,
                queue,
                output_texture,
                (vp_x, vp_y, vp_width, vp_height),
                self.window.scale_factor() as f32,
                self.outline_max_thickness,
                &self.bind_groups.cam,
                |pass| {
                    draw_instances(
                        pass,
                        &self.scene.meshes,
                        &self.vertex_buf,
                        &self.index_buf,
                        &self.instance_buf_outline,
                        &self.mesh_mappings_outline,
                    )
                },
            );
        }

        // Egui pass – runs after all overlays so scene effects never paint over
        // the UI.  Always 1× MSAA so it never needs to be recreated when the
        // 3D MSAA level changes.
        {
            let mut egui_pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui render pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: output_texture,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();
            gui.egui_renderer
                .render(&mut egui_pass, &tris, &screen_descriptor);
        }

        queue.submit(Some(encoder.finish()));

        // The closing frame can still reference textures egui released this frame.
        for id in gui_full_output.textures_delta.free.drain() {
            gui.egui_renderer.free_texture(&id);
        }

        queue.present(surface_texture);

        (resize_required, request_redraw)
    }

    fn prepare_floor_shadows(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        viewport: (f32, f32, f32, f32),
    ) -> Option<usize> {
        let Some(floor) = self.scene.floor_shadows.as_ref().filter(|floor| {
            floor.strength > 0.
                && self.floor_casters.iter().any(|draws| !draws.is_empty())
                && !self.scene.lighting.point_lights.is_empty()
        }) else {
            if let Some(shadows) = &mut self.floor_shadow_pass {
                shadows.release_targets();
            }
            return None;
        };

        let shadows = self.floor_shadow_pass.get_or_insert_with(|| {
            FloorShadowPass::new(
                device,
                &self.surface_cfg,
                self.msaa_samples,
                front_face_for(&self.scene.camera),
                &self.shader_mesh,
                &self.bind_groups.layout_cam,
                &self.bind_groups.layout_lighting,
                self.pipeline_cache.as_ref(),
            )
        });
        shadows.render_masks(
            device,
            queue,
            encoder,
            &self.surface_cfg,
            viewport,
            floor,
            &self.scene,
            &self.bind_groups.cam,
            &self.vertex_buf,
            &self.index_buf,
            [&self.instance_buf, &self.instance_buf_transparent],
            &self.floor_casters,
        );
        Some(floor.receiver_mesh)
    }
}

/// Draw each mesh's instances from `inst_buf`. `mappings` holds (vertex start, instance start,
/// instance count) for each mesh, as built in `setup_entities`.
fn draw_instances(
    pass: &mut RenderPass,
    meshes: &[Mesh],
    vertex_buf: &Buffer,
    index_buf: &Buffer,
    inst_buf: &Buffer,
    mappings: &[(i32, u32, u32)],
) {
    pass.set_vertex_buffer(0, vertex_buf.slice(..));
    pass.set_vertex_buffer(1, inst_buf.slice(..));
    pass.set_index_buffer(index_buf.slice(..), wgpu::IndexFormat::Uint32);

    let mut start_ind = 0;
    for (mesh, &(vertex_start, instance_start, instance_count)) in meshes.iter().zip(mappings) {
        let end_ind = start_ind + mesh.indices.len() as u32;

        if instance_count > 0 {
            pass.draw_indexed(
                start_ind..end_ind,
                vertex_start,
                instance_start..instance_start + instance_count,
            );
        }

        start_ind = end_ind;
    }
}

/// Mirroring the view (right-handed coordinates) reverses the on-screen winding of every
/// triangle, so the winding we treat as front-facing flips with it.
fn front_face_for(cam: &Camera) -> FrontFace {
    match cam.handedness {
        Handedness::Left => FrontFace::Ccw,
        Handedness::Right => FrontFace::Cw,
    }
}

/// Create a render pipeline. Configurable by parameters to support multiple use cases. E.g., both
/// meshes and gaussians.
fn create_render_pipeline(
    device: &Device,
    layout: &wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    config: &SurfaceConfiguration,
    sample_count: u32,
    vertex_buffers: &'static [Option<VertexBufferLayout<'static>>],
    depth_stencil: Option<DepthStencilState>,
    blend: Option<BlendState>,
    cull_mode: Option<Face>,
    front_face: FrontFace,
    label: &str,
    cache: Option<&PipelineCache>,
) -> RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),

        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: vertex_buffers,
        },
        fragment: Some(FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            // This configures with alpha blending. (?)
            targets: &[Some(wgpu::ColorTargetState {
                format: config.format, // Ensure this is a format with alpha (e.g., `wgpu::TextureFormat::Rgba8Unorm`)
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face,
            cull_mode,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },

        depth_stencil,
        multisample: wgpu::MultisampleState {
            count: sample_count, // Enable MSAA
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        // If the pipeline will be used with a multiview render pass, this
        // indicates how many array layers the attachments will have.
        multiview_mask: None,
        cache,
    })
}

/// Depth-only pipeline (no fragment stage). Used for the halo prepass.
fn create_render_pipeline_depth_only(
    device: &Device,
    layout: &wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    sample_count: u32,
    vertex_buffers: &'static [Option<VertexBufferLayout<'static>>],
    depth_stencil: DepthStencilState,
    front_face: FrontFace,
    cache: Option<&PipelineCache>,
) -> RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Halo depth-only pipeline"),
        layout: Some(layout),
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: vertex_buffers,
        },
        // Fragment stage declared to match the render pass color attachment format,
        // but write_mask is empty so nothing is actually written to color.
        fragment: Some(FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: COLOR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::empty(),
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face,
            // Cull front faces so only back faces of the inflated mesh write depth,
            // which places those values *behind* the real surface at the same pixel.
            cull_mode: Some(Face::Front),
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(depth_stencil),
        multisample: wgpu::MultisampleState {
            count: sample_count,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache,
    })
}

/// Returns the 32-byte ContourUniforms buffer content matching shader_contour.wgsl.
pub(crate) fn contour_uniform_bytes(
    depth_threshold: f32,
    depth_revealing: f32,
    intersection_revealing: f32,
    near: f32,
    far: f32,
) -> [u8; 32] {
    let mut b = [0u8; 32];
    b[0..4].copy_from_slice(&depth_threshold.to_ne_bytes());
    b[4..8].copy_from_slice(&depth_revealing.to_ne_bytes());
    b[8..12].copy_from_slice(&intersection_revealing.to_ne_bytes());
    b[12..16].copy_from_slice(&near.to_ne_bytes());
    b[16..20].copy_from_slice(&far.to_ne_bytes());
    b
}

/// Depth-only prepass pipeline for the contour effect (1-sample, back-face cull, no color output).
fn create_contour_depth_pipeline(
    device: &Device,
    layout: &wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    vertex_buffers: &'static [Option<VertexBufferLayout<'static>>],
    front_face: FrontFace,
    cache: Option<&PipelineCache>,
) -> RenderPipeline {
    let depth_stencil = DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu::CompareFunction::Less),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Contour depth prepass pipeline"),
        layout: Some(layout),
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: vertex_buffers,
        },
        fragment: None, // No color attachment in this pass → compatible.
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face,
            cull_mode: Some(Face::Back),
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(depth_stencil),
        multisample: wgpu::MultisampleState {
            count: 1, // Always 1-sample; the depth_texture_contour is 1-sample.
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache,
    })
}

/// Full-screen alpha-blended pipeline for overlaying contour lines on the scene.
fn create_contour_overlay_pipeline(
    device: &Device,
    layout: &wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    config: &SurfaceConfiguration,
    cache: Option<&PipelineCache>,
) -> RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Contour overlay pipeline"),
        layout: Some(layout),
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs_contour"),
            compilation_options: Default::default(),
            buffers: &[], // positions from vertex_index
        },
        fragment: Some(FragmentState {
            module: &shader,
            entry_point: Some("fs_contour"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: config.format,
                blend: Some(BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None, // No depth attachment in the overlay pass.
        multisample: wgpu::MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache,
    })
}

pub(crate) fn create_contour_bind_group(
    device: &Device,
    layout: &wgpu::BindGroupLayout,
    depth_view: &TextureView,
    uniform_buf: &Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Contour bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: uniform_buf.as_entire_binding(),
            },
        ],
    })
}

// ── SSAO helpers ─────────────────────────────────────────────────────────────

/// Size of the SsaoUniforms struct as laid out in shader_ssao.wgsl (std140).
/// Layout: proj_view (64) + proj_view_inv (64) + cam_pos (16) + 8×f32 (32) = 176 bytes.
pub(crate) const SSAO_UNIFORM_SIZE: usize = 176;

/// Build the raw bytes for the SSAO uniform buffer.
pub(crate) fn ssao_uniform_bytes(
    proj_view: &Mat4,
    proj_view_inv: &Mat4,
    cam_pos: Vec3,
    near: f32,
    far: f32,
    radius: f32,
    bias: f32,
    strength: f32,
) -> [u8; SSAO_UNIFORM_SIZE] {
    let mut b = [0u8; SSAO_UNIFORM_SIZE];
    b[0..64].copy_from_slice(&proj_view.to_bytes());
    b[64..128].copy_from_slice(&proj_view_inv.to_bytes());
    // cam_pos as vec4 (w = 0)
    b[128..132].copy_from_slice(&cam_pos.x.to_ne_bytes());
    b[132..136].copy_from_slice(&cam_pos.y.to_ne_bytes());
    b[136..140].copy_from_slice(&cam_pos.z.to_ne_bytes());
    b[140..144].copy_from_slice(&0f32.to_ne_bytes());
    b[144..148].copy_from_slice(&near.to_ne_bytes());
    b[148..152].copy_from_slice(&far.to_ne_bytes());
    b[152..156].copy_from_slice(&radius.to_ne_bytes());
    b[156..160].copy_from_slice(&bias.to_ne_bytes());
    b[160..164].copy_from_slice(&strength.to_ne_bytes());
    // _pad0.._pad2 remain zero
    b
}

pub(crate) fn create_ssao_bind_group(
    device: &Device,
    layout: &wgpu::BindGroupLayout,
    depth_view: &TextureView,
    uniform_buf: &Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("SSAO bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: uniform_buf.as_entire_binding(),
            },
        ],
    })
}

/// Full-screen pipeline that estimates occlusion into the offscreen AO buffer.
/// Unblended: the blur pass is what composites onto the scene.
fn create_ssao_pipeline(
    device: &Device,
    layout: &wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    cache: Option<&PipelineCache>,
) -> RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("SSAO pipeline"),
        layout: Some(layout),
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs_ssao"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(FragmentState {
            module: &shader,
            entry_point: Some("fs_ssao"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: SSAO_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::RED,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache,
    })
}

pub(crate) fn create_ssao_blur_bind_group(
    device: &Device,
    layout: &wgpu::BindGroupLayout,
    depth_view: &TextureView,
    uniform_buf: &Buffer,
    ao_view: &TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("SSAO blur bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(ao_view),
            },
        ],
    })
}

/// Full-screen pipeline that blurs the AO buffer and multiplies it into the scene.
fn create_ssao_blur_pipeline(
    device: &Device,
    layout: &wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    config: &SurfaceConfiguration,
    cache: Option<&PipelineCache>,
) -> RenderPipeline {
    use wgpu::{BlendComponent, BlendFactor, BlendOperation};
    // Multiplicative blend: scene_color * ao_factor.
    // result = src * Zero + dst * SrcColor = dst * ao
    let multiply_blend = BlendState {
        color: BlendComponent {
            src_factor: BlendFactor::Zero,
            dst_factor: BlendFactor::Src,
            operation: BlendOperation::Add,
        },
        alpha: BlendComponent {
            src_factor: BlendFactor::Zero,
            dst_factor: BlendFactor::One,
            operation: BlendOperation::Add,
        },
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("SSAO blur pipeline"),
        layout: Some(layout),
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs_ssao_blur"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(FragmentState {
            module: &shader,
            entry_point: Some("fs_ssao_blur"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: config.format,
                blend: Some(multiply_blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache,
    })
}

// ── End SSAO helpers ──────────────────────────────────────────────────────────

pub(crate) struct BindGroupData {
    pub layout_cam: BindGroupLayout,
    pub cam: BindGroup,
    pub layout_cam_gauss: BindGroupLayout,
    pub cam_gauss: BindGroup,
    pub layout_lighting: BindGroupLayout,
    pub lighting: BindGroup,
    /// We use this for GUI.
    pub _layout_texture: BindGroupLayout,
    // pub texture: BindGroup,
}

fn create_bindgroups(
    device: &Device,
    cam_buf: &Buffer,
    // cam_buf_sep: &Buffer,
    cam_basis_buf: &Buffer,
    lighting_buf: &Buffer,
) -> BindGroupData {
    let cam_entry = wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            // The dynamic field indicates whether this buffer will change size or
            // not. This is useful if we want to store an array of things in our uniforms.
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(CAMERA_SIZE as _),
        },
        count: None,
    };

    // We only need vertex, not fragment info in the camera uniform.
    let layout_cam = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        entries: std::slice::from_ref(&cam_entry),
        label: Some("Camera bind group layout"),
    });

    let cam = device.create_bind_group(&wgpu::BindGroupDescriptor {
        layout: &layout_cam,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: cam_buf.as_entire_binding(),
        }],
        label: Some("Camera bind group"),
    });

    let layout_cam_gauss = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        entries: &[
            cam_entry,
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    // The dynamic field indicates whether this buffer will change size or
                    // not. This is useful if we want to store an array of things in our uniforms.
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(CAM_BASIS_SIZE as _),
                },
                count: None,
            },
        ],
        label: Some("Camera gaussian bind group layout"),
    });

    let cam_gauss = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Gaussian camera bind group"),
        layout: &layout_cam_gauss,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                // resource: cam_buf_sep.as_entire_binding(),
                resource: cam_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: cam_basis_buf.as_entire_binding(),
            },
        ],
    });

    let layout_lighting = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: true }, // todo read-only?
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
        label: Some("Lighting bind group layout"),
    });

    let lighting = device.create_bind_group(&wgpu::BindGroupDescriptor {
        layout: &layout_lighting,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: lighting_buf.as_entire_binding(),
        }],
        label: Some("Lighting bind group"),
    });

    // todo: Don't create these (diffuse tex view, sampler every time. Pass as args.
    // We don't need to configure the texture view much, so let's
    // let wgpu define it.
    // let diffuse_bytes = include_bytes!("happy-tree.png");
    // let diffuse_bytes = [];
    // let diffuse_texture = wgpu::texture::Texture::from_bytes(&device, &queue, diffuse_bytes, "happy-tree.png").unwrap();
    //
    // let diffuse_texture_view = diffuse_texture.create_view(&wgpu::TextureViewDescriptor::default());
    // let diffuse_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
    //     address_mode_u: wgpu::AddressMode::ClampToEdge,
    //     address_mode_v: wgpu::AddressMode::ClampToEdge,
    //     address_mode_w: wgpu::AddressMode::ClampToEdge,
    //     mag_filter: wgpu::FilterMode::Linear,
    //     min_filter: wgpu::FilterMode::Nearest,
    //     mipmap_filter: wgpu::FilterMode::Nearest,
    //     ..Default::default()
    // });

    let layout_texture = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("egui_texture_bind_group_layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    multisampled: false,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::FRAGMENT,
                // This should match the filterable field of the
                // corresponding Texture entry above.
                ty: BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });

    // let texture = device.create_bind_group(
    //     &wgpu::BindGroupDescriptor {
    //         layout: &layout_texture,
    //         entries: &[
    //             wgpu::BindGroupEntry {
    //                 binding: 0,
    //                 resource: wgpu::BindingResource::TextureView(&diffuse_texture_view),
    //                 // resource: wgpu::BindingResource::TextureView(&[]), // todo?
    //             },
    //             wgpu::BindGroupEntry {
    //                 binding: 1,
    //                 resource: wgpu::BindingResource::Sampler(&diffuse_sampler),
    //             }
    //         ],
    //         label: Some("Texture bind group"),
    //     });

    BindGroupData {
        layout_cam,
        cam,
        layout_cam_gauss,
        cam_gauss,
        layout_lighting,
        lighting,
        _layout_texture: layout_texture,
        // texture
    }
}

/// Upload instance data, reusing the existing buffer via a queue write when the size is
/// unchanged (the common case when entities update without being added or removed), and
/// recreating the buffer only when the size differs.
fn upload_instance_data(device: &Device, queue: &Queue, buf: &mut Buffer, data: &[u8], name: &str) {
    if buf.size() == data.len() as u64 {
        if !data.is_empty() {
            queue.write_buffer(buf, 0, data);
        }
    } else {
        *buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some(name),
            contents: data,
            // COPY_DST allows us to copy updates into an existing buffer.
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
        });
    }
}
