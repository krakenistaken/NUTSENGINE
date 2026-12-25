use std::sync::Arc;

use glam::{Mat4, Vec2};
use nuts_core::{EntityId, ResolvedLight, ResolvedUiElement};
use winit::window::Window;

use crate::{
    BoneGizmoLine, CameraBasis, ColliderWireframe, EmitterWireframe, LightGizmoItem,
    OffscreenTarget, ParticleRenderBatch, RenderItem, SceneRenderer, TerrainDraw, WaterDraw,
    WorldUiCanvas,
};

/// Result of attempting to draw one frame to the swapchain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameStatus {
    /// The frame was encoded, submitted and presented.
    Presented,
    /// No frame was available (timeout or occluded window); try again later.
    Skipped,
    /// The swapchain was reconfigured; the frame should be retried next tick.
    Reconfigured,
    /// Surface validation failed; the frame was not rendered.
    ValidationError,
}

#[derive(Debug, thiserror::Error)]
pub enum RendererError {
    #[error("failed to create a window surface: {0}")]
    Surface(#[from] wgpu::CreateSurfaceError),
    #[error("no suitable GPU adapter was found: {0}")]
    Adapter(#[from] wgpu::RequestAdapterError),
    #[error("failed to create a GPU device: {0}")]
    Device(#[from] wgpu::RequestDeviceError),
    #[error("the window surface is not supported by the selected adapter")]
    UnsupportedSurface,
}

/// Owns the wgpu instance/device/swapchain and the egui paint renderer.
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub surface: wgpu::Surface<'static>,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub config: wgpu::SurfaceConfiguration,
    pub surface_format: wgpu::TextureFormat,
    pub egui_renderer: egui_wgpu::Renderer,
    /// Depth attachment reused by the standalone render path.
    standalone_depth: Option<StandaloneDepth>,
    window: Arc<Window>,
}

/// Depth buffer for drawing the game scene straight to the swapchain.
struct StandaloneDepth {
    width: u32,
    height: u32,
    view: wgpu::TextureView,
}

/// Preferred backend used when the process does not explicitly request one.
///
/// Windows defaults to DX12 rather than Vulkan. Vulkan's implicit layer scan
/// picks up third-party overlays (for example Medal, OBS or Steam) and can emit
/// loader errors when their manifests are stale. DX12 is the native backend on
/// Windows and avoids that noise; set `WGPU_BACKEND` to override the choice.
fn preferred_backends() -> wgpu::Backends {
    if let Ok(raw) = std::env::var("WGPU_BACKEND") {
        let mut backends = wgpu::Backends::empty();
        for part in raw.split(',') {
            match part.trim().to_ascii_lowercase().as_str() {
                "dx12" | "d3d12" => backends |= wgpu::Backends::DX12,
                "vulkan" | "vk" => backends |= wgpu::Backends::VULKAN,
                "metal" => backends |= wgpu::Backends::METAL,
                "gl" | "opengl" => backends |= wgpu::Backends::GL,
                "primary" => backends |= wgpu::Backends::PRIMARY,
                "secondary" => backends |= wgpu::Backends::SECONDARY,
                "all" => backends |= wgpu::Backends::all(),
                _ => {}
            }
        }
        if !backends.is_empty() {
            return backends;
        }
    }
    if cfg!(target_os = "windows") {
        wgpu::Backends::DX12
    } else {
        wgpu::Backends::PRIMARY
    }
}

/// Create an instance/surface/adapter pair, retrying with every backend if the
/// preferred backend is unavailable.
fn create_instance_and_adapter(
    window: Arc<Window>,
) -> Result<(wgpu::Instance, wgpu::Surface<'static>, wgpu::Adapter), RendererError> {
    let backends = preferred_backends();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let surface = instance.create_surface(window.clone())?;
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: Some(&surface),
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }));

    match adapter {
        Ok(adapter) => Ok((instance, surface, adapter)),
        Err(error) if backends != wgpu::Backends::all() => {
            log::warn!("No compatible {backends:?} adapter ({error}); retrying with all backends");
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
            let surface = instance.create_surface(window)?;
            let adapter =
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                }))?;
            Ok((instance, surface, adapter))
        }
        Err(error) => Err(error.into()),
    }
}

impl GpuContext {
    /// Create the GPU context for a winit window.
    pub fn new(window: Arc<Window>) -> Result<Self, RendererError> {
        let (instance, surface, adapter) = create_instance_and_adapter(window.clone())?;

        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("nuts_renderer::device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            }))?;

        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let mut config = surface
            .get_default_config(&adapter, width, height)
            .ok_or(RendererError::UnsupportedSurface)?;

        let capabilities = surface.get_capabilities(&adapter);
        let surface_format = capabilities
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .unwrap_or(config.format);

        config.format = surface_format;
        config.view_formats = vec![surface_format];
        config.desired_maximum_frame_latency = 2;
        surface.configure(&device, &config);

        let egui_renderer = egui_wgpu::Renderer::new(
            &device,
            surface_format,
            egui_wgpu::RendererOptions {
                msaa_samples: 1,
                depth_stencil_format: None,
                ..Default::default()
            },
        );

        let info = adapter.get_info();
        log::info!(
            "GPU ready: {} | {:?} | {:?} | surface {:?}",
            info.name,
            info.backend,
            info.device_type,
            surface_format
        );

        Ok(Self {
            instance,
            surface,
            adapter,
            device,
            queue,
            config,
            surface_format,
            egui_renderer,
            standalone_depth: None,
            window,
        })
    }

    /// Reconfigure the swapchain for a new physical window size.
    pub fn resize(&mut self, width: u32, height: u32) {
        let max = self.device.limits().max_texture_dimension_2d.max(1);
        let width = width.clamp(1, max);
        let height = height.clamp(1, max);
        if width == self.config.width && height == self.config.height {
            return;
        }

        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        log::debug!("Swapchain resized to {width}x{height}");
    }

    /// Request v-sync (`AutoVsync`) or uncapped presentation (`AutoNoVsync`).
    pub fn set_present_mode(&mut self, vsync: bool) {
        let present_mode = if vsync {
            wgpu::PresentMode::AutoVsync
        } else {
            wgpu::PresentMode::AutoNoVsync
        };
        if self.config.present_mode == present_mode {
            return;
        }
        self.config.present_mode = present_mode;
        self.surface.configure(&self.device, &self.config);
        log::info!("Present mode: {present_mode:?} (vsync {vsync})");
    }

    /// Render a game scene straight to the window surface, without egui.
    ///
    /// Used by the standalone player: no editor grid, selection outlines or
    /// collider overlays are drawn, and the swapchain is presented normally.
    /// The depth attachment is created on first use and resized with the
    /// surface. `SceneRenderer` must have been built with [`Self::surface_format`].
    pub fn render_standalone_scene(
        &mut self,
        scene_renderer: &mut SceneRenderer,
        view_proj: Mat4,
        camera: CameraBasis,
        camera_pos: glam::Vec3,
        items: &[RenderItem],
        terrains: &[TerrainDraw<'_>],
        waters: &[WaterDraw],
        lights: &[ResolvedLight],
        particles: &[ParticleRenderBatch],
        emitters: &[EmitterWireframe],
        viewport_size: Vec2,
        ui_elements: &[ResolvedUiElement],
        world_canvases: &[WorldUiCanvas],
        ui_selection: Option<EntityId>,
        ui_edit_mode: bool,
    ) -> FrameStatus {
        let (surface_texture, suboptimal) = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return FrameStatus::Skipped;
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.reconfigure_surface();
                return FrameStatus::Reconfigured;
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                self.recreate_surface();
                return FrameStatus::Reconfigured;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                log::warn!("Surface texture acquisition failed validation");
                return FrameStatus::ValidationError;
            }
        };

        let depth_view = ensure_standalone_depth(
            &self.device,
            &mut self.standalone_depth,
            self.config.width,
            self.config.height,
        );
        let surface_view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nuts-standalone-encoder"),
            });

        scene_renderer.render(
            &self.device,
            &self.queue,
            &mut encoder,
            &surface_view,
            &depth_view,
            view_proj,
            camera,
            camera_pos,
            false,
            items,
            terrains,
            waters,
            lights,
            &[],
            particles,
            emitters,
            &[],
            &[],
            false,
            viewport_size,
            ui_elements,
            world_canvases,
            ui_selection,
            ui_edit_mode,
        );

        self.queue.submit(std::iter::once(encoder.finish()));
        self.queue.present(surface_texture);

        if suboptimal {
            self.reconfigure_surface();
        }

        FrameStatus::Presented
    }

    /// Render the offscreen scene and the egui UI, then present the swapchain image.
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        scene_renderer: &mut SceneRenderer,
        offscreen: &OffscreenTarget,
        view_proj: &Mat4,
        camera: CameraBasis,
        camera_pos: glam::Vec3,
        show_grid: bool,
        items: &[RenderItem],
        terrains: &[TerrainDraw<'_>],
        waters: &[WaterDraw],
        lights: &[ResolvedLight],
        light_gizmos: &[LightGizmoItem],
        particles: &[ParticleRenderBatch],
        emitters: &[EmitterWireframe],
        colliders: &[ColliderWireframe],
        bones: &[BoneGizmoLine],
        show_colliders: bool,
        viewport_size: Vec2,
        ui_elements: &[ResolvedUiElement],
        world_canvases: &[WorldUiCanvas],
        ui_selection: Option<EntityId>,
        ui_edit_mode: bool,
        paint_jobs: &[egui::epaint::ClippedPrimitive],
        textures_delta: &mut egui::TexturesDelta,
        pixels_per_point: f32,
    ) -> FrameStatus {
        // Upload new egui textures before acquiring the swapchain image so a
        // skipped frame never loses the font atlas.
        for (id, image_deltas) in &textures_delta.set {
            for image_delta in image_deltas {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, *id, image_delta);
            }
        }
        textures_delta.set.clear();

        let (surface_texture, suboptimal) = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                self.release_textures(textures_delta);
                return FrameStatus::Skipped;
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.reconfigure_surface();
                self.release_textures(textures_delta);
                return FrameStatus::Reconfigured;
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                self.recreate_surface();
                self.release_textures(textures_delta);
                return FrameStatus::Reconfigured;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                log::warn!("Surface texture acquisition failed validation");
                self.release_textures(textures_delta);
                return FrameStatus::ValidationError;
            }
        };

        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point,
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nuts-frame-encoder"),
            });

        scene_renderer.render(
            &self.device,
            &self.queue,
            &mut encoder,
            offscreen.color_view(),
            offscreen.depth_view(),
            *view_proj,
            camera,
            camera_pos,
            show_grid,
            items,
            terrains,
            waters,
            lights,
            light_gizmos,
            particles,
            emitters,
            colliders,
            bones,
            show_colliders,
            viewport_size,
            ui_elements,
            world_canvases,
            ui_selection,
            ui_edit_mode,
        );

        let user_command_buffers = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            paint_jobs,
            &screen_descriptor,
        );

        let surface_view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        {
            let mut render_pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("nuts-egui-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &surface_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.025,
                                g: 0.028,
                                b: 0.036,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();

            self.egui_renderer
                .render(&mut render_pass, paint_jobs, &screen_descriptor);
        }
        drop(surface_view);

        let command_buffers = user_command_buffers
            .into_iter()
            .chain(std::iter::once(encoder.finish()));
        self.queue.submit(command_buffers);
        self.queue.present(surface_texture);

        self.release_textures(textures_delta);

        if suboptimal {
            self.reconfigure_surface();
        }

        FrameStatus::Presented
    }

    /// Clear an offscreen target to a solid color without touching the 3D pipelines.
    pub fn clear_offscreen(&mut self, offscreen: &OffscreenTarget, color: [f64; 4]) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nuts-clear-offscreen-encoder"),
            });
        {
            let _render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("nuts-clear-offscreen-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: offscreen.color_view(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: color[0],
                            g: color[1],
                            b: color[2],
                            a: color[3],
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Render a clean game view into an isolated offscreen target.
    ///
    /// This is the editor's `Game` tab counterpart to the standalone player:
    /// no editor grid, selection, collider, light, camera or skeleton helpers.
    #[allow(clippy::too_many_arguments)]
    pub fn render_game_view(
        &mut self,
        scene_renderer: &mut SceneRenderer,
        offscreen: &OffscreenTarget,
        view_proj: Mat4,
        camera: CameraBasis,
        camera_pos: glam::Vec3,
        items: &[RenderItem],
        terrains: &[TerrainDraw<'_>],
        waters: &[WaterDraw],
        lights: &[ResolvedLight],
        particles: &[ParticleRenderBatch],
        viewport_size: Vec2,
        ui_elements: &[ResolvedUiElement],
        world_canvases: &[WorldUiCanvas],
    ) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nuts-game-view-encoder"),
            });
        scene_renderer.render(
            &self.device,
            &self.queue,
            &mut encoder,
            offscreen.color_view(),
            offscreen.depth_view(),
            view_proj,
            camera,
            camera_pos,
            false,
            items,
            terrains,
            waters,
            lights,
            &[],
            particles,
            &[],
            &[],
            &[],
            false,
            viewport_size,
            ui_elements,
            world_canvases,
            None,
            false,
        );
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Render a scene-only frame into an offscreen target without presenting.
    ///
    /// Used by editor panels such as the Animation Editor that need their own
    /// isolated viewport while the main editor frame continues to render.
    #[allow(clippy::too_many_arguments)]
    pub fn render_scene_offscreen(
        &mut self,
        scene_renderer: &mut SceneRenderer,
        offscreen: &OffscreenTarget,
        view_proj: Mat4,
        camera: CameraBasis,
        camera_pos: glam::Vec3,
        items: &[RenderItem],
        lights: &[ResolvedLight],
        bones: &[BoneGizmoLine],
        viewport_size: Vec2,
    ) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nuts-animation-editor-encoder"),
            });
        scene_renderer.render(
            &self.device,
            &self.queue,
            &mut encoder,
            offscreen.color_view(),
            offscreen.depth_view(),
            view_proj,
            camera,
            camera_pos,
            false,
            items,
            &[],
            &[],
            lights,
            &[],
            &[],
            &[],
            &[],
            bones,
            false,
            viewport_size,
            &[],
            &[],
            None,
            false,
        );
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Render only the egui UI over a cleared swapchain image.
    ///
    /// Used by utilities such as NutHub that do not need a 3D scene render pass.
    pub fn render_egui_frame(
        &mut self,
        paint_jobs: &[egui::epaint::ClippedPrimitive],
        textures_delta: &mut egui::TexturesDelta,
        pixels_per_point: f32,
    ) -> FrameStatus {
        for (id, image_deltas) in &textures_delta.set {
            for image_delta in image_deltas {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, *id, image_delta);
            }
        }
        textures_delta.set.clear();

        let (surface_texture, suboptimal) = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                self.release_textures(textures_delta);
                return FrameStatus::Skipped;
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.reconfigure_surface();
                self.release_textures(textures_delta);
                return FrameStatus::Reconfigured;
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                self.recreate_surface();
                self.release_textures(textures_delta);
                return FrameStatus::Reconfigured;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                log::warn!("Surface texture acquisition failed validation");
                self.release_textures(textures_delta);
                return FrameStatus::ValidationError;
            }
        };

        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point,
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nuts-hub-encoder"),
            });
        let user_command_buffers = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            paint_jobs,
            &screen_descriptor,
        );

        let surface_view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        {
            let mut render_pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("nuts-hub-egui-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &surface_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.020,
                                g: 0.022,
                                b: 0.030,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();
            self.egui_renderer
                .render(&mut render_pass, paint_jobs, &screen_descriptor);
        }
        drop(surface_view);

        let command_buffers = user_command_buffers
            .into_iter()
            .chain(std::iter::once(encoder.finish()));
        self.queue.submit(command_buffers);
        self.queue.present(surface_texture);
        self.release_textures(textures_delta);

        if suboptimal {
            self.reconfigure_surface();
        }
        FrameStatus::Presented
    }

    /// Apply queued texture frees and mark the egui delta as fully handled.
    fn release_textures(&mut self, textures_delta: &mut egui::TexturesDelta) {
        for texture_id in &textures_delta.free {
            self.egui_renderer.free_texture(texture_id);
        }
        textures_delta.clear();
    }

    fn reconfigure_surface(&mut self) {
        self.surface.configure(&self.device, &self.config);
    }

    fn recreate_surface(&mut self) {
        match self.instance.create_surface(self.window.clone()) {
            Ok(surface) => {
                self.surface = surface;
                self.surface.configure(&self.device, &self.config);
                log::info!("Recreated the window surface after it was lost");
            }
            Err(error) => {
                log::error!("Failed to recreate window surface: {error}");
            }
        }
    }
}

/// Create or resize the standalone depth buffer and return a view of it.
fn ensure_standalone_depth(
    device: &wgpu::Device,
    depth: &mut Option<StandaloneDepth>,
    width: u32,
    height: u32,
) -> wgpu::TextureView {
    let stale = depth
        .as_ref()
        .map(|existing| existing.width != width || existing.height != height)
        .unwrap_or(true);

    if stale {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nuts-standalone-depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::offscreen::DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        *depth = Some(StandaloneDepth {
            width,
            height,
            view,
        });
        log::debug!("Created standalone depth buffer {width}x{height}");
    }

    depth
        .as_ref()
        .map(|existing| existing.view.clone())
        .expect("standalone depth was just created")
}
