//! Windowed standalone game loop: physics, scripts and direct presentation.
//!
//! The window is a pure game view. No egui, grid, selection outline, collider
//! wireframe or editor controls are drawn; the scene is rendered straight to
//! the swapchain from the scene's main camera.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use glam::Vec2;
use nuts_core::{
    load_character_cached, CanvasRenderMode, CharacterComponent, EntityId, InputState,
    MaterialAsset, MeshRenderer, MouseButton as InputMouseButton, ParticleEmitter, PrimitiveKind,
    ResolvedUiElement, Scene, UiCanvas, WorldTransform,
};
use nuts_renderer::{
    CameraBasis, FrameStatus, GpuContext, OffscreenTarget, ParticleRenderBatch, RenderItem,
    RenderedParticle, SceneRenderer, TerrainDraw, WaterDraw, WorldUiCanvas,
};
use nuts_scripting::ScriptRuntime;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton as WinitMouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::{print_logs, ProjectContext, FIXED_DELTA};

/// Open the standalone game window and run until it is closed.
pub fn run(project: ProjectContext) -> Result<(), Box<dyn std::error::Error>> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = GameApp::new(project)?;
    event_loop.run_app(&mut app)?;
    Ok(())
}

/// Minimal game runtime state: scene, scripts, input and GPU presentation.
struct GameApp {
    manifest: nuts_core::GameManifest,
    root: PathBuf,
    scene_path: PathBuf,
    scene: Scene,
    runtime: ScriptRuntime,
    input: InputState,
    window: Option<Arc<Window>>,
    gpu: Option<GpuContext>,
    scene_renderer: Option<SceneRenderer>,
    last_cursor: Option<winit::dpi::PhysicalPosition<f64>>,
    last_tick: Option<Instant>,
    applied_cursor_locked: bool,
    applied_cursor_visible: bool,
    occluded: bool,
    minimized: bool,
}

impl GameApp {
    fn new(project: ProjectContext) -> Result<Self, String> {
        let scene_path = project.scene_path();
        let mut scene = crate::load_scene(&scene_path)?;
        scene.update_world_transforms();
        scene.start_character_animations();

        let mut runtime = ScriptRuntime::new();
        runtime.set_scene_name(scene_display_name(&scene_path));
        let input = InputState::new();
        print_logs(runtime.start(&mut scene, &input));

        log::info!(
            "Opening '{}' v{}",
            project.manifest.product_name,
            project.manifest.version
        );

        Ok(Self {
            manifest: project.manifest,
            root: project.root,
            scene_path,
            scene,
            runtime,
            input,
            window: None,
            gpu: None,
            scene_renderer: None,
            last_cursor: None,
            last_tick: None,
            applied_cursor_locked: false,
            applied_cursor_visible: true,
            occluded: false,
            minimized: false,
        })
    }

    fn apply_cursor_state(&mut self) {
        let locked = self.runtime.cursor_locked();
        let visible = self.runtime.cursor_visible();
        let Some(window) = self.window.clone() else {
            self.applied_cursor_locked = locked;
            self.applied_cursor_visible = visible;
            return;
        };
        if self.applied_cursor_locked != locked {
            let result = if locked {
                window
                    .set_cursor_grab(winit::window::CursorGrabMode::Locked)
                    .or_else(|_| window.set_cursor_grab(winit::window::CursorGrabMode::Confined))
            } else {
                window.set_cursor_grab(winit::window::CursorGrabMode::None)
            };
            if result.is_ok() {
                self.applied_cursor_locked = locked;
            }
        }
        if self.applied_cursor_visible != visible {
            window.set_cursor_visible(visible);
            self.applied_cursor_visible = visible;
        }
    }

    fn apply_scene_request(&mut self) -> bool {
        let Some(request) = self.runtime.take_scene_request() else {
            return false;
        };
        let path = match request {
            nuts_scripting::SceneRequest::Load(path) => {
                let path = Path::new(&path);
                if path.is_absolute() {
                    path.to_path_buf()
                } else {
                    self.root.join(path)
                }
            }
            nuts_scripting::SceneRequest::Reload => self.scene_path.clone(),
        };
        let mut scene = match crate::load_scene(&path) {
            Ok(scene) => scene,
            Err(error) => {
                log::error!("Runtime scene load failed: {error}");
                return false;
            }
        };
        scene.update_world_transforms();
        let mut runtime = ScriptRuntime::new();
        runtime.set_scene_name(scene_display_name(&path));
        runtime.set_viewport_size(
            self.window
                .as_ref()
                .map(|window| window.inner_size().width.max(1) as f32)
                .unwrap_or(1280.0),
            self.window
                .as_ref()
                .map(|window| window.inner_size().height.max(1) as f32)
                .unwrap_or(720.0),
        );
        print_logs(runtime.start(&mut scene, &self.input));
        self.scene = scene;
        self.runtime = runtime;
        self.scene_path = path;
        self.input.clear();
        self.last_cursor = None;
        self.last_tick = Some(Instant::now());
        if let Some(renderer) = self.scene_renderer.as_mut() {
            renderer.clear_terrain_cache();
        }
        self.apply_cursor_state();
        true
    }

    /// Simulate one frame, then draw the scene from the resolved main camera.
    fn redraw(&mut self) {
        if self.minimized || self.occluded {
            return;
        }
        let Some(window) = self.window.clone() else {
            return;
        };

        let now = Instant::now();
        let dt = self
            .last_tick
            .map(|last| {
                now.duration_since(last)
                    .as_secs_f32()
                    .clamp(1.0 / 1000.0, 0.1)
            })
            .unwrap_or(FIXED_DELTA);
        self.last_tick = Some(now);

        let window_size = window.inner_size();
        let viewport_size = Vec2::new(window_size.width as f32, window_size.height as f32);
        self.runtime
            .set_viewport_size(viewport_size.x.max(1.0), viewport_size.y.max(1.0));
        let sim_dt = self.runtime.scaled_delta(dt);

        // Fixed callbacks enqueue forces before the scaled physics step;
        // contacts are delivered next, then per-frame update callbacks run.
        let mut logs = self
            .runtime
            .fixed_update(&mut self.scene, &self.input, sim_dt);
        let gravity = self.scene.environment.gravity_vec3();
        let events = if sim_dt > 0.0 {
            self.scene.step_physics(sim_dt, gravity)
        } else {
            Vec::new()
        };
        logs.extend(
            self.runtime
                .dispatch_collisions(&mut self.scene, &self.input, &events),
        );
        let cursor = self
            .last_cursor
            .map(|position| Vec2::new(position.x as f32, position.y as f32));
        let ui_events = self.scene.step_ui_interaction(
            viewport_size,
            cursor,
            self.input.is_mouse_button_down(InputMouseButton::Left),
            self.input.was_mouse_button_pressed(InputMouseButton::Left),
            self.input.was_mouse_button_released(InputMouseButton::Left),
        );
        logs.extend(
            self.runtime
                .dispatch_ui_events(&mut self.scene, &self.input, &ui_events),
        );
        logs.extend(self.runtime.update(&mut self.scene, &self.input, dt));
        let animation_events = self.scene.step_animators(sim_dt);
        self.scene.step_characters(sim_dt);
        self.scene.step_particles(sim_dt, None);
        self.scene.update_world_transforms();
        logs.extend(
            self.runtime
                .dispatch_animation_events(&mut self.scene, &animation_events),
        );
        logs.extend(
            self.runtime
                .late_update(&mut self.scene, &self.input, sim_dt),
        );
        self.input.end_frame();
        self.apply_scene_request();
        self.apply_cursor_state();
        print_logs(logs);

        let camera = self.scene.resolve_main_camera();
        let aspect = viewport_size.x / viewport_size.y.max(1.0);
        let view_proj = camera.view_proj(aspect);
        let items = render_items(&self.scene);
        let terrains = terrain_draws(&self.scene);
        let waters = water_draws(&self.scene);
        let particles = particle_batches(&self.scene);
        let lights = self.scene.collect_active_lights_for_camera(
            camera.position,
            Some(&nuts_core::Frustum::from_view_proj(view_proj)),
        );
        let camera_basis = CameraBasis::from_camera(&camera);
        let ui_elements = screen_ui_elements(&self.scene, viewport_size);
        let world_canvases = world_ui_canvases(&self.scene);

        let render_settings = self.scene.environment;
        let post_process = self.scene.active_post_process(camera.position);
        let debug_lines = self.runtime.debug_lines();
        let (Some(gpu), Some(scene_renderer)) = (self.gpu.as_mut(), self.scene_renderer.as_mut())
        else {
            return;
        };
        scene_renderer.set_environment_settings(render_settings);
        scene_renderer.set_post_process(post_process);
        scene_renderer.set_debug_lines(debug_lines);
        match gpu.render_standalone_scene(
            scene_renderer,
            view_proj,
            camera_basis,
            camera.position,
            &items,
            &terrains,
            &waters,
            &lights,
            &particles,
            &[],
            viewport_size,
            &ui_elements,
            &world_canvases,
            None,
            false,
        ) {
            FrameStatus::ValidationError => {
                log::warn!("Frame skipped: surface texture validation failed");
            }
            FrameStatus::Reconfigured => {
                log::info!("Swapchain reconfigured after a surface change");
            }
            FrameStatus::Presented | FrameStatus::Skipped => {}
        }

        window.request_redraw();
    }
}

impl ApplicationHandler for GameApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let (width, height) = self.manifest.window_size();
        let attributes = Window::default_attributes()
            .with_title(format!(
                "{} v{}",
                self.manifest.product_name, self.manifest.version
            ))
            .with_inner_size(LogicalSize::new(f64::from(width), f64::from(height)))
            .with_resizable(true);

        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(error) => {
                log::error!("Failed to create the game window: {error}");
                event_loop.exit();
                return;
            }
        };

        let mut gpu = match GpuContext::new(window.clone()) {
            Ok(gpu) => gpu,
            Err(error) => {
                log::error!("Failed to initialize the GPU renderer: {error}");
                event_loop.exit();
                return;
            }
        };
        gpu.set_present_mode(self.manifest.vsync);

        // The standalone path renders directly to the swapchain, so the scene
        // pipelines must target the surface format rather than the editor's
        // offscreen format.
        let scene_renderer = SceneRenderer::new(
            &gpu.device,
            &gpu.queue,
            gpu.surface_format,
            OffscreenTarget::DEPTH_FORMAT,
        );

        log::info!(
            "Game window ready: {}x{} | surface {:?} | renderer {}",
            gpu.config.width,
            gpu.config.height,
            gpu.surface_format,
            nuts_renderer::BACKEND
        );
        log::info!("Scene shader: {}", SceneRenderer::SHADER_PATH);

        let size = window.inner_size();
        self.runtime
            .set_viewport_size(size.width.max(1) as f32, size.height.max(1) as f32);
        self.window = Some(window);
        self.gpu = Some(gpu);
        self.scene_renderer = Some(scene_renderer);
        self.last_tick = Some(Instant::now());
        self.apply_cursor_state();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(window) = self.window.clone() else {
            event_loop.exit();
            return;
        };
        if window.id() != window_id {
            return;
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                self.minimized = size.width == 0 || size.height == 0;
                if !self.minimized {
                    if let Some(gpu) = self.gpu.as_mut() {
                        gpu.resize(size.width, size.height);
                    }
                    window.request_redraw();
                }
            }
            WindowEvent::Occluded(occluded) => {
                self.occluded = occluded;
                if !occluded {
                    window.request_redraw();
                }
            }
            WindowEvent::Focused(false) => {
                self.input.clear();
                self.last_cursor = None;
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                let escape = event.physical_key == PhysicalKey::Code(KeyCode::Escape)
                    || matches!(
                        &event.logical_key,
                        winit::keyboard::Key::Named(winit::keyboard::NamedKey::Escape)
                    );
                if pressed && escape {
                    self.runtime.set_cursor_locked(false);
                    self.apply_cursor_state();
                    log::info!("Escape pressed - closing the game window");
                    event_loop.exit();
                    return;
                }
                if let Some(name) = physical_key_name(&event.physical_key) {
                    log::debug!("Key {name} {}", if pressed { "down" } else { "up" });
                    self.input.set_key_down(name, pressed);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                self.input
                    .set_mouse_button(input_mouse_button(button), state == ElementState::Pressed);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                self.input.add_mouse_wheel(input_wheel_delta(&delta));
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(last) = self.last_cursor {
                    self.input.add_mouse_delta(Vec2::new(
                        (position.x - last.x) as f32,
                        (position.y - last.y) as f32,
                    ));
                }
                self.last_cursor = Some(position);
            }
            WindowEvent::CursorLeft { .. } => {
                self.last_cursor = None;
            }
            WindowEvent::RedrawRequested => {
                self.redraw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if self.minimized || self.occluded {
            return;
        }
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.runtime.set_cursor_locked(false);
        self.runtime.set_cursor_visible(true);
        self.apply_cursor_state();
    }
}

fn screen_ui_elements(scene: &Scene, viewport_size: Vec2) -> Vec<ResolvedUiElement> {
    let canvas_modes: Vec<(EntityId, CanvasRenderMode)> = scene
        .world()
        .query::<(&EntityId, &UiCanvas)>()
        .iter()
        .map(|(id, canvas)| (*id, canvas.render_mode))
        .collect();
    scene
        .resolve_ui_layout(viewport_size)
        .into_iter()
        .filter(|element| {
            scene.is_entity_active(element.entity_id)
                && scene.is_entity_active(element.canvas_id)
                && canvas_modes.iter().any(|(id, mode)| {
                    *id == element.canvas_id && *mode != CanvasRenderMode::WorldSpace
                })
        })
        .collect()
}

fn world_ui_canvases(scene: &Scene) -> Vec<WorldUiCanvas> {
    let mut canvases: Vec<(EntityId, UiCanvas)> = scene
        .world()
        .query::<(&EntityId, &UiCanvas)>()
        .iter()
        .filter(|(id, canvas)| {
            canvas.enabled
                && canvas.render_mode == CanvasRenderMode::WorldSpace
                && scene.is_entity_active(**id)
        })
        .map(|(id, canvas)| (*id, (*canvas).clone()))
        .collect();
    canvases.sort_by_key(|(id, canvas)| (canvas.sorting_order, *id));
    canvases
        .into_iter()
        .map(|(id, canvas)| {
            let elements = scene
                .resolve_ui_layout(canvas.reference_resolution)
                .into_iter()
                .filter(|element| element.canvas_id == id)
                .collect();
            WorldUiCanvas {
                canvas_id: id,
                world_matrix: scene.canvas_world_matrix(id),
                reference_size: canvas.reference_resolution,
                elements,
                show_frame: false,
            }
        })
        .collect()
}

/// Build render items without selection outlines (nothing is "selected" in a game).
fn terrain_draws(scene: &Scene) -> Vec<TerrainDraw<'_>> {
    nuts_renderer::collect_terrain_draws(scene, false)
}

fn water_draws(scene: &Scene) -> Vec<WaterDraw> {
    let world = scene.world();
    let mut draws = Vec::new();
    for id in scene.entity_ids() {
        if !scene.is_entity_active(id) {
            continue;
        }
        let Some(entity) = scene.find_by_id(id) else {
            continue;
        };
        let Ok(water) = world.get::<&nuts_core::WaterComponent>(entity) else {
            continue;
        };
        if !water.enabled {
            continue;
        }
        let Ok(world_transform) = world.get::<&WorldTransform>(entity) else {
            continue;
        };
        draws.push(WaterDraw {
            entity_id: id,
            world_matrix: world_transform.0,
            water: *water,
        });
    }
    draws.sort_by_key(|draw| draw.entity_id);
    draws
}

fn render_items(scene: &Scene) -> Vec<RenderItem> {
    let mut items: Vec<(EntityId, RenderItem)> = scene
        .world()
        .query::<(&EntityId, &MeshRenderer, &WorldTransform)>()
        .iter()
        .filter(|(id, mesh, _)| mesh.visible && scene.is_entity_active(**id))
        .map(|(id, mesh, world)| {
            let material = mesh.resolve_material(std::path::Path::new("."));
            let item = RenderItem::from_material(world.0, mesh.primitive, &material)
                .with_mesh(mesh.mesh_path.clone());
            (*id, item)
        })
        .collect();
    for (id, character, world) in scene
        .world()
        .query::<(&EntityId, &CharacterComponent, &WorldTransform)>()
        .iter()
    {
        if !scene.is_entity_active(*id) {
            continue;
        }
        let Ok(asset) = load_character_cached(std::path::Path::new("."), &character.character_path)
        else {
            continue;
        };
        let pose = if character.current_local_pose.len() == asset.skeleton.bones.len() {
            character.current_local_pose.clone()
        } else if character.playing {
            asset.pose_for_component(character, character.current_time)
        } else {
            asset.skeleton.bind_pose_local_transforms()
        };
        let material_path = character
            .material_override
            .as_deref()
            .or(asset.material_path.as_deref());
        let material = material_path
            .and_then(|path| MaterialAsset::load_from_file(std::path::Path::new(path)).ok())
            .unwrap_or_default();
        let skin_matrices = Arc::new(asset.skeleton.compute_skinning_matrices(&pose));
        let mut item = RenderItem::from_material(world.0, PrimitiveKind::Cube, &material);
        item.character_asset = Some(asset);
        item.skin_matrices = Some(skin_matrices);
        item.character_id = Some(id.0);
        item.character_path = Some(character.character_path.clone());
        items.push((*id, item));
    }
    items.sort_by_key(|(id, _)| *id);
    items.into_iter().map(|(_, item)| item).collect()
}

fn particle_batches(scene: &Scene) -> Vec<ParticleRenderBatch> {
    let mut emitters: Vec<(EntityId, ParticleEmitter)> = scene
        .world()
        .query::<(&EntityId, &ParticleEmitter)>()
        .iter()
        .filter(|(id, _)| scene.is_entity_active(**id))
        .map(|(id, emitter)| (*id, emitter.clone()))
        .collect();
    emitters.sort_by_key(|(id, _)| *id);

    emitters
        .into_iter()
        .filter_map(|(id, emitter)| {
            let pool = scene.particle_pool(id)?;
            if pool.is_empty() {
                return None;
            }
            let particles = pool
                .iter()
                .map(|particle| {
                    let sample = emitter.config.render_particle(particle);
                    RenderedParticle {
                        world_pos: sample.world_pos,
                        velocity: sample.velocity,
                        size: sample.size,
                        rotation_deg: sample.rotation_deg,
                        color: sample.color,
                        uv_rect: sample.uv_rect,
                    }
                })
                .collect();
            Some(ParticleRenderBatch {
                blend_mode: emitter.config.renderer.blend_mode,
                render_mode: emitter.config.renderer.render_mode.clone(),
                texture_path: emitter.config.renderer.texture_path.clone(),
                particles,
            })
        })
        .collect()
}

/// Map winit physical keys to the uppercase names used by [`InputState`].
fn scene_display_name(path: &Path) -> String {
    path.file_stem()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .unwrap_or("Untitled Scene")
        .to_owned()
}

fn physical_key_name(key: &PhysicalKey) -> Option<String> {
    let PhysicalKey::Code(code) = key else {
        return None;
    };
    let raw = format!("{code:?}");
    let name = match raw.as_str() {
        "ArrowUp" => "UP".to_owned(),
        "ArrowDown" => "DOWN".to_owned(),
        "ArrowLeft" => "LEFT".to_owned(),
        "ArrowRight" => "RIGHT".to_owned(),
        "Space" => "SPACE".to_owned(),
        "ShiftLeft" | "ShiftRight" => "SHIFT".to_owned(),
        "ControlLeft" | "ControlRight" => "CONTROL".to_owned(),
        "AltLeft" | "AltRight" => "ALT".to_owned(),
        "SuperLeft" | "SuperRight" => "SUPER".to_owned(),
        _ => raw
            .strip_prefix("Key")
            .or_else(|| raw.strip_prefix("Digit"))
            .unwrap_or(&raw)
            .to_ascii_uppercase(),
    };
    Some(name)
}

/// Map winit mouse buttons to the engine's input enum.
fn input_mouse_button(button: WinitMouseButton) -> InputMouseButton {
    match button {
        WinitMouseButton::Left => InputMouseButton::Left,
        WinitMouseButton::Right => InputMouseButton::Right,
        WinitMouseButton::Middle => InputMouseButton::Middle,
        WinitMouseButton::Back => InputMouseButton::Back,
        WinitMouseButton::Forward => InputMouseButton::Forward,
        WinitMouseButton::Other(index) => InputMouseButton::Other(index),
    }
}

fn input_wheel_delta(delta: &MouseScrollDelta) -> Vec2 {
    match delta {
        MouseScrollDelta::LineDelta(x, y) => Vec2::new(*x, *y),
        MouseScrollDelta::PixelDelta(position) => Vec2::new(position.x as f32, position.y as f32),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_keys_map_to_script_names() {
        assert_eq!(
            physical_key_name(&PhysicalKey::Code(KeyCode::KeyD)).as_deref(),
            Some("D")
        );
        assert_eq!(
            physical_key_name(&PhysicalKey::Code(KeyCode::Digit1)).as_deref(),
            Some("1")
        );
        assert_eq!(
            physical_key_name(&PhysicalKey::Code(KeyCode::Space)).as_deref(),
            Some("SPACE")
        );
        assert_eq!(
            physical_key_name(&PhysicalKey::Code(KeyCode::ArrowLeft)).as_deref(),
            Some("LEFT")
        );
    }
}
