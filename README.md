# NUTSSTUDIO

NUTSSTUDIO is a cross-platform 2D/3D game engine and editor written in Rust.

The engine ships a clean-slate UE5-style 3D dynamic-mesh terrain system:
continuous triangle sculpting on an `FDynamicMesh3`-style indexed mesh, local
split/collapse/flip/relax remeshing, a triangle spatial hash for fast raycasts,
exact sphere-vs-triangle rigidbody collision, and triplanar four-layer PBR
painting with live triangle wireframes. The editor now includes a built-in
Lua Script IDE with multi-provider AI coding assistance, project-wide file tools,
dynamic model pricing and live USD chat cost tracking. The rest of the engine is unchanged:
stable scene/entity IDs, hierarchy transforms, PBR materials and normal maps,
lighting, physics, particles, characters, UI, scripting, asset importing and
build/export tooling remain. Characters stay on their bind pose in edit mode by default and
start their selected/default animation on Play; Lua can trigger named takes with
smooth crossfades, and one-shot actions automatically resume the previous
locomotion.
This builds on Phase 19's granular lighting/shadow/IBL and Lua
`QualitySettings` API, Phase 18C's cached FBX characters and GPU bone
palettes, Phase 13 Rigidbody physics, Phase 12 `.nutmat` PBR materials,
tangent-space normal mapping, dynamic multi-light rendering, particles,
NutHub, the standalone player/build pipeline, editor gizmos and the sandboxed
Lua 5.4 runtime.

Phase 18A adds an FBX import pipeline: static FBX files become native 3D models,
rigged FBX files become `.nutchar` characters with skeletons, skin weights and
animation takes, and every import generates a matching `.nutmat` PBR material.
Characters use cached `Arc<CharacterAsset>` data and hardware GPU vertex
skinning with four influences per vertex, PBR/shadow rendering, X-Ray bone
helpers and an Inspector animation manager.

Phase 18B adds an isolated Animation Editor dock tab with its own offscreen
viewport and orbit camera. It provides click-to-select 3D bones, W/E/R pose
gizmos, live local bone transform fields, a scrubbable dope-sheet timeline,
K keying, Delete/Backspace key removal, and clip creation/duplication/renaming.

Phase 18C removes the per-frame character bottlenecks: `.nutchar` files are
parsed at most once into a shared in-memory cache, rest-pose vertices and
indices upload to VRAM once, bone matrices stream through a preallocated GPU
palette, and viewport character picking uses an inflated local AABB instead of
CPU triangle deformation.

Phase 30 cleans up the editor UI: component cards use aligned two-column
property rows with reset/remove actions in their headers, the unselected
Inspector is split into World & Lighting, Editor Camera and Stats tabs, the
Scene viewport uses a single-line toolbar with an optional Stats overlay, and
the Assets, Script IDE, AI Agent and Animation Editor toolbars are compact
and free of missing-glyph icons.

Phase 31 adds Unity-style animation state machines. Characters can use a
serializable `.nutanim` controller with parameters, layers, 1D blend trees,
smooth crossfades, bone-masked upper-body layers, Any State transitions and
animation events. A dedicated Animator dock tab edits the graph visually:
parameters and layers on the left, a pannable/zoomable node canvas in the
middle, and a state/transition inspector on the right. Lua scripts drive
controllers through `nuts.get_animator(id)` / `Entity:GetComponent("Animator")`,
`SetFloat`/`SetBool`/`SetTrigger`/`Play`/`CrossFade`, and receive
`on_animation_event(id, event_name)` callbacks. Scenes without an Animator
component keep using the existing `CharacterComponent` and
`nuts.play_animation` path unchanged.

Phase 32 adds mobile-friendly rendering and water. Directional shadows now use
up to three texel-snapped cascades with configurable split lambda, smooth
cascade blending and an optional green/yellow/blue debug tint. A
half-resolution dual-Kawase bloom chain (prefilter, downsample, tent upsample)
runs before the final HDR resolve, so screen-space UI, editor gizmos and
selection outlines stay crisp and never bloom. The scene and water shaders
write linear HDR to `Rgba16Float`; exposure, tonemapping, contrast, saturation
and bloom compositing happen once in the post pass. A new `WaterComponent`
renders a subdivided Gerstner-wave surface with depth-based color, shoreline
foam, refraction, sky/sun reflections and ripple normals over dynamic-mesh terrain.
Every CSM, bloom and water property is editable in the Inspector, exposed
through Lua `QualitySettings` / `Entity:GetComponent("Water")`, and stored
with serde defaults so older scenes keep loading.

Phase 33 redesigns terrain sculpting around live surface tracking and a compact
Unity-style inspector. Add and Carve now raycast the terrain every frame during
a left-button drag, rotate and smooth the brush to the normal they actually hit,
keep the brush centred on the real surface point, and gate a stationary pointer
so holding still does not climb the camera ray. Flatten locks its plane at
mouse-down and keeps that plane for the whole drag, even when the cursor crosses
bumps or walls. New vertical Terrain tools add Raise/Lower, Set Height with
Shift+Click sampling, Smooth Height, one-shot Stamp and Paint Holes with Shift
restore. The Inspector is now a compact four-tab card (`Terrain`, `3D Sculpt`,
`Paint`, `Foliage`) with per-category tool memory, two-column rows, 30 x 30 brush
thumbnails, 52 x 52 layer swatches, searchable Albedo/Normal Map asset pickers,
AI normal generation, a Foliage prototype list and a collapsed Terrain Settings
footer. New fields are serde-defaulted so older scenes keep loading.

Phase 36 replaces the earlier terrain backend with a UE5-style
`DynamicMesh` triangle sculpting engine. The starter terrain is a flat 64 x 64 m
indexed mesh with 64 x 64 quads (8,192 triangles) and marked boundary vertices.
SculptN, SculptV, Inflate, Move, Smooth, Flatten and Pinch displace shared mesh
vertices with an area-weighted stamp normal and cubic falloff; Shift inverts
SculptN. Vertical Raise/Lower, Set Height and Stamp retain the landscape
workflow, while Paint Layer and Paint/Erase Mesh write four per-vertex material
weights and scatter instances. Every live sculpt stamp can split long edges,
collapse short interior edges with link/normal guards, flip sliver edges and
tangentially relax the touched region toward `Detail Size`. A triangle spatial
hash grid accelerates camera-ray picks and exact sphere-vs-triangle physics;
the renderer keeps one growing indexed GPU buffer pair per terrain and shades it
with four-layer triplanar PBR. The Inspector keeps the four-tab layout and adds
Dynamic Remesh, Detail Size, Max Triangles and Wireframe controls plus live mesh
stats, Remesh Now and Reset Flat. All new fields are serde-defaulted.

## Documentation

- [NUTSSTUDIO Game Developer Guide (PDF)](docs/NUTSSTUDIO_Game_Developer_Guide.pdf) - a short introduction to the engine, editor workflow, Lua scripting, Rigidbody mechanics, graphics and performance settings, recipes and API reference.
- [Editable HTML source](docs/NUTSSTUDIO_Game_Developer_Guide.html) for the same guide.

## Workspace

| Crate | Type | Purpose |
| --- | --- | --- |
| `nuts_core` | library | Scenes, stable entity IDs, hierarchy transforms, components, input state, RON persistence, cameras, viewport ray picking, 100 × granular `EnvironmentSettings`, camera-aware importance-culled directional/point/spot lights, `.nutmat` PBR materials, tangent-space normal maps, a local multi-scale normal-map generator, UE5-style `DynamicMesh` triangle terrain with `SculptN`/`SculptV`/Inflate/Move/Smooth/Flatten/Pinch tools, vertical Raise/Lower, Set Height and Stamp, split/collapse/flip/relax local remeshing, a triangle spatial hash for raycasts and exact sphere-vs-triangle physics, four-layer vertex paint, procedural and PNG-mask custom brushes, triplanar UVs, the deterministic physics solver with ForceMode/CCD/6-DOF constraints/contact lifecycles, the game manifest / bundle exporter, freeform asset folders, Wavefront OBJ loading with tangents, ASCII/binary FBX import, `.nutchar` skeletons, skinned meshes and animation clips, plus a multi-provider AI agent client with dynamic model discovery, file tools, engine-native scene ECS tools, a project symbol map, automatic five-frame headless Lua sandbox verification, universal XML tool calls, a self-finalizing tool loop with duplicate-call detection and exact USD cost tracking, plus `.nutanim` animation state machines with 1D blend trees, bone-masked layers, crossfades and animation events, `WaterComponent` serialization with CPU Gerstner height/normal sampling, and CSM split/frustum-corner/texel-snap helpers |
| `nuts_renderer` | library | wgpu setup, direct native 2K/4K GPU texture bindings, HDR post-processing with ACES/Reinhard/None tonemapping and exposure/contrast/saturation, texel-snapped 1-3 cascade directional shadows with a `Depth32Float` array, smooth cascade blending and debug tinting, mobile-friendly half-resolution dual-Kawase HDR bloom, depth-aware Gerstner water with depth color, foam, refraction, reflections and ripple normals, procedural sky, analytical specular IBL, distance fog, scaled 3D rendering with full-resolution UI, sorted transparency, mipmapped/anisotropic textures, lit/textured scene renderer with a 16-light WGSL pipeline, Cook-Torrance GGX PBR with double-sided materials, TBN normal mapping, separate sRGB albedo / linear normal texture caches, per-material/per-texture batching, OBJ/FBX mesh rendering with AABB selection boxes, hardware GPU-skinned characters with cached rest meshes and bone palettes, skeleton bone helpers, per-terrain retained dynamic GPU vertex/index pairs with capacity growth and revision-based `write_buffer` updates, four-layer triplanar terrain shading and optional live triangle wireframes, terrain scatter-mesh instances, grid, selection outlines, light wireframe gizmos, green collider wireframes and direct standalone presentation and HDR post-processing volumes |
| `nuts_scripting` | library | Sandboxed Lua 5.4 runtime, per-entity environments, the global `nuts` API, a `QualitySettings` graphics proxy, `GameObject.Find` lookup and component access, tag/layer comparison, multi-script entities, physics/material/texture/mesh/light/normal-map bindings, an object-oriented Rigidbody proxy, `on_fixed_update`/`on_late_update`/`on_enable`/`on_disable`/`on_destroy` lifecycle hooks, Enter/Stay/Exit collision callbacks, first-class Physics ray/sphere queries and world-space dynamic-mesh terrain queries, transform basis/parenting/cloning, Vector3/Mathf, cross-script calls and Events signals, Time timeScale/timers/tweens, Storage persistence, Cursor lock, camera projection, runtime dynamic-mesh terrain sphere stamps and debug draw lines, an `Animator` proxy with parameters/triggers/crossfades and `on_animation_event` callbacks, a `Water` proxy with wave/material properties and `GetHeightAt`, CSM/bloom `QualitySettings` fields, hot reload and script fault isolation |
| `nuts_editor` | binary | NUTSSTUDIO editor with Play Mode, Hierarchy, multi-object Q/W/E/R gizmos, Scene Viewport with a permanent Editor Camera and a dedicated `Game` tab, a compact four-tab dynamic-mesh Terrain Inspector (`Terrain` / `3D Sculpt` / `Paint` / `Foliage`), a 3D Sculpt button grid with SculptN/SculptV/Inflate/Move/Smooth/Flatten/Pinch, Dynamic Remesh, Detail Size, Relative Detail, Max Triangles and Wireframe controls, live mesh stats, Remesh Now and Reset Flat, locked-plane Flatten, raise/lower, set-height and stamp tools, a compact brush gallery with procedural presets and imported PNG masks, X/Y/Z axis-locked brush footprints, PBR layer swatches, searchable Albedo/Normal Map pickers and AI normal-map generation, a thumbnail Assets browser with `.nutmat`/`.nutchar` previews and drag-and-drop, FBX import, a Character & Animations Inspector, a dedicated Animation Editor dock tab, a visual Animator state-machine graph editor, searchable asset pickers, the Local AI normal-map generator, a Unity-style Rigidbody Inspector with Tag/Layer controls, a `Water Surface` creation menu and water inspector card, multi-script Lua Inspector, a built-in Script IDE with multi-tab Lua editing, syntax highlighting, context-aware autocomplete, debounced red-line diagnostics, Find & Replace, Ctrl+F line jumping, Cursor-style AI Accept/Revert diff banners and Ctrl+S hot reload, a project-wide AI coding agent with ten providers, dynamic model/pricing discovery and live USD chat cost tracking, Lua editor tools, Lua Tool Studio, Build Settings, and Console panels |
| `nuts_player` | binary | Standalone game runtime: windowed host with input, physics and scripts, plus `--headless` / `--frames` CLI verification modes |
| `nuts_hub` | binary | NutHub, the Unity Hub-style project manager: creates self-contained projects with frozen editor/player binaries, browses/opens/updates registered projects, and rebuilds the latest engine binaries |

## Run

```powershell
cargo run -p nuts_hub                   # NutHub project manager
cargo run -p nuts_editor                # editor for the current folder / engine repo
cargo run -p nuts_editor -- --project <project_dir>
cargo run -p nuts_player                # windowed standalone game
cargo run -p nuts_player -- --headless  # deterministic CLI simulation
cargo test --workspace
```

## NutHub project manager

`nuts_hub` is a Unity Hub-style launcher. It keeps a project registry in
`nuthub_registry.ron` at the engine root and stores per-project metadata in
`project.nuthub.ron`.

- **Projects** lists registered projects (most recently opened first) with a
  search filter. Each card shows the disk path, the frozen editor copy and its
  version, and buttons for **Open in Editor**, **Open Folder**, **Update Engine
  Copy** and **Remove from List**. Removing a project asks whether to **Keep
  Files** or **Delete Files**; deleting permanently removes the whole project
  folder (with safety checks that refuse the engine root or folders without
  project metadata).
- **+ New Project** prompts for a name and a parent folder (typed directly or
  chosen with the native **Browse...** folder picker via `rfd`), a template
  (blank or starter sample), and a live target-path preview. Creating a project
  copies the current `nuts_editor` and `nuts_player` builds into `<project>/bin`
  and records `bin/engine_version.txt`, so future engine rebuilds never change
  that project's editor. *Launch Editor after creation* opens the project
  immediately.
- **Starter Sample Project** copies the demo scene, models, scripts, textures
  and particle effects; the default blank template starts with an empty scene
  and only the folders required by the engine. It adds no camera, light, ground,
  scripts or sample components, so the first object is always your choice.
- **Add Existing Project...** registers a folder containing `project.nuthub.ron`
  or `game.nutproj` (and writes the NutHub metadata if needed).
- **Installs / Engine Binary** shows the newest `nuts_editor` / `nuts_player`
  builds from `target/debug` or `target/release`, their sizes and modification
  times, and a **Rebuild Latest Engine Binaries** button that runs
  `cargo build -p nuts_editor -p nuts_player` in the background.

A NutHub project is fully self-contained:

```
<project>/
  bin/nuts_editor.exe      frozen editor copy
  bin/nuts_player.exe      frozen player copy
  bin/engine_version.txt
  assets/scenes/main.nutscene   empty scene for blank projects
  game.nutproj
  project.nuthub.ron
```

The editor resolves projects in three ways: `--project <dir>` changes the
working directory before loading, a bare positional directory works too, and a
frozen `<project>/bin/nuts_editor.exe` launched with no arguments automatically
detects its project folder. The window title becomes
`NUTSSTUDIO Editor â€” <Project Name>`, the startup scene comes from
`game.nutproj` / `project.nuthub.ron`, and *File > Save Scene* writes back to
that active scene. Build & Run also looks for the project's frozen
`bin/nuts_player` before falling back to `target/`.

## Play Mode

- **Play** snapshots the entire scene and remembers the current saved/dirty
  state before loading scripts and running `on_start`.
- **Pause** freezes simulation time and script updates while leaving the
  Hierarchy and Inspector fully interactive.
- **Step** advances exactly one fixed frame (`1/60 s`) while paused.
- **Stop** restores the pre-play snapshot, including transforms, colors,
  visibility, spawned or deleted entities, script state and the original dirty
  flag. Changes made during Play are temporary and do not dirty the scene.
- **Save Scene** is disabled while Playing or Paused. The File menu shows the
  item greyed out and the save method refuses to write if called directly.
- Keyboard input from winit is captured into `nuts_core::InputState`, with key
  edges and mouse state reset each frame. Events are ignored while egui wants
  keyboard input, so typing in a text field does not drive the game.
- The viewport border and toolbar show Playing / Paused / Stopped, elapsed Lua
  time and frame statistics. Inspector values update live during Play.
- While **Playing** or **Paused**, the Scene Viewport keeps rendering from the
  editor orbit camera. The dedicated **Game** tab renders from the active main
  camera and receives runtime input; stopping playback returns focus to the
  Scene Viewport.
- Editor tools keep running against the temporary play scene; their changes are
  rolled back with everything else by **Stop**.
- Each Playing frame and each **Step** runs the same order:
  `ScriptRuntime::fixed_update` (`on_fixed_update`, where forces/torques are
  queued) â†’ `Scene::step_physics(dt, gravity)` â†’ `ScriptRuntime::dispatch_collisions`
  (legacy `on_collision` plus granular Enter/Stay/Exit callbacks) â†’
  `ScriptRuntime::update` (`on_update`). Gravity is `(0, -9.81, 0)`; the solver
  clamps a single step to 500 ms and uses swept CCD for fast bodies, so
  projectiles cannot tunnel through thin walls.
- `â˜‘ Colliders` in the viewport header draws bright green collider wireframes
  (12 box edges and three circle rings per sphere) for every collider in the
  scene, including during Play Mode.

## Physics

`nuts_core::physics` is a deliberately small, deterministic solver built on
`glam`; there is no external physics dependency.

- `RigidBody { body_type, mass, gravity_scale, linear_velocity,
  angular_velocity, restitution, friction, linear_damping, angular_damping,
  use_gravity, is_kinematic, interpolation, collision_detection_mode,
  constraints, center_of_mass, inertia_tensor, max_linear_velocity,
  max_angular_velocity, sleep_threshold, detect_collisions, ... }` with
  `BodyType::{Static, Dynamic, Kinematic}`:
  - `Static` never moves, has infinite mass and ignores velocities.
  - `Dynamic` integrates gravity, accumulated forces and damping, is pushed out
    of contacts and responds with restitution and friction.
  - `Kinematic` moves with its velocity or `MovePosition`/`MoveRotation`, ignores
    gravity and is infinitely heavy in contacts, so it pushes dynamic bodies
    without being pushed back.
- `ForceMode::{Force, Acceleration, Impulse, VelocityChange}` matches Unity:
  continuous `Force`/`Acceleration` are integrated over `dt`, while `Impulse`
  divides by mass and `VelocityChange` applies directly. Torque uses the same
  four modes with the inverse inertia tensor for mass-dependent modes.
- `RigidbodyConstraints` is a Unity-compatible 6-DOF bitmask
  (`FreezePositionX/Y/Z`, `FreezeRotationX/Y/Z`, `FreezeAll = 126`). The legacy
  `lock_z` and `freeze_rotation` fields still deserialize and are synchronized
  with the new mask. `lock_z` freezes Z translation plus X/Y rotation.
- `linear_damping`/`angular_damping` apply Unity-style
  `v /= 1 + damping * dt`, `use_gravity` can be disabled per body, linear and
  angular velocities are clamped, and sleeping bodies wake automatically when a
  force is added or another moving body touches them.
- `CollisionDetectionMode::{Discrete, Continuous, ContinuousDynamic,
  ContinuousSpeculative}` enables swept CCD. A body whose displacement exceeds
  `0.4 Ã—` its smallest collider extent is ray-cast against expanded collider
  bounds and clamped to the first time-of-impact, then its normal velocity is
  reflected, preventing thin-wall tunneling.
- `add_force`, `add_relative_force`, `add_torque`, `add_relative_torque`,
  `add_force_at_position`, `add_explosion_force` (radial with an upward bias),
  `get_point_velocity`, `get_relative_point_velocity`, `move_position`,
  `move_rotation`, `sleep`, `wake_up`, `reset_center_of_mass` and
  `reset_inertia_tensor` are available on `RigidBody`; matching convenience
  methods exist on `Scene` by `EntityId`.
- `Collider { shape, offset, is_trigger }` with
  `ColliderShape::Box { half_extents }` and `ColliderShape::Sphere { radius }`.
  Colliders follow the entity's world transform, including parent scale and
  rotation. Bodies without a `RigidBody` still act as immovable geometry.
  `Collider::plane_surface(half_thickness)` matches a scaled `Plane` surface.
- `Scene::step_physics(dt, gravity) -> Vec<CollisionEvent>` integrates bodies,
  applies forces/gravity/damping and 6-DOF constraints, handles kinematic
  targets, runs CCD, then resolves AABB/Sphere contacts with four iterations,
  positional projection weighted by inverse mass, restitution/friction impulses
  and a resting clamp. Direct parent/child pairs never collide.
- `CollisionEvent { entity_a, entity_b, normal, penetration, is_trigger, state,
  relative_velocity, impulse }` reports `CollisionState::{Enter, Stay, Exit}`.
  The scene remembers active pairs between steps: first contact is `Enter`,
  continued overlap is `Stay`, and separation emits `Exit`. The normal points
  from `entity_a` towards `entity_b`. Trigger colliders report contacts without
  moving either body.
- `Scene::raycast_physics(ray, max_distance)` returns the closest collider hit,
  and `Scene::sweep_test(entity, direction, max_distance)` sweeps that entity's
  collider (expanded by its radius/half extents) and returns
  `(entity, distance, point, normal)`.

In the editor, select an entity and use `+ Add Component` â†’ **Rigid Body** or
**Collider**. The Rigid Body Inspector mirrors Unity: Body Type + Is Kinematic,
Use Gravity + Gravity Scale, Mass, Linear/Angular Damping, Restitution/Friction,
Interpolate and Collision Detection dropdowns, a collapsible Constraints row
with Freeze Position X/Y/Z and Freeze Rotation X/Y/Z, and an advanced section
with live Awake/Sleeping state, speed, Wake Up/Sleep buttons, automatic center
of mass/tensor, inertia tensor, max velocities, sleep threshold and Detect
Collisions. `Play`/`Step` then simulate the scene; `Stop` restores the pre-play
snapshot, including velocities and collider edits.

## Particles

`nuts_core::particles` implements a deterministic, seeded Shuriken-style
particle system with no external crates.

- `ParticleEmitter { asset_path, config, playing }` is a scene component and is
  serialized into `.nutscene` files; every new field is `serde(default)`, so old
  scenes and snapshots keep loading.
- `ParticleConfig` contains eight independent modules: **Main** (duration,
  looping, prewarm, lifetime/speed/size/rotation ranges, start colors, gravity,
  local/world space, max particles), **Emission** (rate over time/distance and
  timed bursts), **Shape** (cone, sphere, hemisphere, box, circle, edge),
  **Velocity & Force** (linear wind, orbital swirl, radial pull, drag,
  turbulence), **Color over Lifetime** (four-stop gradient), **Size over
  Lifetime** (constant, shrink, grow, pulse, ease-out and custom keyframes),
  **Texture Sheet** (flipbook tiles, cycles, random start) and **Collision &
  Renderer** (ground/scene bounces and billboard/stretched/horizontal/mesh
  rendering with alpha or additive blending).
- Configs persist as pretty RON `.nutfx` files via
  `ParticleConfig::save_to_file` / `load_from_file`. The sample effects under
  `assets/particles/` are ordinary assets: drag them into the viewport or
  Inspector, or open one from the Assets tab.
- Particle images are **any PNG** under `assets/`: pick one in
  *Collision & Renderer â†’ Texture* (the dropdown shows every 2D texture and a
  live preview), drag a PNG onto an emitter, or select a PNG in the Assets tab
  and press **Assign as Particle Texture**. Set **Start Color** to white to keep
  the PNG's own colors, or turn off **Randomize** to tint every particle with
  one fixed color.
- `Scene::step_particles(dt, None)` runs every playing emitter in Play Mode;
  `Scene::step_particles(dt, Some(id))` previews just the selected emitter in
  Edit Mode. Simulation is seeded from the entity ID, so the same steps produce
  the same particles. `prewarm` fills looping effects before the first frame.
- The editor creates a blank, fully editable emitter with
  **Hierarchy â†’ Create â†’ Particle System** (or **+ Add Component â†’ Particle
  Emitter**). Selecting it shows the floating **Particle Effect** overlay in the
  viewport (Play/Pause, Restart, Stop/Clear, Emit +25, active count, playback
  time, simulation speed) and a cyan wireframe of the spawn volume. The
  Inspector edits every module, previews gradients, edits bursts, chooses the
  particle texture/render mode/blend, and **Save as .nutfx Asset...** writes a
  new file into the folder currently shown in the Assets tab (any folder under
  `assets/`) and refreshes the browser.
- `.nutfx` tiles get custom colored particle thumbnails, a **Particles** filter
  in the Assets toolbar, and drag-and-drop support: dropping on empty space
  spawns an emitter at the ground intersection, while dropping on an entity or
  the Inspector attaches the effect to it.
- The renderer draws alpha-blended particles first and additive glowing
  particles second, both depth-tested against the opaque scene without writing
  depth. Billboards are oriented from the active camera basis; stretched
  billboards align with velocity; `Mesh3D` particles reuse the lit primitive/OBJ
  pipeline.
- Lua control: `nuts.play_particles`, `nuts.stop_particles` (optional clear),
  `nuts.restart_particles`, `nuts.emit_particles`, `nuts.set_particle_rate`,
  `nuts.set_particle_preset`, `nuts.spawn_particle_effect` and
  `nuts.active_particle_count`.

## Lights

`nuts_core::light` adds a serializable `LightComponent` to any entity. Every new
scene (blank, minimal and default) spawns a **Directional Light** at
`(2, 6, 4)` with rotation `(-45Â°, -35Â°, 0Â°)`; the scene file is kept in sync
with `Scene::default_scene()`.

- **Directional**: infinite warm sunlight along the entity's world `-Z` axis.
- **Point**: omnidirectional light with a finite range and smooth windowed
  distance attenuation.
- **Spot**: a range-limited cone with inner/outer angles and a smooth angular
  falloff.

`Transform` / `WorldTransform` expose the world position and forward direction.
`Scene::collect_active_lights()` resolves every enabled light into a
`ResolvedLight { entity_id, position, direction, kind, color, intensity }`, and
both the editor and standalone player upload up to 16 of them each frame. The
WGSL scene shader applies hemisphere ambient plus per-light Cook-Torrance GGX
diffuse/specular lighting using the material's base color, metallic,
roughness, specular and emission. Light radiance is scaled by Ï€ so the
energy-conserving BRDF keeps the previous visual brightness. When all lights are
disabled the scene keeps only the dim ambient term, so the lighting change is
immediately visible.

**Hierarchy â†’ Create** offers Directional Light, Point Light and Spot Light.
Selecting a light shows the **Light** Inspector: type dropdown, enabled toggle,
RGB color, intensity, range, spot inner/outer angles and Cast Shadows. The
viewport draws a small light-tinted icon for every light; the selected light
also gets a gold gizmo â€” sun ring and parallel rays for directional lights,
three range rings for point lights, and the outer/inner cone for spot lights.
Mesh-less light entities are pickable through a small sphere at their world
position. **+ Add Component â†’ Light** attaches a directional component to an
existing entity.

Lua spawns and animates lights at runtime:

```lua
local sun = nuts.spawn_directional_light("Sun", -45.0, -35.0, 0.0)
local bulb = nuts.spawn_point_light("Bulb", 0.0, 3.0, 0.0, 10.0, 2.5)
local spot = nuts.spawn_spot_light("Spot", 0.0, 4.0, 2.0, 12.0, 35.0, 3.5)
nuts.set_light_color(bulb, 1.0, 0.6, 0.2)
nuts.set_light_intensity(bulb, 4.0)
nuts.set_light_spot_angles(spot, 20.0, 40.0)
nuts.set_light_enabled(spot, false)
```

## Normal maps

`MeshRenderer` now carries two serde-defaulted normal-map fields:
`normal_map_path: Option<String>` and `normal_strength` (`1.0` default,
`0.0..=3.0` in the Inspector). Existing scenes without them load unchanged.

- **Linear GPU format:** albedo textures remain `Rgba8UnormSrgb`, while normal
  maps are uploaded as **`Rgba8Unorm`**. This is required so a flat
  `[128, 128, 255]` normal decodes to `(0, 0, 1)` without sRGB gamma distortion.
  The renderer keeps separate caches and a 1Ã—1 flat normal fallback.
- **TBN pipeline:** `MeshVertex` includes a tangent computed from OBJ position
  and UV deltas (Gram-Schmidt-orthogonalized against the vertex normal, with a
  safe fallback for degenerate UVs). Built-in primitives compute world-space
  tangents per triangle. The shader builds `T/B/N_geom`, samples the normal map,
  scales X/Y by `normal_strength`, and uses the perturbed world normal for all
  PBR diffuse/specular lighting.
- **Local AI generator:** `nuts_core::normal_gen` implements a deterministic
  multi-scale convolutional feature pyramid â€” perceptual height estimation,
  separable radius-2/radius-5 blur levels, 3Ã—3 Scharr gradients with wrap or
  clamp sampling, weighted gradient fusion and tangent-space RGBA8 encoding.
  No network or model download is involved.
- **Assets browser:** selecting any 2D texture reveals the **Local AI Normal Map
  Generator** panel with Relief Strength, Micro Detail, Macro Bevel and Invert
  Height controls. **âœ¨ Generate Normal Map (Local AI)** writes
  `<stem>_normal.png` next to the source, refreshes the catalog/thumbnails and
  logs `[AI Normal Gen] Generated normal map '...'`. **âœ¨ Generate & Assign to
  Selected Entity** and **Assign as Normal Map to Selected Entity** connect the
  result to the selected Mesh Renderer. The same actions are available from the
  texture tile context menu.
- **Inspector:** the Mesh Renderer section has a **Normal Map** dropdown
  (`None (Flat)` + every discovered texture), a **Normal Strength** slider and
  **âœ¨ Generate Normal Map from Texture**, which generates from the current
  albedo and assigns it immediately. Dragging a texture tile onto the Normal Map
  row assigns it as the normal map (not as albedo).
- Starter maps `assets/textures/crate_box_normal.png` and
  `assets/textures/checker_normal.png` ship with the project.

Lua controls the same data:

```lua
nuts.set_normal_map(id, "assets/textures/crate_box_normal.png")
nuts.set_normal_strength(id, 2.0)
local map = nuts.get_normal_map(id)
local strength = nuts.get_normal_strength(id)
local generated = nuts.generate_normal_map("assets/textures/checker.png", 2.5)
```

## Standalone player

`nuts_player` is the exported-game host and contains no editor code paths:

- It looks for `game.nutproj` in the working directory first, then next to the
  executable. When the manifest sits beside the executable (a double-clicked
  bundle) the player switches its working directory there, so every relative
  scene, script and texture path resolves.
- Windowed mode opens a `winit` window titled `<product> v<version>` at the
  manifest resolution, applies the requested vsync mode, loads the startup
  scene, runs `on_start`, and steps physics (`(0, -9.81, 0)`), collision
  callbacks and `on_update` every frame.
- Keyboard and mouse events are captured into `nuts_core::InputState`, so the
  same WASD/arrow scripts that run in the editor drive the exported game.
  `ESC` closes the window cleanly.
- Frames are resolved through `Scene::resolve_main_camera()` and presented
  directly to the swapchain: no egui, reference grid, selection outline or
  collider wireframe is drawn. `GpuContext::render_standalone_scene` owns the
  surface depth buffer and resizes it with the window.
- `--headless` (with optional `--frames <N>`, default 60) skips the window and
  GPU entirely: it prints the manifest, each entity's world position and
  components, every `[Lua]` log, then simulates `N` frames at `dt = 1/60` with
  the same step order as Play Mode. Exit code 0 means the scene ran cleanly.

## Main camera and Game view

- Camera entities are ordinary scene entities with `CameraComponent`. The
  starter scene's `Main Camera` sits at `(2.6, 2.0, 3.9)` and is rotated to look
  at `(0.0, 0.75, 0.0)`, framing `Hero Cube` out of the box. **New Scene** and
  blank NutHub projects also include this camera.
- Use **+ Create > Camera** in the Hierarchy, or add a Camera component from
  the Inspector. The first camera in a scene becomes the main camera; the
  Inspector `Main Camera` checkbox enforces a single active main camera.
- `Transform::forward()` / `Transform::up()` expose the rotated local axes, and
  `Transform::looking_at(eye, target)` builds the matching Euler rotation.
- `Scene::resolve_main_camera()` picks the entity marked `is_main`, falls back
  to the first camera by stable id, and finally to `Camera::default()`. It
  resolves the world position, world rotation, up vector and
  `CameraComponent` projection, aiming at
  `position + forward * CAMERA_TARGET_DISTANCE`.
- `Scene::main_camera_id()` returns the active main camera's stable entity id;
  `Scene::set_main_camera(id)` switches it and clears all other main flags.
- Lua can switch cameras at runtime with
  `nuts.set_main_camera(id_or_name)`, read the current camera with
  `nuts.get_main_camera()` / `nuts.get_main_camera_name()`, or use the Camera
  component proxy: `camera:GetIsMain()`, `camera:SetIsMain(true)`,
  `camera:SetMainCamera()`.
- Transform and camera forward is local `-Z`. Use `Camera.set_yaw_pitch` /
  `camera:SetYawPitch` for independent camera yaw and pitch (internally YXZ),
  or `Camera.look_at(camera_id, target)`, `camera.lookat(target)`, and
  `nuts.look_at(camera_id, {x=..., y=..., z=...})` for aiming at a point.
  Do not rebuild camera orientation by hand from raw XYZ Euler values, because
  that order couples yaw and pitch.
- The **Game** tab always renders from the active main camera; the
  **Scene Viewport** always uses the editor orbit camera, including Play Mode.
  Gizmos, picking, selection and terrain tools stay in the Scene tab.

## Game tab

- The default center dock contains **Scene Viewport** and **?? Game** side by
  side in the tab strip. `View > Game View` always brings the Game tab back.
- **Play** focuses the Game tab; **Stop** restores focus to the Scene Viewport.
- The Game tab has its own offscreen target and always renders from
  `Scene::active_camera_entity()` with no editor grid, selection outline,
  transform gizmo, light/camera icon, bone helper, collider wireframe, terrain
  brush ring or asset-drop target.
- Free Aspect, 16:9, 16:10, Full HD, 9:16 and 4:3 modes letterbox or pillarbox
  the runtime image inside the tab. The optional Stats overlay shows FPS, frame
  time, draw calls, visible instances, active camera and render resolution.
- Runtime `InputState`, `ScreenSpaceOverlay` / `ScreenSpaceCamera` UI clicks and
  cameras projected from `Camera.screen_to_ray` / `world_to_screen` are scoped
  to the Game tab. The Scene Viewport remains an editor camera and keeps live
  selection, navigation and transform editing available during Play Mode.


## Script IDE and AI agent

- The Lua editor provides context-aware IntelliSense for `nuts.*`, `Physics.*`,
  `Vector3.*`, `Mathf.*`, `Time.*`, `Input.*`, `Cursor.*`, `Camera.*`,
  `Events.*`, `Tween.*`, `Scene.*`, `Storage.*`, `Terrain.*`,
  `QualitySettings.*`, `Debug.*` and lifecycle callbacks. Tab or a click inserts
  the selected completion.
- Syntax diagnostics are debounced by 250 ms, highlighted in red in the line
  gutter, and reported in the status bar. `Ctrl+F` opens Find & Replace with
  Find Next, Replace, Replace All, Go to Line and a match counter.
- The editor toolbar can quote the selection or active function into the AI
  prompt. After an AI file write the editor shows Accept AI Changes, Revert AI
  Changes and Show Diff actions; changed lines are highlighted in green.
- The AI agent receives an automatic project symbol map (Lua functions, event
  signals and active-scene entities/components) and can create entities, attach
  scripts and configure Transform, Rigidbody, Collider, Light, Camera and
  LuaScript components through engine-native tools.
- Lua files written by the agent are automatically checked in a headless cloned
  scene for five frames (`start`, `update`, `fixed_update`, `late_update`).
  Runtime errors include the frame number and exact Lua line and are returned to
  the agent for repair.
- Console Lua errors expose Jump to Line and Fix with AI actions. Fix with AI
  opens the offending file, builds a prompt with the error, script source and
  scene context, and starts the agent.

## Build settings and export

Build settings live in `game.nutproj`, a pretty-RON `GameManifest`:

```ron
(
    product_name: "Nuts Adventure",
    company_name: "NUTSSTUDIO",
    version: "0.1.0",
    startup_scene: "assets/scenes/default.nutscene",
    window_width: 1280,
    window_height: 720,
    vsync: true,
    target_platform: WindowsX64,
)
```

- Missing fields fall back to their defaults, so manifests stay forward and
  backward compatible.
- The editor loads `game.nutproj` at startup and writes it back whenever a
  bundle is built.
- `File > Build Settings...` opens the **Build Settings** dock tab:
  product/company/version, startup scene, target platform (`Windows x86_64`,
  `Linux x86_64`, `macOS Universal`, `WebAssembly (WebGPU)`), resolution presets
  plus a custom size, VSync, and the output directory (defaulting to
  `target/export/<Product>_<Target>`).
- **Build Game Bundle** saves the current scene when it is dirty, locates
  `target/debug/nuts_player` (or `target/release`) and runs
  `cargo build -p nuts_player` when it is missing, then calls
  `nuts_core::export_game_bundle` and logs
  `[Build] Exported standalone bundle to <path> (<N> files, <bytes> bytes)`.
- **Build & Run** does the same and spawns the bundled player from the export
  folder, proving the game runs standalone.

`export_game_bundle` writes the manifest, a `BUILD_INFO.txt` and a
`build_report.ron`, then recursively copies `.nutscene`, `.nutfx`, `.nutprefab`,
`.lua`, `.png`, `.jpg`, `.jpeg`, `.bmp` and `.obj` files from the whole `assets/`
tree, preserving user folders. **`assets/editor_tools` is never packed** â€” editor-only
Lua tools cannot ship in a game. When a player binary is supplied it is copied
as `nuts_player.exe` (or `nuts_player` on Unix) *and* as
`<SanitizedProductName>.exe`, so exported builds are double-clickable. Existing
bundles are replaced wholesale on re-export, so removed assets cannot linger.

## Viewport picking and gizmos

- Left-clicking the viewport casts a ray from the camera through the cursor and
  selects the nearest visible `MeshRenderer` or the small icon sphere of a
  mesh-less `LightComponent`; clicking empty space clears the selection. Picking
  lives in `nuts_core::picking` (`Ray`, `Camera::viewport_ray` and exact
  local-space intersections for cubes, planes and sprite quads), so the player
  and editor share it.
- The viewport pills and the `Q` / `W` / `E` / `R` hotkeys switch between
  Select, Move, Rotate and Scale. Hotkeys are ignored while a text field has
  focus.
- Gizmos are drawn with `egui::Painter` inside the viewport and clipped to it.
  They always use world-space axes and a screen length proportional to the
  camera distance (or the orthographic size). Hovered handles turn yellow.
- Dragging a handle edits the selected entity's `Transform`, refreshes world
  transforms and marks the scene dirty:
  - **Move** translates along a screen-projected axis, across a coloured plane
    square (two axes at once), or in the camera plane with the centre square.
  - **Rotate** turns around a world-axis ring, or around the view axis with the
    outer screen-space ring. Rotations use quaternion composition, so parented
    and already-rotated entities stay correct.
  - **Scale** stretches one axis, scales the two axes of a plane square
    together, or scales uniformly with the centre box (100 points of pointer
    travel doubles the size).
- Grabbing is forgiving: a 12-point radius around arrow heads and scale boxes,
  10 points around plane squares, 7 points along the shafts and 9 points around
  the centre handle.

## Editor camera navigation

- **Hold RMB** in the viewport to look around (Unity-style) and fly with
  **W/A/S/D**. **Q/E** move down/up, **Shift** triples the speed, and the cursor
  is hidden while navigating.
- Because W/Q/E are also fly keys, the **Q/W/E/R** transform-tool shortcuts are
  ignored while RMB is held or the camera is orbiting â€” moving the camera never
  changes the active Select/Move/Rotate/Scale mode. Use the toolbar or the
  **Mode** menu instead.
- **Middle-drag** orbits around the current look point, and the **scroll wheel**
  dollies along the view direction. Holding **Shift** does not re-centre or
  change the orbit pivot. Scroll while holding RMB to change fly speed instead
  of zooming.
- Pressing **2** switches to 2D without framing the selection or a Canvas; it
  preserves the current target and visual scale. Use scroll to zoom out when
  you want to see the whole Canvas.
- The fly speed is edited in the **Inspector** with nothing selected, under
  *Editor Camera â†’ Navigation â†’ Camera Speed* (world units per second, default
  `8`).
- Navigation remains available in **Scene Viewport** during Play Mode. The
  **Game** tab has no editor navigation, gizmos, selection or asset drops; it
  stays locked to the active main camera until playback stops.
- `nuts_core::FlyCameraController` owns the look/fly math (`sync_from_camera`,
  `look`, `basis`, `fly`) and is covered by unit tests.

## Undo and redo

- `Ctrl+Z` undoes the last scene edit; `Ctrl+Shift+Z` (or `Ctrl+Y`) redoes it.
  When the **Animation Editor** tab is active, the same shortcuts operate on its
  separate animation history instead. The **Edit** menu and the Animation
  Editor toolbar mirror both actions and show the available step counts.
- History is snapshot-based (`nuts_core::EditHistory`): every serialized
  `.nutscene` component â€” transforms, hierarchy, meshes, textures, rigid
  bodies, colliders, scripts â€” is restorable, including changes made by Lua
  editor tools through `editor.mark_dirty()`.
- Continuous edits are coalesced: dragging a gizmo, a `DragValue` or typing in
  a text field becomes one undo step after ~350 ms of quiet, while Ctrl+Z
  flushes a pending edit immediately. Identical snapshots are never pushed.
- Undo restores the selection and keeps the editor camera untouched. The status
  bar reflects the saved state, so undoing back to the last save shows `Saved`
  again, and a new edit after undoing discards the abandoned redo branch.
- History keeps the newest 100 states, starts fresh on **New Scene** / **Load
  Default Scene**, and is disabled during Play Mode (play edits are already
  snapshot-isolated).

## Assets browser

The bottom **Assets** tab is a Unity-style project browser backed by
`nuts_core::assets`:

- `AssetCatalog::scan` walks the whole `assets/` tree and records folders and
  files (`AssetKind::{Folder, Model3D, Texture2D, Scene, ParticleEffect, Prefab,
  Script, Other}`); `entries_in_folder` lists subfolders first, exactly like a
  Project window.
- The left sidebar is a collapsible tree with guide lines that lists **folders and
  files** together (subfolders first), with a small colour-coded marker per file
  kind. Expand an ancestor to see its files without leaving the tree; clicking a
  file selects it in the Inspector and double-clicking activates it. The
  breadcrumb above the grid jumps to any ancestor.
- Right-clicking a tree row opens Copy / Duplicate / Rename / Delete for files
  and New Folder / Import Asset... / Rename / Delete for folders (the root row
  offers New Folder, Import and Refresh). *Rename* opens a small dialog and
  keeps the original extension. Right-clicking any blank tree or grid space â€”
  including the free area to the right of a row of tiles â€” opens **Create**
  (*Folder*, *Scene*, *Lua Script*), plus *Import Asset...* and *Refresh*. A new
  *Scene* is an empty scene with a Main Camera; a new *Lua Script* starts from an
  `on_start` / `on_update` template. Both are written to the folder currently
  shown in the browser with automatic unique names (`New Scene.nutscene`,
  `New Script.lua`, then `... 2`, `... 3`).
- `+ Import Asset...` opens the native Windows file dialog and copies the chosen
  file into the **currently open folder** (`.obj` and images are parsed before
  copying, so broken assets are rejected). OS drag-and-drop
  (`WindowEvent::DroppedFile`) uses the same path. Non-Windows builds fall back
  to an inline path bar.
- Tiles show real generated thumbnails: decoded textures over an alpha
  checkerboard, z-buffered 3/4 previews of `.obj` meshes rendered by a small CPU
  rasterizer, color-coded particle bursts generated from each `.nutfx` effect's
  own gradient and shape, and colour-coded folder/scene/script/prefab icons. The
  search field searches every folder, the **Particles** pill filters to `.nutfx`
  (or clears the filter when clicked again) and the slider resizes tiles from 48
  to 120 px.
- Double-click a folder to enter it or a `.nutscene` to load it. Single-clicking
  any tile shows the asset in the **Inspector** (path, kind, size, vertex and
  triangle counts or pixel dimensions) with *Spawn* / *Assign* actions and a
  *Back to Entity* button; selecting an entity switches the Inspector back.
- Dragging a model, texture or prefab tile:
  - into the **Scene Viewport** spawns the model on the ground under the cursor
    (`Ray::intersect_horizontal_plane`, resting its AABB on `y = 0`), applies
    the texture to the mesh under the cursor (or sets a particle emitter's
    texture), or places the prefab at the cursor; a texture dropped on empty
    ground spawns a sprite.
  - onto a **folder row** in the tree moves that file or folder there.
  - onto the **Inspector** assigns the mesh, texture or particle effect to the
    selected entity, or instantiates the prefab.
- Dragging a **Hierarchy row** into the Assets grid or a folder row saves that
  entity and all its descendants as a `.nutprefab`.
- The Inspector's Mesh Renderer lists every `.obj` (`3D Mesh`) and every texture
  under `assets/`, regardless of folder. Choosing a primitive clears `mesh_path`
  so the primitive renders again.

### Wavefront OBJ meshes

`nuts_core::mesh::MeshAsset::load_obj_from_str` / `load_obj_from_file` parse
`v`, `vt` (V flipped), `vn` and `f` records, including `v`, `v/vt`, `v//vn` and
`v/vt/vn` indices, negative (relative) indices and fan triangulation for quads
and n-gons. Missing normals become flat face normals, and the loader computes an
exact `aabb_min` / `aabb_max`. Three starter models live in `assets/models`:
`spaceship.obj`, `crystal_gem.obj` and `torus_ring.obj`.

`MeshRenderer.mesh_path` (serde-defaulted for backwards compatibility) selects
an OBJ instead of the primitive; the renderer caches parsed meshes per path,
transforms normals with the inverse-transpose matrix, and draws the selection
box from the mesh's actual AABB. Viewport picking rejects by AABB and then tests
mesh triangles, so imported models are selectable exactly.

## FBX and characters

The importer accepts both ASCII and binary FBX. It always generates
`assets/materials/<stem>.nutmat` from the FBX diffuse color, specular/shininess
and texture properties.

- **Static FBX** (geometry and material, no `Skin`/`LimbNode` rig) remains a
  normal 3D model. Dragging it into the Scene spawns a `MeshRenderer` with its
  `.fbx` mesh path and generated `.nutmat` linked.
- **Rigged FBX** becomes `<folder>/<stem>.nutchar` with `AssetKind::Character`.
  The `.nutchar` contains the skeleton, bind-pose skinned mesh, material path and
  one `AnimationClip` per FBX take. Dragging it into the Scene spawns a
  `CharacterComponent`; the Character & Animations Inspector lists takes,
  supports inline rename, add/duplicate/delete, default-on-play selection,
  preview playback, loop and speed.
- Rigged FBX keeps complete local TRS data. FBX `PreRotation`/`PostRotation`,
  rotation order and pivots/offsets are applied when building bind poses and
  baked into animation keys, so detailed humanoid rigs retain their authored
  orientation and motion. Only standard translation/rotation/scale curve nodes
  are consumed; unrelated animated properties are ignored.
- FBX files authored in centimeters (the common FBX default) are converted to
  engine meters at import time using `GlobalSettings/UnitScaleFactor`. A
  185 cm character imports at 1.85 scene units instead of 100× life size; the
  skeleton, skinned mesh, animation translations and AABBs are all scaled
  consistently.
- Characters use a shared `Arc<CharacterAsset>` cache, hardware GPU vertex
  skinning with four influences per vertex, a preallocated bone palette and
  cached rest-pose vertex/index buffers. Rendering and Animation Editor
  playback reuse those GPU buffers without per-frame disk reads or buffer
  allocations. Selecting a character draws cyan X-Ray bone links with gold
  joint markers; viewport picking is an inflated local AABB test rather than a
  CPU triangle pass.
- Starter assets: `assets/models/ancient_obelisk.fbx` (static) and
  `assets/characters/cyber_bot.fbx` / `.nutchar` (six bones, `Idle` and `Walk`).

`MeshAsset::load_from_file` routes `.obj` to the OBJ parser and `.fbx` to the
static geometry extractor, so FBX models work anywhere OBJ models do.

## Animation Editor

The `Animation Editor` dock tab provides an isolated character workspace:

- A dedicated `anim_offscreen` target and `anim_camera`; only the active
  `.nutchar` character, its rig and the selected-bone gizmo are rendered.
- Character and clip selectors, live clip rename, new/duplicate/delete clip
  actions, and Show Mesh / Hide Rig / Auto-Key controls.
- A hierarchical bone sidebar with click-to-select 3D bone ray picking.
  Selected bones are gold; other bones are cyan; keyed bones show green rings.
- W/E/R Move, Rotate and Scale bone gizmos plus live position/rotation/scale
  DragValues and a Reset Bone to Bind Pose action. The collapsible
  **All Bone Transforms** table exposes editable Position, Rotation and Scale
  values for every bone in the imported skeleton, not just the selected one.
- A scrubbable dope-sheet timeline with a red playhead and diamond key markers.
  Click a diamond to select/jump, or drag it to re-time.
- `K` inserts/updates a key, `Delete`/`Backspace` removes the selected key,
  and `Space` toggles playback. `Ctrl+Z` / `Ctrl+Shift+Z` undo and redo
  animation edits, keyframes, clip operations and pose changes; toolbar
  Undo/Redo buttons mirror the shortcuts. Edits are saved to the `.nutchar`
  file.

Open it from `View > Animation Editor`, `Tools > Animation Editor`, or the
**Open in Animation Editor** button on a Character asset/entity.

## Character animation at runtime

A spawned character starts on its bind pose in edit mode. When Play Mode or the
standalone player begins, each character with **Default Animation on Play**
enabled starts the take selected in the Character & Animations Inspector (or
the first imported take), and scripts may immediately override it. The old
`playing` checkbox is now only an edit-mode preview toggle.

The runtime API resolves takes by case-insensitive name (or zero-based index)
and supports smooth crossfades:

```lua
local walking = false

function on_start(id)
    -- The default take already started. These names come from the .nutchar.
    nuts.play_animation(id, "Idle", 0.0, true)
end

function on_update(id, dt)
    local wants_walk = nuts.is_key_down("W")
    if wants_walk ~= walking then
        walking = wants_walk
        nuts.play_animation(id, walking and "Walk" or "Idle", 0.2, true)
    end

    if nuts.was_mouse_button_pressed("left") then
        -- Fourth argument: loop. Attack is one-shot and automatically
        -- resumes the Walk/Idle take that was active when it started.
        nuts.play_animation(id, "Attack", 0.15, false)
    end
end
```

`nuts.play_animation(id, name_or_index, transition_seconds?, loop?)` (also
available as `nuts.playanimation`) crossfades from the current pose over the
requested transition time. Locomotion names such as `Walk`, `Run` and `Idle`
loop by default; action names such as `Attack` are treated as one-shot and
return to the previous looping take. Custom names retain the clip's authored
looping flag, and the fourth argument overrides either behavior. Non-looping
takes automatically resume the prior loop after completion.

Additional helpers: `nuts.get_animation_names(id)`,
`nuts.get_current_animation(id)`, `nuts.stop_animation(id)` and
`nuts.is_animation_finished(id)`. The same calls are available as
`gameObject:PlayAnimation(...)` and `gameObject:StopAnimation()`. A sample
controller is provided at `assets/scripts/character_animation_controller.lua`.

## Terrain sculpting

Select a terrain entity and enable **Edit** in its Terrain card. The card is a
compact four-tab workspace: **Terrain** (Raise/Lower, Set Height, Stamp),
**3D Sculpt** (SculptN, SculptV, Inflate, Move, Smooth, Flatten, Pinch), **Paint**
(Paint Layer plus the material-layer swatches) and **Foliage** (Paint/Erase Mesh
plus scatter prototypes). Each tab remembers its last tool, and the active
tool's controls appear directly under the tool grid.

- **SculptN** displaces the touched vertices along the area-weighted surface
  normal, with a cubic `(1 - q^2)^3` falloff and the selected procedural or PNG
  brush mask. Shift carves instead of building. **SculptV** pushes along the
  camera view direction. **Inflate** follows each vertex normal. **Smooth**
  relaxes the local surface, **Pinch** pulls vertices toward the brush centre,
  and **Move** captures the initial vertices and drags them on a camera-facing
  plane without changing their weights.
- **Flatten** locks its plane origin and normal at mouse-down and keeps that
  plane for the whole drag. The brush centre is the live camera-ray hit, so bumps
  and walls do not tilt the plane. Releasing the mouse clears the lock.
- **Raise/Lower** moves the surface vertically with the active XZ brush mask;
  Shift lowers. **Set Height** drives the surface toward Target Height and
  **Sample Height** captures the surface height under the cursor. **Stamp**
  fires once on mouse-down and uses Stamp Height with **Subtract** inversion.
- The starter mesh is a flat **64 x 64 m** terrain with **64 x 64** quads
  (**8,192 triangles**) and marked boundary vertices. Every sculpt tool raycasts
  the triangle spatial hash under the cursor, so dabs follow the actual surface
  instead of a CPU heightfield grid.
- **Dynamic Remesh** splits edges longer than `Detail Size * 1.4`, collapses
  short interior edges with link and normal guards, flips coplanar sliver edges
  and tangentially relaxes the touched region. **Relative Detail** scales the
  target edge length with brush radius, **Max Triangles** caps growth, and
  **Remesh Now** processes the whole mesh. Normals, tangents, layer weights and
  boundary flags survive split/collapse operations; full compaction runs only
  when the stroke ends.
- **Wireframe** overlays every live triangle edge, including edges created by
  the current stroke. The footer reports live vertex/triangle counts and offers
  **Reset Flat**, **Remesh Now** and revision information.
- Raycasts use the mesh AABB plus a **2.0 m** triangle spatial hash and
  Möller-Trumbore triangle tests. Rigidbody contacts use exact sphere-vs-triangle
  queries against the same live triangles, so sculpted slopes, walls and caves
  collide without a separate collision mesh.
- **Paint** shows up to four 52 x 52 PBR layer swatches. Clicking a swatch
  selects it and switches the active tool to Paint Layer. The selected layer
  card edits its name, Albedo and Normal Map with searchable asset pickers, AI
  normal generation, tint, roughness, metallic, normal strength and UV scale.
  The renderer blends all four vertex weights with triplanar sampling.
- **Foliage** lists scatter-mesh prototypes with mesh/material pickers, shape,
  scale range, minimum spacing and Density. Brush thumbnails are compact
  30 x 30 buttons with **+ Import** for custom PNG masks.

## Prefabs

A prefab is a reusable entity subtree stored as a pretty-RON `.nutprefab` asset
anywhere under `assets/`. The Assets browser is folder-agnostic: prefabs,
scenes, scripts, textures, models and particle effects can all live in any
folder you like.

- **Create one:** build any object in the Hierarchy â€” an empty root, children,
  meshes, cameras, Lua scripts, physics bodies, colliders, particle emitters and
  lights â€” then **drag the row from the Hierarchy into the Assets grid or a folder row
  in the Assets tree**. The prefab is written into the folder you dropped it on
  (the grid uses the folder currently shown, including the `assets` root). The
  drag ghost confirms the entity count, and unique-name suffixes avoid
  overwriting. The new file is selected immediately.
- **Use one:** double-click the prefab tile to instantiate it at its saved root
  transform, drag the tile into the viewport to place it at the ground point
  under the cursor, or press *Instantiate Prefab in Scene* in the Inspector.
  Dropping a prefab on the Inspector instantiates it at its saved transform.
- **What is preserved:** every serializable component of the entire subtree
  (mesh/primitive, texture, scripts, rigid bodies, colliders, cameras, particle
  emitters), the internal parent/child hierarchy, and each entity's local
  transform, rotation and scale. Fresh stable IDs are assigned on every
  instantiation and parent links are remapped, so copies are fully independent.
- Prefabs appear in the Assets browser with a dedicated prefab thumbnail and
  `PFB` badge. They are included in exported game bundles
  (`BUNDLE_ASSET_EXTENSIONS` now contains `nutprefab`) and can be imported from
  outside the project like any other asset.

## Editor tools

`nuts_editor` discovers every `.lua` file in `assets/editor_tools` at startup
and when asked. Each tool gets its own Lua VM and a fresh environment whose
`__index` falls back to the global table, so tools share the normal globals but
not their locals. Every tool is docked as its own tab and redrawn each frame
through `on_gui()`:

```lua
tool_name = "My Tool"

local count = 3

function on_gui()
    ui.heading("My Tool")
    count = math.floor(ui.slider("Count", count, 1, 12) + 0.5)
    if ui.button("Spawn") then
        local id = nuts.spawn_primitive("Spawned", "Cube", 0.0, 0.5, 0.0)
        editor.set_selected_entity(id)
        editor.mark_dirty()
        nuts.log("Spawned a cube")
    end
end
```

- `nuts.*` is the same scene API scripts use, bound to the scene that is
  currently open, in Edit and in Play Mode.
- `editor.*` adds editor control: `selected_entity()`,
  `set_selected_entity(id | nil)`, `is_playing()`, `entity_count()`,
  `all_entities()`, `set_parent(child, parent | nil)` and `mark_dirty()`.
- `ui.*` is a record/replay bridge into egui: `heading`, `label`, `separator`,
  `button`, `checkbox`, `slider`, `drag_vec3`, `text_edit`, `color_edit`,
  `same_line` and `horizontal(callback_fn)`. Values read back through `ui.*`
  lag one frame, which keeps the Lua pass and the egui pass independent.
- The **Tools** menu opens any discovered tool or the **Lua Tool Studio**, and
  offers `Reload Editor Tools`. Changed tool files are hot-reloaded
  automatically (750 ms poll) with `Hot-reloaded editor tool: <path>` in the
  Console.
- The **Lua Tool Studio** tab edits a tool's source in place with `Save` and
  `Reload From Disk`. Saving writes the file and reloads the tool VM.
- Sample tools: `assets/editor_tools/grid_spawner.lua` (Rows / Columns /
  Spacing sliders, a base tint, parented cube grids and sprite rings, and
  `Clear Spawned Items`), `assets/editor_tools/selection_tweaker.lua` (snap to a
  0.5 grid, drop to ground, randomize a pastel color, spin +45Â° around Y) and
  `assets/editor_tools/physics_lab.lua` (the **Physics & Texture Lab**: spawns a
  bouncy drop cube at `Y = 4.5` with restitution `0.75`, a box collider and the
  crate texture; applies a `+6 Y` impulse to the selection; cycles the selected
  mesh texture through `checker.png` â†’ `crate_box.png` â†’ `badge_star.png` â†’
  `None`).

## Scene model

Every entity owns a stable `EntityId` that survives save/load and editor
selection. The core component set is:

- `Name`
- `Transform` (position, Euler rotation in degrees, scale)
- `Parent` (optional parent `EntityId`)
- `WorldTransform` (computed cache, not serialized)
- `MeshRenderer` with `PrimitiveKind::{Cube, Plane, SpriteQuad}`, RGBA vertex
  color, `texture_path: Option<String>`, a `uv_rect: [f32; 4]` sub-rect, an
  `unlit` flag (sprites default to unlit), `specular`, `roughness`,
  `normal_map_path: Option<String>`, `normal_strength` and
  `material_path: Option<String>`. The Material row selects a `.nutmat` asset;
  albedo/normal/emission/lit/UV properties live in the material asset.
- `CameraComponent`
- `LuaScript` (path, enabled flag and Inspector overrides for the script's
  public variables, executed by `nuts_scripting`) plus `ExtraLuaScripts` for any
  number of independent scripts on one entity
- `RigidBody` (body type, mass, damping, gravity, velocities, restitution,
  friction, ForceMode accumulators, interpolation, collision detection,
  constraints, center of mass, inertia tensor, sleep state) and `Collider`
  (box/sphere, offset, trigger)
- `ParticleEmitter` (configuration, asset path and playback flag)
- `LightComponent` (`Directional`, `Point { range }` or
  `Spot { range, inner_angle_deg, outer_angle_deg }`, color, intensity,
  enabled and cast-shadows flags)

Every Phase 5 field is `#[serde(default)]`, and every Phase 10 light/material
field is likewise defaulted, so `.nutscene` files written before textures,
physics, particles or lights keep loading exactly as they did.

`Scene::update_world_transforms` walks parent chains with memoization. It
tolerates missing parents and malformed cycles, always producing finite world
matrices. `set_parent` rejects self-parenting, missing parents and cycles.

`Scene::snapshot()` produces a reusable `SceneData` value and
`Scene::from_snapshot()` rebuilds an equivalent scene. Play Mode uses this
pair for its temporary-state round trip.

The starter scene at `assets/scenes/default.nutscene` contains:

| Entity | Local transform | Notes |
| --- | --- | --- |
| `Main Camera` | `(2.6, 2.0, 3.9)` | `CameraComponent`, main camera, looks at `(0.0, 0.75, 0.0)` |
| `Ground Plane` | `(0.0, -0.05, 0.0)`, scale `20 x 1 x 20` | `Plane` mesh, `checker_floor.nutmat` (checker albedo + normal), `Static` body, box collider matching the surface |
| `Hero Cube` | `(0.0, 0.5, 0.0)` | `Cube` mesh, `wooden_crate.nutmat`, `Kinematic` body, box collider, `hero_controller.lua` |
| `Child Badge Sprite` | `(0.0, 1.2, 0.0)` | unlit `SpriteQuad` with `badge_sprite.nutmat`, parent `Hero Cube`, `badge_spinner.lua` |
| `Directional Light` | `(2.0, 6.0, 4.0)`, rotation `(-45Â°, -35Â°, 0Â°)` | warm `LightComponent::directional()` |

The badge therefore resolves to world position `(0.0, 1.7, 0.0)` before play.
A unit test keeps this file byte-for-byte equivalent to
`Scene::default_scene()` after a RON round trip.

The `assets/materials` folder holds six starter `.nutmat` assets:
`default_lit`, `checker_floor`, `wooden_crate`, `brushed_gold`, `neon_cyber`
and `badge_sprite`. Each is a RON `MaterialAsset` with albedo/normal/emission
textures, base color, metallic/roughness/specular, emission strength, UV tiling,
shading model (Lit/Unlit) and alpha mode (Opaque/Cutout/Blend). Selecting a
material in Assets opens its editor and draws a CPU-shaded 3D sphere preview;
materials can be dragged onto entities, the Mesh Renderer Inspector or the
viewport. The renderer uses a Cook-Torrance GGX shader with energy-conserving
lighting, dual texture caches (`Rgba8UnormSrgb` albedo, linear `Rgba8Unorm`
normal maps), emission and alpha cutoff.

The `assets/textures` folder holds three deterministic demo textures:
`checker.png` (tileable ground), `crate_box.png` (planks, frame and nails) and
`badge_star.png` (transparent badge with a warm star, used for the alpha
cutout), plus the generated normal maps `checker_normal.png` and
`crate_box_normal.png`. `target/generate_textures.ps1` regenerates the three
albedo textures with Windows `System.Drawing`.

## Lua scripting

`ScriptRuntime` creates one Lua VM and gives each entity its own environment
table. The environment's `__index` falls back to `_G`, so normal Lua globals
work, while each script gets its own locals and hooks. Scripts receive the
injected `self_id` and the entity id passed to each hook:

```lua
function on_start(id)
    nuts.log("Started entity #" .. id)
end

function on_update(id, dt)
    nuts.rotate(id, 0.0, 90.0 * dt, 0.0)
end

function on_fixed_update(id, dt)
    local rb = self:GetRigidbody()
    rb:AddForce(0.0, 9.81 * rb.mass, 0.0, ForceMode.Force)
end

function on_reload(id)
    nuts.log("Reloaded entity #" .. id)
end

function on_collision(id, other_id, nx, ny, nz, is_trigger)
    nuts.log(string.format("Hit #%d (%.2f, %.2f, %.2f)", other_id, nx, ny, nz))
end

function on_collision_enter(id, other_id, nx, ny, nz, impulse)
    nuts.log(string.format("Enter #%d impulse=%.2f", other_id, impulse))
end

function on_collision_exit(id, other_id)
    nuts.log("Separated from #" .. other_id)
end
```

A script can declare Inspector-editable public values in a `public` table:

```lua
public = {
    speed = 5.0,                       -- float text field
    count = 3,                         -- int text field
    label = "Hero",                    -- string text field
    active = true,                     -- checkbox
    target = { type = "GameObject" },  -- drag an entity here
    body = { type = "Rigidbody" },     -- drag an entity with a Rigidbody
}
```

The values are read as `public.speed`, `public.target`, etc. GameObject
variables receive a GameObject proxy; component variables receive the matching
component proxy. If a dragged entity lacks the requested component, the drop is
ignored. Script assets can also be dragged from the Assets browser onto the Lua
Script component header.

`on_collision` remains the backwards-compatible callback for `Enter` and `Stay`
contacts. The granular callbacks are `on_collision_enter`,
`on_collision_stay`, `on_collision_exit` (non-triggers, with an impulse for
enter/stay) and `on_trigger_enter`, `on_trigger_stay`, `on_trigger_exit`
(triggers). `on_fixed_update(id, dt)` (or `FixedUpdate`) runs immediately before
each physics step, so forces queued there are integrated in that exact step.
Every contact is delivered once per entity; normals point from the running
entity towards the other entity. Trigger contacts pass `is_trigger = true` to
the legacy callback.

Scripts can use either the flat API or Unity-style object-oriented access:

```lua
local rb = nuts.get_rigidbody(id)       -- same object as self:GetRigidbody()
rb.velocity = { x = 0.0, y = 3.0, z = 0.0 }
rb.mass = 2.0
rb.constraints = RigidbodyConstraints.FreezePositionZ
rb:AddForce({ x = 0.0, y = 10.0, z = 0.0 }, ForceMode.Impulse)
rb:AddForceAtPosition(0, 10, 0, 1, 0, 0, ForceMode.Impulse)
rb:AddExplosionForce(12.0, 0, 0, 0, 8.0, 0.5, ForceMode.Impulse)
rb:MovePosition(2.0, 3.0, 4.0)
local hit = rb:SweepTest(1, 0, 0, 20.0)
```

The proxy supports PascalCase and snake_case names. Live properties include
velocity/linearVelocity, angularVelocity, position, rotation, mass,
drag/linearDamping, angularDrag/angularDamping, useGravity, gravityScale,
isKinematic, freezeRotation, constraints, collisionDetectionMode, interpolation,
centerOfMass/worldCenterOfMass, inertiaTensor, max velocities, sleepThreshold
and detectCollisions. Methods include AddForce/AddRelativeForce, AddTorque/
AddRelativeTorque, AddForceAtPosition, AddExplosionForce, MovePosition,
MoveRotation, GetPointVelocity, GetRelativePointVelocity, Sleep/WakeUp/
IsSleeping, ResetCenterOfMass/ResetInertiaTensor and SweepTest.
`self:GetComponent("Rigidbody")` returns the same proxy.

GameObjects and Transforms expose `LookAt`:

```lua
local target = GameObject.Find("PlayerTarget")
self.gameobject.transform:LookAt(target.transform)
self.gameobject:LookAt(target)
self:LookAt(target)
nuts.look_at(id, target)
```

The engine makes the local `-Z` forward axis face the target and accounts for
parent rotation. Targets can be GameObjects, Transform proxies, entity IDs or
world-space `{x, y, z}` tables.

GameObjects can be enabled or disabled from Lua:

```lua
local door = GameObject.Find("Door")
door:SetEnabled(false)        -- this object only
door:SetEnabled(false, true)  -- include descendants
door.enabled = true           -- shorthand for this object only
print(door.activeSelf, door.activeInHierarchy)
nuts.set_enabled(door.id, true)
nuts.set_active(door.id, false)
print(nuts.is_enabled(door.id), nuts.is_active(door.id))
```

Disabled objects and disabled subtrees are skipped by rendering, viewport
picking, physics, particles, UI and script updates. The Inspector checkbox next
to the entity name toggles the local state.

If `on_reload` is absent, reload falls back to `on_start`. Engine state is
passed through `lua.set_app_data` / `app_data_mut::<RuntimeData>()` during each
callback, so the scene and input are borrowed safely without raw pointers or
unsafe casts. Runtime errors mark that entity's script as faulted and leave
other scripts running. A missing or syntactically broken `.lua` file is
reported to the Console instead of panicking; the entity's status becomes
`Error: ...` and the script stays locked until it is reloaded.

The global `nuts` API includes:

- Logging: `nuts.log`, `nuts.warn`
- Lookup: `nuts.find_entity(name)`, `nuts.get_name`, `nuts.set_name`
- Transform: `nuts.get_position`, `nuts.set_position`, `nuts.translate`,
  `nuts.get_rotation`, `nuts.set_rotation`, `nuts.rotate`, `nuts.get_scale`,
  `nuts.set_scale`, `nuts.look_at(id, target)`
- Appearance: `nuts.get_color`, `nuts.set_color`, `nuts.set_visible`
- Character animation: `nuts.play_animation(id, name_or_index,
  transition_seconds?, loop?)` (alias `nuts.playanimation`), `nuts.stop_animation`,
  `nuts.get_animation_names`, `nuts.get_current_animation` and
  `nuts.is_animation_finished`
- Textures: `nuts.get_texture`, `nuts.set_texture`, `nuts.set_uv_rect`,
  `nuts.set_unlit`
- Normal maps: `nuts.get_normal_map(id) -> path | nil`,
  `nuts.set_normal_map(id, path | nil)`, `nuts.get_normal_strength(id) -> f32 | nil`,
  `nuts.set_normal_strength(id, strength)` and
  `nuts.generate_normal_map(texture_path, strength?) -> generated_path | nil`
- Meshes: `nuts.get_mesh`, `nuts.set_mesh(id, path | nil)` and
  `nuts.spawn_model(name, path, x, y, z)`, which creates an entity with a
  `MeshRenderer` pointing at a `.obj` under `assets/`
- Lifetime: `nuts.spawn_primitive`, `nuts.spawn_empty`, `nuts.despawn`
- Physics: `nuts.get_velocity`, `nuts.set_velocity(id, x, y, z)`,
  `nuts.apply_impulse(id, x, y, z)`, `nuts.add_rigidbody(id,
  "static" | "dynamic" | "kinematic", restitution?)`, `nuts.add_box_collider`,
  `nuts.add_sphere_collider`, `nuts.raycast`, plus the Phase 13 API:
  `nuts.get_rigidbody(id)` (OO proxy), `nuts.add_force(id, x, y, z, mode?)`,
  `nuts.add_relative_force`, `nuts.add_torque`, `nuts.add_force_at_position`,
  `nuts.add_explosion_force`, `nuts.move_position`, `nuts.move_rotation`,
  `nuts.set_damping`, `nuts.set_constraints` and
  `nuts.set_collision_detection_mode`. Force modes accept either the
  `ForceMode.*` strings or integers `0..3`.
- Globals: `ForceMode`, `RigidbodyConstraints`,
  `RigidbodyInterpolation` and `CollisionDetectionMode`.
- Particles: `nuts.play_particles(id)`, `nuts.stop_particles(id, clear?)`,
  `nuts.restart_particles(id)`, `nuts.emit_particles(id, count)`,
  `nuts.set_particle_rate(id, rate)`, `nuts.set_particle_preset(id, path)`,
  `nuts.spawn_particle_effect(name, path, x, y, z) -> id` and
  `nuts.active_particle_count(id)`
- Lights: `nuts.spawn_directional_light(name, rx, ry, rz) -> id`,
  `nuts.spawn_point_light(name, x, y, z, range, intensity?) -> id`,
  `nuts.spawn_spot_light(name, x, y, z, range, outer_angle_deg, intensity?) -> id`,
  `nuts.set_light_color(id, r, g, b)`, `nuts.get_light_color(id) -> r, g, b | nil`,
  `nuts.set_light_intensity(id, intensity)`, `nuts.get_light_intensity(id) -> value | nil`,
  `nuts.set_light_range(id, range)`, `nuts.set_light_spot_angles(id, inner, outer)`
  and `nuts.set_light_enabled(id, enabled)`
- Graphics: the global `QualitySettings` proxy (`shadowDistance`,
  `shadowResolution`, `shadowFilter`, `shadowBias`, `shadowNormalBias`,
  `shadowsEnabled`, `maxActiveLights`, `maxLightDistance`,
  `iblReflections`, `reflectionIntensity`, `renderScale`,
  `detailDistanceMultiplier`, `tonemapping`, `exposure`, `contrast`,
  `saturation`, `fogEnabled`, `fogDensity`, `shadowCascadeCount`,
  `shadowCascadeSplitLambda`, `shadowCascadeBlend`, `debugVisualizeCascades`,
  `bloomEnabled`, `bloomThreshold`, `bloomSoftKnee`, `bloomIntensity`,
  `bloomRadius`, `bloomMipCount`) plus `ApplyPreset`,
  `SaveUserSettings` and `LoadUserSettings`, and the flat helpers
  `nuts.set_shadow_distance`, `nuts.set_shadow_resolution`,
  `nuts.set_shadow_filter`, `nuts.set_max_active_lights`,
  `nuts.set_max_light_distance`, `nuts.set_render_scale`,
  `nuts.set_detail_distance_multiplier`, `nuts.set_ibl_reflections`,
  `nuts.set_tonemapping`, `nuts.set_color_grading`,
  `nuts.apply_graphics_preset`, `nuts.save_user_graphics_settings` and
  `nuts.load_user_graphics_settings`
- Input and time: `nuts.is_key_down`, `nuts.was_key_pressed`, `nuts.axis`,
  `nuts.elapsed_time`

Key names are normalized to uppercase. `nuts.axis("A", "D")` returns `-1`, `0`
or `1`, and `was_key_pressed` is a one-frame edge. `InputState` also tracks
normalized mouse buttons and per-frame mouse delta for future camera and
gameplay bindings.

### Graphics settings from Lua

`QualitySettings` is a live proxy over `scene.environment`. Reading or assigning
a property changes the next rendered frame, and presets are only convenience
helpers; every field can be overridden afterward:

```lua
function on_start(id)
    QualitySettings.shadowDistance = 35.0
    QualitySettings.shadowResolution = 2048
    QualitySettings.shadowFilter = "SoftPcf"
    QualitySettings.maxActiveLights = 6
    QualitySettings.renderScale = 0.85
    QualitySettings.iblReflections = true
    QualitySettings.reflectionIntensity = 1.25
    QualitySettings.tonemapping = "AcesFilmic"
    QualitySettings.fogEnabled = true

    -- Optional starting point; individual overrides above still win.
    QualitySettings:ApplyPreset("High")
    QualitySettings.shadowDistance = 35.0

    QualitySettings:SaveUserSettings("saves/graphics.ron")
end

function on_update(id, dt)
    if nuts.was_key_pressed("F1") then
        QualitySettings:LoadUserSettings("saves/graphics.ron")
    end
end
```

The snake_case aliases (`shadow_distance`, `ibl_reflections_enabled`,
`fog_enabled`, and so on) are accepted everywhere. The flat `nuts.*` helpers
mirror the most common controls, while `QualitySettings` exposes every listed
field. `EnvironmentSettings::save_user_settings` / `load_user_settings` store
pretty RON and apply serde defaults when loading older files.

### Water surfaces from Lua

An entity with a `WaterComponent` exposes a `Water` proxy. Properties are
paired `Get`/`Set` methods, and `GetHeightAt` returns the world-space wave
height the renderer is drawing at that horizontal position:

```lua
function on_start(id)
    local water = nuts.get_gameobject(id):GetComponent("Water")
    water:SetWaveAmplitude(0.9)
    water:SetWaveFrequency(0.45)
    water:SetWaveSpeed(1.4)
    water:SetRippleStrength(0.4)
    water:SetShallowColor(0.10, 0.34, 0.40)
    water:SetDeepColor(0.01, 0.05, 0.12)
    water:SetReflectionStrength(0.8)
end

function on_update(id, dt)
    local water = nuts.get_gameobject(id):GetComponent("Water")
    local y = water:GetHeightAt(3.0, -2.0)
    -- Keep a floating object on the surface.
    nuts.set_position(floating_id, 3.0, y, -2.0)
end
```

`Size`, `Subdivisions`, `Enabled`, foam/depth/refraction/smoothness settings
and all three colors have matching getters and setters. The CPU sampler uses
the same wave constants and entity transform as `water.wgsl`, so gameplay and
rendering stay in sync.

The runtime checks each active script's file modification time. A changed file
is reloaded in place, its hooks are refreshed and the Console prints
`Hot-reloaded script: <path>`. The Lua Inspector provides a manual
`Reload Script` action that prints `Reloaded script: <path>`.

### Starter scripts

- `assets/scripts/hero_controller.lua` adds WASD / arrow movement, a sine bob,
  continuous Y rotation, a pulse color when `SPACE` is pressed, start logging and
  a rate-limited `on_collision` log so physics contacts show up in the Console.
- `assets/scripts/badge_spinner.lua` spins the child badge and gently pulses its
  tint without hiding the star texture.
- `assets/scripts/character_animation_controller.lua` crossfades Idle/Walk while
  holding W and plays a one-shot Attack on left-click; the character resumes the
  previous locomotion after the attack.

The Hero script preserves Inspector-edited X/Z positions while adding only the
change in bob height, so live editing remains responsive.

## Editor controls

- **Hierarchy**: true parent/child tree with expandable rows and stable-ID
  selection. The header shows the current scene file name (`default.nutscene`,
  or `untitled.nutscene`). Right-click empty space â†’ **Create** for Empty,
  3D Cube, 3D Plane, 2D Sprite Quad, 3D Model, Particle System, Directional
  Light, Point Light and Spot Light; right-click a row for Focus (F), Copy,
  Paste as Child, Duplicate, Rename and Delete. Focus selects the row and fits
  the whole object/subtree on screen. Dragging a row into the Assets tab saves
  that entity and its descendants as a `.nutprefab`.
- **Inspector**: edits the selected entity's name, enabled state, parent,
  position, rotation, scale, mesh primitive, visibility and material. The
  checkbox beside the name disables the GameObject and its active subtree;
  children still keep their own local checkbox state. The streamlined **Mesh
  Renderer** section exposes only *3D Mesh*, *Primitive*, *Visible*, *Material*
  and *Remove Component*; material fields (albedo/normal/emission textures,
  color, metallic, roughness, specular, emission strength, UV tiling, shading
  model, alpha mode) live in the Assets-tab material editor. A searchable
  material picker shows a 3D sphere thumbnail per row. The **Rigid Body**
  section mirrors Unity with Body Type/Is Kinematic, Use Gravity, mass,
  damping, restitution/friction, Interpolate and Collision Detection dropdowns,
  Freeze Position/Rotation constraints and an advanced sleep/COM/inertia panel.
  A **Collider** section edits the shape (Box half extents or Sphere radius),
  offset and trigger flag. A **Particle Emitter** section exposes all eight
  modules, gradient and burst editors, the render mode/texture/blend controls
  and **Save as .nutfx Asset...**. A **Light** section switches between
  Directional/Point/Spot and edits enabled, RGB color, intensity, range, spot
  inner/outer angles and Cast Shadows. Components can be added with
  `+ Add Component` (searchable: Mesh Renderer, Camera, Lua Script, Rigid Body,
  Collider, Particle Emitter, Light) or removed individually. Selecting
  **Lua Script** again adds another independent script section with its own
  picker and enabled/remove controls.
- **Lua Inspector**: shows a `Ready`, `Running` or `Error: ...` status badge,
  a `.lua` file picker, `Reload Script`, `Remove Script`, and editable public
  variables from the script's `public` table. Drop a `.lua` asset on the
  component header to attach or replace its script. GameObject and component
  public variables are assigned by dragging an entity from the Hierarchy; a
  component slot rejects entities that do not have that component. The
  component has no embedded script editor. Each additional Lua Script component
  has its own status/picker/variables block.
- **File menu**: `New Scene`, `Load Default Scene`, `Save Scene` (`Ctrl+S`, written
  to the active scene â€” `assets/scenes/default.nutscene` in the engine repo or
  `assets/scenes/main.nutscene` in a NutHub project), `Build Settings...` and
  `Build & Run`. Results are confirmed in the Console. `Save Scene` and building
  are disabled during Play and Pause. Closing the window or choosing `Exit` with
  unsaved edits opens an **Unsaved Changes** prompt with **Save and Close**,
  **Close Without Saving** and **Cancel**.
- **Tools menu**: lists the discovered editor tools (opening one focuses or adds
  its dock tab), opens the Lua Tool Studio, and reloads `assets/editor_tools`.
- **Editor tool tabs**: every `assets/editor_tools/*.lua` tool has a dock tab
  titled after its `tool_name`; the Grid & Scatter Spawner tab is open by
  default and tools hot-reload when their file changes. **Build Settings** is
  docked next to Assets and Console by default.
- **Assets tab**: single toolbar with breadcrumbs, search, *+ Import Asset...*
  (native file dialog), Refresh and a thumbnail-size slider; a collapsible
  folder/file tree with guide lines on the left; and a full-width thumbnail
  grid. Selecting a tile (or a tree file) shows the asset in the Inspector;
  right-click menus provide copy, paste, duplicate, rename and delete, and
  right-clicking blank space offers **Create â†’ Material**, Folder, Scene and Lua
  Script. `.nutmat` tiles get shaded 3D sphere previews and a **Materials**
  filter pill; materials support drag-and-drop onto entities, the Inspector and
  the viewport. Material/texture/normal-map pickers have a search field and an
  18 px row thumbnail. Texture tiles and asset details additionally expose the
  **Local AI Normal Map Generator** controls and generate/assign actions.
- **Edit menu**: `Undo` (`Ctrl+Z`) and `Redo` (`Ctrl+Shift+Z` / `Ctrl+Y`) with
  live undo/redo step counts, plus `Reset Camera`. History is disabled while
  Play Mode is active.
- **Status bar**: shows the active scene path, a `Saved` / `* Unsaved changes`
  indicator, entity count and current selection.
- **Scene Viewport**: left-click selects the entity under the cursor, or clears
  the selection on empty space. `Q` / `W` / `E` / `R` (or the header pills)
  switch Select / Move / Rotate / Scale and draw the matching gizmo; drag a
  handle to edit the transform. Hold RMB to look around and fly with WASD
  (Q/E down/up, Shift 3x), middle-drag orbits, scroll dollies (RMB+scroll
  changes fly speed), the header `3D` / `2D` toggle switches projection without
  framing, `F` frames the selected object (or the whole multi-selection) to fit
  its bounds, `Grid` toggles the reference grid,
  `Colliders` toggles the green physics wireframes; the **Game** tab previews the
  active main-camera framing. Camera speed lives in the Inspector's *Editor
  Camera* panel when nothing is selected.
- **Nothing selected**: the Inspector shows editor-camera pose, projection
  settings, scene statistics and frame statistics.

## Scene serialization

Scenes are stored as pretty-printed RON. IDs and parent links are plain
integers, so files remain readable and editable:

```ron
(
    entities: [
        (
            id: 3,
            name: "Hero Cube",
            transform: Some((
                position: (0.0, 0.5, 0.0),
                rotation_euler_deg: (0.0, 0.0, 0.0),
                scale: (1.0, 1.0, 1.0),
            )),
            mesh_renderer: Some((
                primitive: Cube,
                color: (0.98, 0.94, 0.86, 1.0),
                visible: true,
                material_path: Some("assets/materials/wooden_crate.nutmat"),
                texture_path: None,
                uv_rect: (0.0, 0.0, 1.0, 1.0),
                unlit: false,
                specular: 0.35,
                roughness: 0.45,
                normal_strength: 1.0,
            )),
            lua_script: Some((
                script_path: "assets/scripts/hero_controller.lua",
                enabled: true,
            )),
            extra_scripts: Some((
                scripts: [
                    (script_path: "assets/scripts/extra_effect.lua", enabled: true),
                ],
            )),
            rigid_body: Some((
                body_type: Kinematic,
                mass: 1.0,
                gravity_scale: 1.0,
                linear_velocity: (0.0, 0.0, 0.0),
                angular_velocity: (0.0, 0.0, 0.0),
                restitution: 0.35,
                friction: 0.5,
                lock_z: false,
                use_gravity: true,
                is_kinematic: true,
                linear_damping: 0.0,
                angular_damping: 0.05,
                interpolation: None,
                collision_detection_mode: Discrete,
                constraints: (
                    freeze_position_x: false,
                    freeze_position_y: false,
                    freeze_position_z: false,
                    freeze_rotation_x: false,
                    freeze_rotation_y: false,
                    freeze_rotation_z: false,
                ),
                center_of_mass: (0.0, 0.0, 0.0),
                inertia_tensor: (1.0, 1.0, 1.0),
                max_linear_velocity: 1000.0,
                max_angular_velocity: 2860.0,
                max_depenetration_velocity: 10.0,
                sleep_threshold: 0.005,
                detect_collisions: true,
            )),
            collider: Some((
                shape: Box(
                    half_extents: (0.5, 0.5, 0.5),
                ),
                offset: (0.0, 0.0, 0.0),
                is_trigger: false,
            )),
        ),
        (
            id: 4,
            name: "Child Badge Sprite",
            parent: Some(3),
            mesh_renderer: Some((
                primitive: SpriteQuad,
                color: (1.0, 1.0, 1.0, 1.0),
                visible: true,
                texture_path: Some("assets/textures/badge_star.png"),
                uv_rect: (0.0, 0.0, 1.0, 1.0),
                unlit: true,
            )),
            lua_script: Some((
                script_path: "assets/scripts/badge_spinner.lua",
                enabled: true,
            )),
        ),
    ],
)
```

`material_path`, `texture_path`, `uv_rect`, `unlit`, `specular`, `roughness`
and `normal_strength` default to `None`, `None`, `[0, 0, 1, 1]`, `false`,
`0.35`, `0.45` and `1.0`; `normal_map_path` is optional. Every Phase 12
material field and every Phase 13 Rigidbody field is `#[serde(default)]`, so
older `.nutscene` and `.nutprefab` files load unchanged. `rigid_body`,
`collider`, `particle_emitter`, `light` and `extra_scripts` are optional too. A
light entity serializes its component as:

```ron
light: Some((
    kind: Spot(
        range: 12.0,
        inner_angle_deg: 20.0,
        outer_angle_deg: 35.0,
    ),
    color: (0.9, 0.95, 1.0),
    intensity: 3.5,
    enabled: true,
    cast_shadows: true,
)),
```

`MeshRenderer` also accepts `mesh_path: Some("assets/models/...")` to render a
Wavefront OBJ instead of the primitive.

`nuts_player --headless` loads this file, creates a `ScriptRuntime`, runs
`on_start`, then steps the requested number of frames at `dt = 1/60` (60 by
default). Every frame runs `on_fixed_update`, simulates physics, dispatches
contacts, then runs `on_update`. It prints the manifest, each entity's
components and world positions at the start and end of the run, every Lua log
and the contact count.
The windowed player loads the same scene and runs the identical loop against a
swapchain instead.

## Rendering

The scene viewport renders into an offscreen `Rgba8UnormSrgb` color texture with
a `Depth32Float` depth buffer. The color view is registered with
`egui_wgpu::Renderer` and drawn inside a dockable egui tab.

Each frame uploads `RenderItem { world_matrix, primitive, color, texture_path,
uv_rect, unlit, specular, roughness, normal_map_path, normal_strength,
selected }` values. Cube, plane and sprite vertices carry per-face normals,
tangents, UVs and material parameters and are transformed by each item's world
matrix on the CPU, then grouped into one vertex buffer **per `(albedo, normal
map)` pair**. `SceneRenderer` caches one `wgpu::Texture`, sampler and bind group
per material/texture configuration (with a 1Ã—1 white albedo fallback and a 1Ã—1
`[128, 128, 255, 255]` normal fallback), so entities sharing materials still
draw in one batch. Albedo textures are uploaded as `Rgba8UnormSrgb`; normal maps
are uploaded separately as linear `Rgba8Unorm`; emission maps share the sRGB
path. Samplers use repeat addressing, which lets a material tile a texture through
`uv_rect` (the ground uses `0,0,8,8`) while other meshes show a sub-rect of an
atlas.

`SceneUniforms` follows the WGSL uniform layout exactly: view-projection,
inverse view-projection, camera position, procedural sky/ground/fog colors,
granular environment controls, sun direction and an array of up to 16 packed
lights (position/kind, direction/range, color/intensity and spot cone cosines).
The environment values come from `EnvironmentSettings` through
`SceneRenderer::set_environment_settings`. The fragment shader builds a
world-space TBN basis from the interpolated normal and tangent, samples the
linear normal map, scales its X/Y components by the material's normal strength
and reconstructs the shaded normal. It applies the material base color,
metallic/roughness/specular/emission, UV tiling and alpha mode, and then either:

- evaluates Cook-Torrance GGX diffuse/specular for directional, point and spot
  lights using the perturbed normal, over procedural sky/ground ambient and an
  analytical specular-IBL reflection term (Karis environment BRDF, roughness
  blur, sun lobe and reflection intensity), or
- returns the albedo untouched for `unlit` items (sprites, grid, gizmo helpers,
  collider wireframes).

Directional shadows use one to three cascades driven by the configured
`shadow_distance`, split lambda and blend fraction, dynamically resized
`shadow_resolution` (512/1024/2048/4096), normal-offset bias and one of three
explicit kernels: Hard (1 tap), Medium Poisson (4 taps) or Soft PCF (9 taps).
Cascades are packed into a `Depth32Float` texture array, fitted to camera
frustum slices and texel-snapped so static shadows do not swim while the camera
moves; `debug_visualize_cascades` tints them green, yellow and blue. The
procedural sky pass draws the zenith/horizon/ground gradient and sun disk behind
the scene; distance fog is applied when enabled. The opaque and transparent
passes write linear HDR to `Rgba16Float`, a half-resolution dual-Kawase bloom
chain runs at the configured threshold, knee, radius, intensity and mip count,
and the post pass performs the single HDR-to-LDR resolve with exposure,
ACES/Reinhard/None tonemapping, contrast and saturation. The 3D scene target is
scaled by `render_scale` and composited at full resolution, and editor
grid/gizmos, selection outlines, world-space UI and screen-space UI are drawn
after post directly onto the LDR target so they stay crisp and never bloom.
Point and spot attenuation use a smooth windowed distance falloff; spot lights
add a smoothstep-like inner/outer cone term. Selected entities receive a bright
orange wireframe outline. Every light draws a small tinted octahedron icon, and
the selected light adds its gold range/cone gizmo. When `Colliders` is enabled,
every `Collider` is drawn as bright green lines - 12 edges for boxes and three
axis rings for spheres - using the always-on-top line pipeline.

Active `WaterComponent` surfaces render in a dedicated transparent pass using
the opaque color/depth snapshots. `water.wgsl` evaluates four Gerstner-style
waves plus scrolling ripple normals, reconstructs scene depth for shallow/deep
color absorption and shoreline foam, samples the procedural sky for reflection,
adds sun glints and applies a depth-tested refraction offset. The generated
water grid is cached per size/subdivision pair, so changing wave or color
settings never rebuilds geometry.

`GpuContext::render_standalone_scene` reuses the same scene passes but renders
straight to the window surface with a cached depth attachment instead of the
editor's offscreen target + egui pass, which is what the standalone player uses.

Resizing is clamped to `1..=4096` pixels so minimized or extreme viewport sizes
never request invalid textures.

## Validation

```powershell
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo test --workspace
cargo run -p nuts_player -- --headless
cargo run -p nuts_player   # windowed smoke test, ESC to close
cargo run -p nuts_hub      # project manager
```

The test suite covers hierarchy transform propagation, cycle/missing-parent
safety, duplicate subtree IDs, RON round-tripping (including legacy scenes
without texture, physics, particle, light or normal-map fields), scene snapshot
restoration, input edges and axes, viewport ray picking (ray/primitive
intersections, `Scene::pick_entity` and mesh-less light picking), light component
RON round-trips, active-light world position/direction resolution and
disabled-light filtering, Lua transform/input mutation, broken-script isolation,
hot-reload detection, renderer primitive bounds and selection geometry, the WGSL
uniform layout and light gizmo geometry, specular/roughness material uploads,
linear normal-texture format assertions, tangent validity on primitives and OBJ
meshes, albedo/normal batching, texture-aware geometry and collider wireframes,
the physics solver (falling and settling boxes, restitution-driven bounce height,
kinematic pushing, trigger contacts that do not move bodies, Lua `on_collision`
callbacks with impulses, the Lua physics/texture API round trip and physics
raycast accuracy), the Lua light spawn, normal-map configure and normal-map
generate APIs, flat-color and contrast normal generation with `invert_height`, generated
normal-map asset discovery, the `GameManifest` defaults and RON round trip
(including partial manifests), the bundle exporter (assets copied,
`assets/editor_tools` excluded, player aliases, reports and stale-bundle
cleanup), `Scene::resolve_main_camera()` (main-flag preference, first-camera
fallback, default camera and hero framing), `EditHistory` (undo/redo walking,
redo-branch truncation, duplicate-state skipping, the 100-state bound and
saved-point tracking), the OBJ loader (all index forms, relative indices, fan
triangulation, flat normals, tangent basis and exact AABBs for the three starter
models), custom-mesh ray picking, the asset catalog (folders first, recursive
discovery, freeform folder creation, imports into custom folders and asset moves
with collision checks), horizontal-plane ray drops and generated thumbnails.
Phase 19 tests cover `EnvironmentSettings` defaults/clamping/presets and legacy
`.nutscene` aliases, pretty-RON user graphics settings, camera-aware light
importance culling and fade distance, the expanded WGSL uniform layout, and Lua
`QualitySettings` property writes, flat `nuts.*` helpers, presets and
save/load persistence. Phase 32 tests cover CSM split/frustum-corner/texel-snap
math, `WaterComponent` clamping and RON round trips, CPU wave heights and normals
matching hand evaluation, world-space `GetHeightAt` transforms, CSM/bloom
`QualitySettings` round trips and the Lua water proxy. Phase 36 tests cover the
flat 64 x 64 starter mesh with 8,192 marked-boundary triangles, cohesive
area-weighted SculptN hills with local split/collapse remeshing under the
triangle cap, horizontal side-wall extrusion on steep strokes, locked Flatten
and Move stroke planes with unchanged vertex weights, and a debug-build
performance budget of under 100 ms for a raycast plus ten live stamps. Terrain
physics tests drop a dynamic body onto the dynamic mesh without a collision
mesh, picking raycasts the same triangles, and Lua terrain sphere stamps remain
covered. All WGSL files are also parsed and validated with naga during
development so shader errors fail fast.
`assets/scenes/default.nutscene` â†” `Scene::default_scene()` sync test keeps the
starter scene honest. NutHub tests cover `Scene::blank_scene()` (empty scene,
clean RON round trip), blank project provisioning (empty scene, manifest,
metadata, no default asset folders or starter files, frozen binaries), explicit
binary upgrades, registry deduplication/round-tripping and adopting an existing
`game.nutproj` folder. Scripting tests cover `GameObject.Find`, tags, layers,
component lookup and the collided GameObject passed to collision callbacks.

## Version set

| Crate | Resolved version |
| --- | --- |
| egui | 0.36.2 |
| egui-wgpu | 0.36.2 |
| egui-winit | 0.36.2 |
| egui_dock | 0.21.1 |
| wgpu | 30.0.1 |
| winit | 0.30.13 |
| glam | 0.34.1 |
| hecs | 0.11.2 |
| bytemuck | 1.25.2 |
| ron | 0.12.2 |
| thiserror | 2.0.21 |
| pollster | 0.4.0 |
| env_logger | 0.11.11 |
| log | 0.4.34 |
| image | 0.25 (PNG, JPEG and BMP decoding) |
| windows-sys | 0.61 (native Windows asset-import dialog) |
| rfd | 0.15 (native folder picker for NutHub) |
| mlua | 0.10.5 (Lua 5.4, vendored) |




"# NUTSENGINE" 
