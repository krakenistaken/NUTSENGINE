//! Core data types for NUTSSTUDIO: cameras, controllers, scenes and physics.

pub mod ai_agent;
pub mod animator;
pub mod assets;
pub mod camera;
pub mod character;
pub mod collider_handles;
pub mod controllers;
pub mod csm;
pub mod debug;
pub mod fbx;
pub mod history;
pub mod hub;
pub mod input;
pub mod light;
pub mod material;
pub mod mesh;
pub mod mesh_collider;
pub mod normal_gen;
pub mod particles;
pub mod physics;
pub mod picking;
pub mod post;
pub mod prefab;
pub mod project;
pub mod render;
pub mod scene;
pub mod terrain;
pub mod ui;
pub mod water;

pub use ai_agent::{
    agent_tool_definitions, build_project_symbol_map, chat_completion, chat_url,
    default_curated_models, estimate_tokens, execute_agent_tool, execute_agent_tool_with_scene,
    fetch_available_models, filter_models, lookup_model_pricing, lookup_model_pricing_by_id,
    models_url, parse_chat_completion_model, parse_models_json, parse_models_json_flexible,
    parse_models_response, resolve_base_url, run_agent_session, summarize_scene, AgentEvent,
    AgentHistoryMessage, AgentRunRequest, AgentSandboxRunner, AgentToolInvocation,
    AgentToolSession, AiModelInfo, AiProvider, AiSettings, ChatCompletion, ChatCostTracker,
    ChatMessage, TokenUsage, AGENT_SYSTEM_PROMPT, AI_SETTINGS_FILE,
};
pub use animator::{
    animator_revision, apply_animator_pose, clear_animator_cache, default_controller_path,
    evaluate_animator_pose, evaluate_motion_pose, invalidate_animator_cache, layer_bone_mask,
    load_animator_cached, step_animator_component, step_animator_runtime, ActiveTransition,
    AnimationEventMarker, AnimatorComponent, AnimatorCondition, AnimatorControllerAsset,
    AnimatorError, AnimatorLayer, AnimatorLayerRuntime, AnimatorMotion, AnimatorParamValue,
    AnimatorParameter, AnimatorState, AnimatorTransition, Blend1DEntry, ConditionOp,
};
pub use assets::{
    copy_asset_to_folder, create_animator_asset, create_folder, create_scene_asset,
    create_script_asset, delete_asset, duplicate_asset, import_external_asset,
    import_file_to_folder, move_asset_to_folder, rename_asset, AssetCatalog, AssetEntry, AssetKind,
    ImportError, ASSETS_ROOT,
};
pub use camera::{Camera, Frustum, ProjectionMode, DEFAULT_FOV_Y, DEFAULT_ORTHO_SIZE};
pub use character::{
    clear_character_cache, invalidate_character_cache, load_character_cached, AnimationClip, Bone,
    BoneTrack, CharacterAsset, CharacterComponent, CharacterError, Skeleton, SkinnedMeshData,
    SkinnedVertex, TransformKey, DEFAULT_ANIMATION_TRANSITION, MAX_BONES,
};
pub use collider_handles::{
    apply_collider_handle_drag, capsule_total_half_height, compute_collider_handles_local,
    ColliderHandleId, MIN_COLLIDER_EXTENT,
};
pub use controllers::{FlyCameraController, OrbitCameraController};
pub use csm::{
    compute_csm_splits, compute_stabilized_cascade_matrix, csm_frustum_corners, MAX_SHADOW_CASCADES,
};
pub use debug::DebugLine;
pub use fbx::{import_fbx_into_project, FbxError, FbxImportOutcome};
pub use history::{EditHistory, HistoryState, DEFAULT_HISTORY_LIMIT};
pub use hub::{
    create_blank_project, default_parent_dir, registry_path, relative_time, sanitize_project_name,
    unix_now, upgrade_project_binaries, HubError, NutHubProject, NutHubRegistry, HUB_PROJECT_FILE,
    HUB_REGISTRY_FILE, HUB_STARTUP_SCENE,
};
pub use input::{InputState, MouseButton};
pub use light::{LightComponent, LightKind, ResolvedLight};
pub use material::{AlphaMode, MaterialAsset, MaterialError, ShadingModel};
pub use mesh::{MeshAsset, MeshError, MeshVertex};
pub use mesh_collider::{
    closest_point_on_triangle, ray_aabb as mesh_collider_ray_aabb,
    ray_triangle as mesh_collider_ray_triangle, MeshColliderGeometry,
};
pub use normal_gen::{
    generate_normal_map_for_asset, generate_normal_map_rgba, NormalGenError, NormalGenParams,
};
pub use particles::{
    CollisionAndRendererModule, ColorGradient, ColorOverLifetimeModule, EmissionModule,
    EmitterShape, MainModule, ParticleBlendMode, ParticleBurst, ParticleConfig, ParticleEmitter,
    ParticleError, ParticleInstance, ParticleRenderMode, ParticleRng, ParticleSystemState,
    RangeValue, RenderedParticle, ShapeModule, SimulationSpace, SizeCurveMode,
    SizeOverLifetimeModule, TextureSheetModule, VelocityOverLifetimeModule, MAX_PARTICLES,
    PARTICLE_GRAVITY,
};
pub use physics::{
    BodyType, Collider, ColliderBounds, ColliderShape, CollisionDetectionMode, CollisionEvent,
    CollisionState, ForceMode, FreezeRotation, PhysicsHit, RigidBody, RigidbodyConstraints,
    RigidbodyInterpolation, MAX_PHYSICS_STEP,
};
pub use picking::Ray;
pub use post::{
    BloomSettings, ChromaticAberrationSettings, ColorGradingSettings, FilmGrainSettings,
    PostProcessSettings, PostProcessVolume, VignetteSettings,
};
pub use prefab::{Prefab, PrefabError, PREFAB_EXTENSION};
pub use project::{
    export_game_bundle, sanitize_product_name, BuildError, BuildReport, BuildTarget, GameManifest,
    PackedAsset, BUNDLE_ASSET_EXTENSIONS, EDITOR_TOOLS_DIRECTORY, GAME_MANIFEST_FILE,
};
pub use render::{
    EnvironmentSettings, EnvironmentSettingsError, RenderSettings, ShadowFilterMode,
    TonemappingMode,
};
pub use scene::{
    CameraComponent, EntityData, EntityId, ExtraLuaScripts, GameObjectInfo, LuaScript,
    LuaScriptValue, MeshRenderer, Name, Parent, PrimitiveKind, Scene, SceneData, SceneError,
    Transform, WorldTransform, CAMERA_TARGET_DISTANCE, DEFAULT_LAYERS, DEFAULT_SCENE_PATH,
    DEFAULT_TAGS,
};

pub use terrain::{
    orthonormal_tangent, DynamicMesh, SculptTool, SculptVertex, TerrainBrush, TerrainBrushAxis,
    TerrainBrushKind, TerrainComponent, TerrainComponentRef, TerrainLayer, TerrainMeshData,
    TerrainMeshEntry, TerrainMeshVertex, TerrainScatteredMeshInstance, TerrainToolCategory,
    TriSpatialGrid, DEFAULT_DETAIL_SIZE, DEFAULT_TERRAIN_SIZE, DEFAULT_TERRAIN_SUBDIVISIONS,
    MAX_TERRAIN_TRIANGLES, TERRAIN_GRID_CELL_SIZE,
};

pub use ui::{
    AnchorPreset, CanvasRenderMode, CanvasScaleMode, GridAxis, GridConstraint, LayoutGroupKind,
    RectTransform, ResolvedUiElement, SliderDirection, TextAlignment, UiButton, UiCanvas,
    UiColorTransitions, UiEvent, UiFillMethod, UiImage, UiImageType, UiInteractionState,
    UiLayoutElement, UiLayoutGroup, UiPadding, UiPanel, UiRect, UiSlider, UiText, UiToggle,
};

pub use water::{
    water_wave_height, water_wave_normal, WaterComponent, WATER_WAVE_AMPLITUDES,
    WATER_WAVE_DIRECTIONS, WATER_WAVE_FREQUENCIES, WATER_WAVE_PHASES, WATER_WAVE_SPEEDS,
};

/// Display name of the engine.
pub const ENGINE_NAME: &str = "NUTSSTUDIO";
/// Core crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
