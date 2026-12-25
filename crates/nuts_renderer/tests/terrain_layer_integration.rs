//! End-to-end terrain layer test.
//!
//! The editor and standalone player both use `collect_terrain_draws` to submit
//! terrain, and `pack_terrain_mesh` / `terrain_layer_binding_descriptor` are the
//! production helpers used by the GPU upload and bind-group builders. This test
//! drives those exact helpers from a real `Scene`, so a regression between
//! painted CPU weights and the GPU inputs is caught without reimplementing the
//! blending math in the test.

use glam::{Mat4, Vec3};
use nuts_core::{
    EntityId, MeshRenderer, Scene, SculptTool, TerrainComponent, TerrainLayer, Transform,
};
use nuts_renderer::scene_renderer::GpuTerrainVertex;
use nuts_renderer::{
    collect_terrain_draws, pack_terrain_mesh, terrain_generic_material,
    terrain_layer_binding_descriptor, TerrainAlbedoSlot, TerrainNormalSlot,
};

const GRASS: &str = "assets/textures/terrain_grass.png";
const ROCK: &str = "assets/textures/terrain_rock.png";
const LAYER_ONE_TINT: [f32; 4] = [0.6, 0.6, 0.6, 1.0];

fn clone_terrain(scene: &Scene, id: EntityId) -> TerrainComponent {
    let entity = scene.find_by_id(id).expect("terrain entity exists");
    let guard = scene
        .world()
        .get::<&TerrainComponent>(entity)
        .expect("terrain component exists");
    (*guard).clone()
}

fn vertices_near<'a>(
    vertices: &'a [GpuTerrainVertex],
    target: Vec3,
    radius: f32,
) -> Vec<&'a GpuTerrainVertex> {
    vertices
        .iter()
        .filter(|vertex| Vec3::from_array(vertex.position).distance(target) <= radius)
        .collect()
}

#[test]
fn painted_terrain_layers_reach_extracted_gpu_vertices_and_bindings() {
    let mut scene = Scene::new();
    let id = scene.create_terrain("Terrain", Transform::default());

    // Layer 0 grass, Layer 1 intentionally empty/gray, Layer 2 rock.
    let mut terrain = clone_terrain(&scene, id);
    terrain.layers = vec![
        TerrainLayer::new("Grass", GRASS),
        TerrainLayer::new("Dirt", ""),
        TerrainLayer::new("Rock", ROCK),
    ];
    terrain.layers[1].tint_color = LAYER_ONE_TINT;
    terrain.dynamic_remesh = false;
    terrain.auto_decimate_flat = false;
    terrain.tool = SculptTool::PaintLayer;
    terrain.brush_radius = 3.0;
    terrain.brush_strength = 1.0;
    let initial_revision = terrain.revision;

    // Paint Layer 1 over the origin, then insert exactly like the editor's
    // terrain stroke path.
    terrain.selected_layer = 1;
    terrain.sculpt_at(Vec3::ZERO, Vec3::ZERO, 1.0, false);
    assert!(
        terrain.revision > initial_revision,
        "painting must invalidate the terrain GPU vertex cache"
    );
    let revision_after_layer_one = terrain.revision;
    scene.insert_component(id, terrain);

    // Re-read through the Scene and paint Layer 2 near (5, 0, 0).
    let mut terrain = clone_terrain(&scene, id);
    terrain.selected_layer = 2;
    terrain.sculpt_at(Vec3::new(5.0, 0.0, 0.0), Vec3::ZERO, 1.0, false);
    assert!(
        terrain.revision > revision_after_layer_one,
        "the second paint must invalidate the terrain GPU vertex cache again"
    );
    let final_revision = terrain.revision;
    scene.insert_component(id, terrain);

    // Real editor extraction path.
    let draws = collect_terrain_draws(&scene, true);
    assert_eq!(draws.len(), 1, "exactly one terrain should be submitted");
    let draw = &draws[0];
    assert_eq!(draw.entity_id, id);
    assert_eq!(
        draw.terrain.revision, final_revision,
        "renderer must see the revision produced by the paint edits"
    );
    assert!(!draw.show_wireframe);

    // Terrain must only be rendered through TerrainDraw. If a MeshRenderer also
    // existed, the generic pipeline would draw the same entity and Layer 0
    // could tint it through the generic material.
    let entity = scene.find_by_id(id).unwrap();
    assert!(
        scene.world().get::<&MeshRenderer>(entity).is_err(),
        "terrain must not also be submitted through the generic mesh path"
    );

    // Real GPU-builder path: pack the extracted terrain exactly as the renderer
    // uploads it.
    let packed = pack_terrain_mesh(&draw.terrain).expect("painted terrain has live triangles");
    assert!(!packed.indices.is_empty());

    let origin = vertices_near(&packed.vertices, Vec3::ZERO, 0.1);
    assert!(!origin.is_empty(), "expected a vertex at the origin");
    for vertex in &origin {
        assert!(
            vertex.layer_weights[1] > 0.9,
            "origin vertex must be Layer 1, weights={:?}",
            vertex.layer_weights
        );
        assert!(
            vertex.layer_weights[0] < 0.1,
            "origin vertex must not remain Layer 0, weights={:?}",
            vertex.layer_weights
        );
    }

    let five = vertices_near(&packed.vertices, Vec3::new(5.0, 0.0, 0.0), 0.1);
    assert!(!five.is_empty(), "expected a vertex at (5, 0, 0)");
    for vertex in &five {
        assert!(
            vertex.layer_weights[2] > 0.9,
            "(5,0,0) vertex must be Layer 2, weights={:?}",
            vertex.layer_weights
        );
        assert!(
            vertex.layer_weights[0] < 0.1,
            "(5,0,0) vertex must not remain Layer 0, weights={:?}",
            vertex.layer_weights
        );
    }

    let layer_one_vertices = packed
        .vertices
        .iter()
        .filter(|vertex| vertex.layer_weights[1] > 0.9)
        .count();
    let layer_two_vertices = packed
        .vertices
        .iter()
        .filter(|vertex| vertex.layer_weights[2] > 0.9)
        .count();
    assert!(
        layer_one_vertices > 0,
        "no packed vertex reached Layer 1 despite painting it"
    );
    assert!(
        layer_two_vertices > 0,
        "no packed vertex reached Layer 2 despite painting it"
    );

    // Four independent slots: grass, white fallback, rock, white fallback.
    // Layer 1 must never inherit Layer 0's texture.
    let descriptor = terrain_layer_binding_descriptor(&draw.terrain);
    assert_eq!(
        descriptor.albedo_slots,
        [
            TerrainAlbedoSlot::Texture(GRASS.to_owned()),
            TerrainAlbedoSlot::WhiteFallback,
            TerrainAlbedoSlot::Texture(ROCK.to_owned()),
            TerrainAlbedoSlot::WhiteFallback,
        ]
    );
    assert_eq!(
        descriptor.normal_slots,
        std::array::from_fn(|_| TerrainNormalSlot::FlatNormalFallback)
    );

    // The shared generic instance only carries the transform. Its material
    // albedo must stay white and untextured, never grass.
    let generic = terrain_generic_material(Mat4::IDENTITY);
    assert_eq!(generic.color, [1.0; 4]);
    assert!(generic.texture_path.is_none());
    assert!(generic.normal_map_path.is_none());
}
