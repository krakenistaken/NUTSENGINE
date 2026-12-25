//! Prefab assets: reusable entity subtrees stored as `.nutprefab` files.
//!
//! A prefab captures one entity, all of its descendants and every serializable
//! component (transforms, parent links, meshes, scripts, physics, colliders,
//! cameras and particle emitters). Instantiating a prefab assigns fresh stable
//! IDs and remaps parent links, so copies are fully independent.

use std::fs;
use std::path::Path;

use glam::Vec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::scene::{EntityData, EntityId, Scene, SceneData, Transform};

/// File extension used by prefab assets.
pub const PREFAB_EXTENSION: &str = "nutprefab";

/// One reusable entity subtree serialized as pretty RON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Prefab {
    pub entities: Vec<EntityData>,
}

/// Errors produced while reading or writing `.nutprefab` files.
#[derive(Debug, Error)]
pub enum PrefabError {
    #[error("prefab I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to serialize prefab: {0}")]
    Serialize(#[from] ron::Error),
    #[error("failed to parse prefab: {0}")]
    Deserialize(#[from] ron::error::SpannedError),
    #[error("prefab contains no root entity")]
    MissingRoot,
}

impl Prefab {
    /// Capture `entity` and every descendant as a standalone prefab.
    ///
    /// The captured root's parent link is cleared, so dragging a child into the
    /// Assets tab stores just that branch.
    pub fn from_entity(scene: &Scene, entity: EntityId) -> Option<Self> {
        let snapshot = scene.subtree_snapshot(entity)?;
        Some(Self {
            entities: snapshot.entities,
        })
    }

    /// Write this prefab as pretty RON.
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> Result<(), PrefabError> {
        let text = ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())?;
        fs::write(path, text)?;
        Ok(())
    }

    /// Read a `.nutprefab` file.
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, PrefabError> {
        let text = fs::read_to_string(path)?;
        Ok(ron::from_str(&text)?)
    }

    pub fn entity_count(&self) -> usize {
        self.entities.len()
    }

    /// Name of the prefab root, if the file is well-formed.
    pub fn root_name(&self) -> Option<&str> {
        self.entities
            .iter()
            .find(|entity| entity.parent.is_none())
            .map(|entity| entity.name.as_str())
    }

    /// Instantiate the prefab into `scene`.
    ///
    /// The new root is attached to `parent` when supplied. `position` overrides
    /// the saved root position (used by viewport drops) while keeping the saved
    /// rotation and scale, so relative child transforms are preserved.
    pub fn instantiate(
        &self,
        scene: &mut Scene,
        parent: Option<EntityId>,
        position: Option<Vec3>,
    ) -> Option<EntityId> {
        let root = scene.insert_subtree(
            SceneData {
                entities: self.entities.clone(),
                environment: crate::EnvironmentSettings::default(),
                tags: Vec::new(),
                layers: Vec::new(),
            },
            parent,
            None,
        )?;

        if let Some(position) = position {
            if let Some(entity) = scene.find_by_id(root) {
                let transform = scene
                    .world()
                    .get::<&Transform>(entity)
                    .ok()
                    .map(|value| *value);
                if let Some(mut transform) = transform {
                    transform.position = position;
                    scene.insert_component(root, transform);
                }
            }
            scene.update_world_transforms();
        }
        Some(root)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::particles::{ParticleConfig, ParticleEmitter};
    use crate::scene::{LuaScript, MeshRenderer, PrimitiveKind};

    fn sample_scene() -> (Scene, EntityId, EntityId) {
        let mut scene = Scene::empty();
        let root = scene.create_entity(
            "Turret",
            Transform::from_translation(Vec3::new(1.0, 2.0, 3.0)),
        );
        scene.insert_component(
            root,
            MeshRenderer::new(PrimitiveKind::Cube, [0.8, 0.4, 0.2, 1.0])
                .with_texture("assets/textures/crate_box.png"),
        );
        scene.insert_component(
            root,
            LuaScript {
                script_path: "assets/scripts/hero_controller.lua".to_owned(),
                enabled: true,
                ..Default::default()
            },
        );
        let barrel = scene.create_entity(
            "Barrel",
            Transform::from_translation(Vec3::new(0.0, 0.5, 0.0)),
        );
        scene.set_parent(barrel, Some(root));
        let mut config = ParticleConfig::default();
        config.main.max_particles = 42;
        scene.insert_component(barrel, ParticleEmitter::new(config));
        scene.update_world_transforms();
        (scene, root, barrel)
    }

    #[test]
    fn prefab_captures_and_instantiates_the_whole_subtree() {
        let (scene, root, _) = sample_scene();
        let prefab = Prefab::from_entity(&scene, root).expect("prefab");
        assert_eq!(prefab.entity_count(), 2);
        assert_eq!(prefab.root_name(), Some("Turret"));

        let mut target = Scene::empty();
        let instance = prefab
            .instantiate(&mut target, None, Some(Vec3::new(-4.0, 0.5, 2.0)))
            .expect("instantiate");
        assert_eq!(target.name_of(instance).as_deref(), Some("Turret"));
        let children = target.children_of(instance);
        assert_eq!(children.len(), 1);
        let child = children[0];
        assert_eq!(target.name_of(child).as_deref(), Some("Barrel"));

        let entity = target.find_by_id(instance).expect("root entity");
        let transform = target
            .world()
            .get::<&Transform>(entity)
            .map(|value| *value)
            .expect("transform");
        assert_eq!(transform.position, Vec3::new(-4.0, 0.5, 2.0));

        let mesh = target
            .world()
            .get::<&MeshRenderer>(entity)
            .map(|value| (*value).clone())
            .expect("mesh");
        assert_eq!(
            mesh.texture_path.as_deref(),
            Some("assets/textures/crate_box.png")
        );
        let script = target
            .world()
            .get::<&LuaScript>(entity)
            .map(|value| (*value).clone())
            .expect("script");
        assert_eq!(script.script_path, "assets/scripts/hero_controller.lua");

        let child_entity = target.find_by_id(child).expect("child entity");
        let emitter = target
            .world()
            .get::<&ParticleEmitter>(child_entity)
            .map(|value| (*value).clone())
            .expect("emitter");
        assert_eq!(emitter.config.main.max_particles, 42);

        // Two instances never share IDs.
        let second = prefab.instantiate(&mut target, None, None).expect("second");
        assert_ne!(second, instance);
        assert_ne!(target.children_of(second)[0], child);
    }

    #[test]
    fn prefab_ron_round_trips_through_disk() {
        let (scene, root, _) = sample_scene();
        let prefab = Prefab::from_entity(&scene, root).expect("prefab");
        let path = std::env::temp_dir().join(format!(
            "nuts_prefab_{}_{}.nutprefab",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        prefab.save_to_file(&path).expect("save prefab");
        let loaded = Prefab::load_from_file(&path).expect("load prefab");
        assert_eq!(loaded, prefab);
        fs::remove_file(path).ok();
    }

    #[test]
    fn prefab_can_be_parented_to_an_existing_entity() {
        let (scene, root, _) = sample_scene();
        let prefab = Prefab::from_entity(&scene, root).expect("prefab");

        let mut target = Scene::empty();
        let parent = target.create_entity("Holder", Transform::default());
        let instance = prefab
            .instantiate(&mut target, Some(parent), None)
            .expect("instantiate");
        assert_eq!(target.parent_of(instance), Some(parent));
    }
}
