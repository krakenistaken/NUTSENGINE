//! Viewport ray construction and local-space primitive picking.
//!
//! The editor builds a [`Ray`] from a click inside the Scene Viewport with
//! [`Camera::viewport_ray`] and asks [`Scene::pick_entity`] for the closest
//! visible mesh entity. Intersections are computed in each entity's local
//! space, which keeps the primitive tests exact for cubes, ground planes and
//! sprite quads under any translation, rotation or scale.

use std::path::Path;

use glam::{Mat4, Vec2, Vec3};

use crate::character::{load_character_cached, CharacterComponent};
use crate::mesh::MeshAsset;
use crate::LightComponent;
use crate::{
    Camera, EntityId, MeshRenderer, PrimitiveKind, Scene, TerrainComponent, WorldTransform,
};

/// A world-space picking ray with a normalized direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    /// Start of the ray (the near plane point for viewport picking).
    pub origin: Vec3,
    /// Normalized direction the ray travels in.
    pub direction: Vec3,
}

impl Ray {
    /// Build a ray from an origin and a direction; the direction is normalized.
    pub fn new(origin: Vec3, direction: Vec3) -> Self {
        Self {
            origin,
            direction: direction.normalize_or_zero(),
        }
    }

    /// World-space point at `distance` units from the ray origin.
    pub fn at(&self, distance: f32) -> Vec3 {
        self.origin + self.direction * distance
    }

    /// Intersect the ray with a unit primitive expressed in the same space.
    ///
    /// The returned value is the ray parameter measured in units of this ray's
    /// direction length. When the ray is a local-space copy of a world ray
    /// (whose direction was scaled by the inverse world matrix but not
    /// renormalized), the parameter equals the world-space distance along the
    /// original ray, so hits from different entities stay comparable.
    pub fn intersect_primitive(&self, primitive: PrimitiveKind) -> Option<f32> {
        let min = Vec3::splat(-0.5);
        let max = Vec3::splat(0.5);
        match primitive {
            // Local AABB spanning [-0.5, 0.5]^3.
            PrimitiveKind::Cube => intersect_aabb(self.origin, self.direction, min, max),
            // Local XZ quad: |x|, |z| <= 0.5 at y = 0.
            PrimitiveKind::Plane => intersect_quad(self.origin, self.direction, 1, 0, 2),
            // Local XY quad: |x|, |y| <= 0.5 at z = 0.
            PrimitiveKind::SpriteQuad => intersect_quad(self.origin, self.direction, 2, 0, 1),
        }
    }

    /// Re-express this ray in the local space of an entity.
    pub fn in_local_space(&self, inverse_world: &Mat4) -> Self {
        Self {
            origin: inverse_world.transform_point3(self.origin),
            direction: inverse_world.transform_vector3(self.direction),
        }
    }

    /// World-space intersection with the horizontal plane `y = plane_y`.
    ///
    /// Used by the editor to turn a viewport drag-and-drop into a ground
    /// position. Returns `None` for rays parallel to the plane; the hit may be
    /// behind the ray origin, which callers detect by checking the ray
    /// direction.
    pub fn intersect_horizontal_plane(&self, plane_y: f32) -> Option<Vec3> {
        if self.direction.y.abs() < 1.0e-6 {
            return None;
        }
        let distance = (plane_y - self.origin.y) / self.direction.y;
        Some(self.at(distance))
    }

    /// World-space intersection with an infinite plane through `point`.
    ///
    /// Returns `None` when the ray is parallel to the plane. A negative
    /// intersection distance is allowed, which keeps the helper useful for
    /// math on planes behind the ray origin.
    pub fn intersect_plane(&self, point: Vec3, normal: Vec3) -> Option<Vec3> {
        let normal = normal.normalize_or_zero();
        if normal.length_squared() < 1.0e-8 {
            return None;
        }
        let denominator = self.direction.dot(normal);
        if denominator.abs() < 1.0e-5 {
            return None;
        }
        let distance = (point - self.origin).dot(normal) / denominator;
        Some(self.at(distance))
    }
}

impl Camera {
    /// Build a world-space ray through normalized viewport coordinates.
    ///
    /// `uv` is in `[0, 1]^2` with `(0, 0)` at the top-left of the viewport
    /// image rect. Depth is unprojected from `z = 0` (near plane) to `z = 1`
    /// (far plane) in the wgpu NDC range produced by [`Camera::view_proj`].
    pub fn viewport_ray(&self, uv: Vec2, aspect: f32) -> Ray {
        let inverse = self.view_proj(aspect).inverse();
        let ndc_x = uv.x * 2.0 - 1.0;
        let ndc_y = 1.0 - uv.y * 2.0;
        let near = inverse.project_point3(Vec3::new(ndc_x, ndc_y, 0.0));
        let far = inverse.project_point3(Vec3::new(ndc_x, ndc_y, 1.0));
        Ray::new(near, far - near)
    }
}

impl Scene {
    /// Closest visible [`MeshRenderer`] entity hit by `ray`.
    ///
    /// Entities with a `mesh_path` are tested triangle-by-triangle against the
    /// loaded OBJ mesh (after an AABB reject), which keeps selection exact for
    /// imported models. Missing meshes fall back to the entity's primitive.
    ///
    /// Returns the entity's stable ID together with the world-space distance
    /// from the ray origin, or `None` when the ray misses every visible mesh.
    pub fn pick_entity(&self, ray: Ray) -> Option<(EntityId, f32)> {
        let mut closest: Option<(EntityId, f32)> = None;

        for (id, mesh, world) in self
            .world()
            .query::<(&EntityId, &MeshRenderer, &WorldTransform)>()
            .iter()
        {
            if !mesh.visible || !self.is_entity_active(*id) {
                continue;
            }
            let local = ray.in_local_space(&world.0.inverse());
            let distance = match mesh.mesh_path.as_deref() {
                Some(path) => match self.mesh_asset(path) {
                    Some(asset) => intersect_mesh(&local, &asset),
                    None => local.intersect_primitive(mesh.primitive),
                },
                None => local.intersect_primitive(mesh.primitive),
            };
            let Some(distance) = distance else {
                continue;
            };
            if closest.map(|(_, best)| distance < best).unwrap_or(true) {
                closest = Some((*id, distance));
            }
        }

        for (id, terrain, world) in self
            .world()
            .query::<(&EntityId, &TerrainComponent, &WorldTransform)>()
            .iter()
        {
            if !self.is_entity_active(*id) {
                continue;
            }
            let local = ray.in_local_space(&world.0.inverse());
            if let Some((distance, _, _)) = terrain.raycast_local(local) {
                if closest.map(|(_, best)| distance < best).unwrap_or(true) {
                    closest = Some((*id, distance));
                }
            }
        }
        // Characters use a precomputed local AABB. Their animated pose is
        // evaluated on the GPU, so picking must never deform or triangle-test
        // the character mesh on the CPU.
        for (id, character, world) in self
            .world()
            .query::<(&EntityId, &CharacterComponent, &WorldTransform)>()
            .iter()
        {
            if !self.is_entity_active(*id) {
                continue;
            }
            let Ok(asset) = load_character_cached(Path::new("."), &character.character_path) else {
                continue;
            };
            if asset.mesh.vertices.is_empty() {
                continue;
            }
            let center = (asset.mesh.aabb_min + asset.mesh.aabb_max) * 0.5;
            let half_extent = (asset.mesh.aabb_max - asset.mesh.aabb_min).abs() * 0.575;
            let min = center - half_extent;
            let max = center + half_extent;
            let local = ray.in_local_space(&world.0.inverse());
            let Some(distance) = intersect_aabb(local.origin, local.direction, min, max) else {
                continue;
            };
            if closest.map(|(_, best)| distance < best).unwrap_or(true) {
                closest = Some((*id, distance));
            }
        }

        // Light entities without a mesh are selectable through a small sphere
        // around their world position (matching the viewport light icon).
        for (id, _light, world) in self
            .world()
            .query::<(&EntityId, &LightComponent, &WorldTransform)>()
            .iter()
        {
            let Some(entity) = self.find_by_id(*id) else {
                continue;
            };
            if self.world().get::<&MeshRenderer>(entity).is_ok() || !self.is_entity_active(*id) {
                continue;
            }
            let center = world.0.w_axis.truncate();
            let Some(distance) = intersect_sphere(&ray, center, 0.35) else {
                continue;
            };
            if closest.map(|(_, best)| distance < best).unwrap_or(true) {
                closest = Some((*id, distance));
            }
        }

        closest
    }
}

/// Ray against a world-space sphere; returns the nearest positive distance.
fn intersect_sphere(ray: &Ray, center: Vec3, radius: f32) -> Option<f32> {
    let offset = ray.origin - center;
    let a = ray.direction.length_squared();
    if a <= f32::EPSILON {
        return None;
    }
    let b = 2.0 * offset.dot(ray.direction);
    let c = offset.length_squared() - radius * radius;
    let discriminant = b * b - 4.0 * a * c;
    if discriminant < 0.0 {
        return None;
    }
    let root = discriminant.sqrt();
    let near = (-b - root) / (2.0 * a);
    let far = (-b + root) / (2.0 * a);
    if near >= 0.0 {
        Some(near)
    } else if far >= 0.0 {
        Some(far)
    } else {
        None
    }
}

/// Ray against a loaded mesh in the ray's local space.
fn intersect_mesh(ray: &Ray, mesh: &MeshAsset) -> Option<f32> {
    if intersect_aabb(ray.origin, ray.direction, mesh.aabb_min, mesh.aabb_max).is_none() {
        return None;
    }

    let mut closest: Option<f32> = None;
    for triangle in mesh.indices.chunks_exact(3) {
        let (Some(a), Some(b), Some(c)) = (
            mesh.vertices.get(triangle[0] as usize),
            mesh.vertices.get(triangle[1] as usize),
            mesh.vertices.get(triangle[2] as usize),
        ) else {
            continue;
        };
        if let Some(distance) = intersect_triangle(
            ray.origin,
            ray.direction,
            a.position,
            b.position,
            c.position,
        ) {
            if closest.map(|best| distance < best).unwrap_or(true) {
                closest = Some(distance);
            }
        }
    }
    closest
}

/// Möller–Trumbore ray/triangle intersection.
fn intersect_triangle(origin: Vec3, direction: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<f32> {
    let edge1 = v1 - v0;
    let edge2 = v2 - v0;
    let pvec = direction.cross(edge2);
    let determinant = edge1.dot(pvec);
    if determinant.abs() <= 1.0e-8 {
        return None;
    }

    let inverse = 1.0 / determinant;
    let tvec = origin - v0;
    let u = tvec.dot(pvec) * inverse;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }

    let qvec = tvec.cross(edge1);
    let v = direction.dot(qvec) * inverse;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }

    let distance = edge2.dot(qvec) * inverse;
    (distance > 0.0).then_some(distance)
}

/// Slab-method ray/axis-aligned bounding box intersection.
fn intersect_aabb(origin: Vec3, direction: Vec3, min: Vec3, max: Vec3) -> Option<f32> {
    let mut t_min = 0.0_f32;
    let mut t_max = f32::INFINITY;

    for axis in 0..3 {
        if direction[axis].abs() <= 1.0e-8 {
            if origin[axis] < min[axis] || origin[axis] > max[axis] {
                return None;
            }
            continue;
        }

        let inverse = 1.0 / direction[axis];
        let mut near = (min[axis] - origin[axis]) * inverse;
        let mut far = (max[axis] - origin[axis]) * inverse;
        if near > far {
            std::mem::swap(&mut near, &mut far);
        }

        t_min = t_min.max(near);
        t_max = t_max.min(far);
        if t_min > t_max {
            return None;
        }
    }

    (t_max >= 0.0).then_some(t_min)
}

/// Ray against a unit quad on `normal_axis = 0`, bounded in two other axes.
fn intersect_quad(
    origin: Vec3,
    direction: Vec3,
    normal_axis: usize,
    u_axis: usize,
    v_axis: usize,
) -> Option<f32> {
    let denominator = direction[normal_axis];
    if denominator.abs() <= 1.0e-8 {
        return None;
    }

    let distance = -origin[normal_axis] / denominator;
    if distance < 0.0 {
        return None;
    }

    let hit = origin + direction * distance;
    (hit[u_axis].abs() <= 0.5 && hit[v_axis].abs() <= 0.5).then_some(distance)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CharacterComponent, PrimitiveKind, Scene, Transform};

    const ASPECT: f32 = 16.0 / 9.0;

    /// Normalized viewport coordinates of a world point, mirroring the
    /// projection used when the scene is rendered into the viewport image.
    fn viewport_uv(scene: &Scene, world: Vec3) -> Vec2 {
        let clip = scene.camera.view_proj(ASPECT) * world.extend(1.0);
        assert!(clip.w > 0.0, "world point must sit in front of the camera");
        let ndc = clip.truncate() / clip.w;
        Vec2::new((ndc.x + 1.0) * 0.5, (1.0 - ndc.y) * 0.5)
    }

    #[test]
    fn ray_plane_intersection_finds_the_hit_point() {
        let ray = Ray::new(Vec3::new(0.0, 5.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let hit = ray
            .intersect_plane(Vec3::ZERO, Vec3::Y)
            .expect("the ray must hit the XZ plane");
        assert!(hit.length() < 1.0e-5);

        let parallel = Ray::new(Vec3::new(0.0, 5.0, 0.0), Vec3::X);
        assert!(parallel.intersect_plane(Vec3::ZERO, Vec3::Y).is_none());

        let degenerate = Ray::new(Vec3::ZERO, Vec3::Y);
        assert!(degenerate.intersect_plane(Vec3::ZERO, Vec3::ZERO).is_none());
    }

    #[test]
    fn horizontal_plane_intersection_gives_drop_coordinates() {
        let camera = Camera::new(Vec3::new(2.0, 3.0, 4.0), Vec3::new(2.0, 0.0, 0.0));
        let ray = camera.viewport_ray(Vec2::new(0.5, 0.5), 16.0 / 9.0);
        let point = ray
            .intersect_horizontal_plane(0.0)
            .expect("the centre ray must hit the ground");
        assert!(point.y.abs() < 1.0e-5);
        assert!(
            (point - Vec3::new(2.0, 0.0, 0.0)).length() < 1.0e-3,
            "expected the look-at target, got {point:?}"
        );

        // A level ray is parallel to the ground plane.
        let level = Ray::new(Vec3::new(0.0, 2.0, 0.0), Vec3::X);
        assert!(level.intersect_horizontal_plane(0.0).is_none());
    }

    #[test]
    fn viewport_ray_picks_the_hero_cube_and_misses_empty_space() {
        let scene = Scene::minimal_scene();
        let hero = scene.find_by_name("Hero Cube").expect("hero cube exists");

        // Aiming at the hero's center must select the hero cube.
        let uv = viewport_uv(&scene, Vec3::new(0.0, 0.5, 0.0));
        assert!(
            (0.0..=1.0).contains(&uv.x) && (0.0..=1.0).contains(&uv.y),
            "hero center must project inside the viewport, uv was {uv:?}"
        );
        let ray = scene.camera.viewport_ray(uv, ASPECT);
        let (hit, distance) = scene.pick_entity(ray).expect("hero cube hit");
        assert_eq!(hit, hero);
        assert!(distance > 0.0 && distance < 20.0, "distance was {distance}");

        // The top-left corner of this scene points at empty sky.
        let ray = scene.camera.viewport_ray(Vec2::new(0.02, 0.02), ASPECT);
        assert_eq!(scene.pick_entity(ray), None);
    }

    #[test]
    fn pick_entity_uses_character_bounds_without_skinning() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/characters/cyber_bot.nutchar")
            .to_string_lossy()
            .into_owned();
        let asset = crate::character::load_character_cached(Path::new("."), &path)
            .expect("load starter character");
        let center = (asset.mesh.aabb_min + asset.mesh.aabb_max) * 0.5;
        let mut scene = Scene::empty();
        let id = scene.create_entity("Character", Transform::default());
        scene.insert_component(
            id,
            CharacterComponent {
                character_path: path,
                ..CharacterComponent::default()
            },
        );
        scene.update_world_transforms();

        let ray = Ray::new(center + Vec3::Z * 10.0, Vec3::NEG_Z);
        assert_eq!(scene.pick_entity(ray).map(|(entity, _)| entity), Some(id));
        let miss = Ray::new(center + Vec3::new(0.0, 0.0, 10.0), Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(scene.pick_entity(miss), None);
    }

    #[test]
    fn pick_entity_raycasts_custom_obj_triangles() {
        // A small flat triangle in the XZ plane, written to a temp file so the
        // scene loads it through the same code path as imported models.
        let directory = std::env::temp_dir().join(format!(
            "nuts_core_pick_mesh_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&directory).expect("create temp dir");
        let path = directory.join("triangle.obj");
        std::fs::write(&path, "v 0 0 0\nv 0.4 0 0\nv 0 0 0.4\nf 1 2 3\n").expect("write obj");

        let mut scene = Scene::empty();
        let id = scene.create_entity("Triangle", Transform::default());
        scene.insert_component(
            id,
            MeshRenderer::new(PrimitiveKind::Cube, [1.0; 4])
                .with_mesh(path.to_string_lossy().into_owned()),
        );
        scene.update_world_transforms();

        let hit = scene.pick_entity(Ray::new(Vec3::new(0.05, 2.0, 0.05), Vec3::NEG_Y));
        assert_eq!(hit.map(|(entity, _)| entity), Some(id));

        // Inside the unit-cube fallback bounds but outside the triangle: real
        // mesh triangles must reject it.
        let miss = scene.pick_entity(Ray::new(Vec3::new(0.45, 2.0, 0.45), Vec3::NEG_Y));
        assert!(miss.is_none(), "picking must use custom mesh triangles");

        std::fs::remove_dir_all(directory).ok();
    }

    #[test]
    fn pick_entity_raycasts_dynamic_mesh_terrain() {
        let mut scene = Scene::empty();
        let terrain = scene.create_terrain("Dynamic Mesh Terrain", Transform::default());
        scene.update_world_transforms();
        let ray = Ray::new(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y);
        let (entity, distance) = scene.pick_entity(ray).expect("terrain hit");
        assert_eq!(entity, terrain);
        assert!(distance > 4.0 && distance < 6.0);
        let miss = Ray::new(Vec3::new(0.0, 5.0, 0.0), Vec3::Y);
        assert!(scene.pick_entity(miss).is_none());
    }

    #[test]
    fn pick_entity_returns_the_nearest_of_two_overlapping_hits() {
        let mut scene = Scene::minimal_scene();
        let hero = scene.find_by_name("Hero Cube").expect("hero cube exists");

        // Place a second cube between the camera and the hero, on the same
        // view line, so a single ray intersects both.
        let target = Vec3::new(0.0, 0.5, 0.0);
        let direction = (target - scene.camera.position).normalize();
        let blocker_position = scene.camera.position + direction * 4.0;
        let blocker = scene.create_primitive(
            "Nearer Cube",
            PrimitiveKind::Cube,
            [1.0, 0.0, 0.0, 1.0],
            Transform::from_translation(blocker_position),
        );
        scene.update_world_transforms();

        let uv = viewport_uv(&scene, target);
        let ray = scene.camera.viewport_ray(uv, ASPECT);
        let (hit, distance) = scene.pick_entity(ray).expect("a hit along the view ray");
        assert_eq!(hit, blocker, "the nearer cube must win the pick");
        assert!(distance < 4.0, "blocker hit distance was {distance}");

        // Removing the blocker proves the ray also intersects the hero.
        assert!(scene.delete_entity(blocker));
        let (hit, _) = scene
            .pick_entity(ray)
            .expect("hero is hit once the blocker is gone");
        assert_eq!(hit, hero);
    }

    #[test]
    fn pick_entity_raycasts_meshless_point_and_spot_lights() {
        let mut scene = Scene::empty();
        let point = scene.create_entity(
            "Point Light",
            Transform::from_translation(Vec3::new(0.0, 2.0, 0.0)),
        );
        scene.insert_component(point, crate::LightComponent::point(8.0));

        let spot = scene.create_entity(
            "Spot Light",
            Transform::from_translation(Vec3::new(4.0, 2.0, 0.0)),
        );
        scene.insert_component(spot, crate::LightComponent::spot(12.0, 20.0, 35.0));
        scene.update_world_transforms();

        // A ray down the -Z axis hits the small icon sphere at the point light.
        let ray = Ray::new(Vec3::new(0.0, 2.0, 5.0), Vec3::NEG_Z);
        let (hit, distance) = scene.pick_entity(ray).expect("point light hit");
        assert_eq!(hit, point);
        assert!((distance - 4.65).abs() < 1.0e-3);

        // The spot light is hit when aiming at its own icon, not the point light.
        let ray = Ray::new(Vec3::new(4.0, 2.0, 5.0), Vec3::NEG_Z);
        let (hit, _) = scene.pick_entity(ray).expect("spot light hit");
        assert_eq!(hit, spot);

        // Empty space still misses every light.
        let ray = Ray::new(Vec3::new(10.0, 10.0, 5.0), Vec3::NEG_Z);
        assert!(scene.pick_entity(ray).is_none());
    }
}
