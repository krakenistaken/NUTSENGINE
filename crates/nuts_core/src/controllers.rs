use glam::{Vec2, Vec3};

use crate::camera::Camera;

/// Orbit-style camera controller: yaw/pitch around a focus target plus dolly zoom.
#[derive(Debug, Clone, Copy)]
pub struct OrbitCameraController {
    pub target: Vec3,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub min_distance: f32,
    pub max_distance: f32,
    pub min_pitch: f32,
    pub max_pitch: f32,
    pub orbit_sensitivity: f32,
    pub zoom_sensitivity: f32,
}

impl Default for OrbitCameraController {
    fn default() -> Self {
        Self {
            target: Vec3::new(0.0, 0.5, 0.0),
            distance: 9.0,
            yaw: 0.6,
            pitch: 0.35,
            min_distance: 0.1,
            max_distance: 5000.0,
            min_pitch: -1.45,
            max_pitch: 1.45,
            orbit_sensitivity: 0.006,
            zoom_sensitivity: 0.12,
        }
    }
}

impl OrbitCameraController {
    /// Copy the current camera pose into the controller, preserving its distance.
    pub fn sync_from_camera(&mut self, camera: &Camera) {
        let offset = camera.position - self.target;
        let distance = offset.length().max(1.0e-4);
        let direction = offset / distance;

        self.distance = distance.clamp(self.min_distance, self.max_distance);
        self.pitch = direction
            .y
            .clamp(-1.0, 1.0)
            .asin()
            .clamp(self.min_pitch, self.max_pitch);
        self.yaw = direction.x.atan2(direction.z);
    }

    /// Apply the orbit state to a camera by updating its position and target.
    pub fn apply(&self, camera: &mut Camera) {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch.sin_cos();
        let direction = Vec3::new(sin_yaw * cos_pitch, sin_pitch, cos_yaw * cos_pitch);

        camera.target = self.target;
        camera.position = self.target + direction * self.distance;
    }

    /// Rotate around the target. Deltas are in logical points.
    pub fn orbit(&mut self, delta_x: f32, delta_y: f32) {
        self.yaw -= delta_x * self.orbit_sensitivity;
        self.pitch =
            (self.pitch + delta_y * self.orbit_sensitivity).clamp(self.min_pitch, self.max_pitch);
    }

    /// Dolly the camera in or out. Positive `scroll` zooms in.
    pub fn zoom(&mut self, scroll: f32) {
        if scroll.abs() < f32::EPSILON {
            return;
        }
        let step = scroll * self.distance * self.zoom_sensitivity;
        self.distance = (self.distance - step).clamp(self.min_distance, self.max_distance);
    }
}

/// Free-flying camera controller for walkthrough-style movement.
#[derive(Debug, Clone, Copy)]
pub struct FlyCameraController {
    pub speed: f32,
    pub look_sensitivity: f32,
    pub yaw: f32,
    pub pitch: f32,
}

impl Default for FlyCameraController {
    fn default() -> Self {
        Self {
            speed: 8.0,
            look_sensitivity: 0.003,
            yaw: 0.0,
            pitch: 0.0,
        }
    }
}

impl FlyCameraController {
    /// Copy the current camera direction into the controller.
    pub fn sync_from_camera(&mut self, camera: &Camera) {
        let direction = camera.forward();
        self.pitch = direction.y.clamp(-1.0, 1.0).asin();
        self.yaw = direction.x.atan2(-direction.z);
    }

    /// Current view direction from the controller's yaw/pitch.
    pub fn direction(&self) -> Vec3 {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch.sin_cos();
        Vec3::new(sin_yaw * cos_pitch, sin_pitch, -cos_yaw * cos_pitch)
    }

    /// Local basis used by [`Self::fly`]: forward, right and up.
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let forward = self.direction();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        (forward, right, up)
    }

    /// Mouse look. `delta` is in logical points.
    ///
    /// Rotates in place and keeps the current distance to the look point, so
    /// follow-up zooms and navigation stay continuous. Moving the mouse right
    /// turns the view right, matching first-person editors.
    pub fn look(&mut self, camera: &mut Camera, delta: Vec2) {
        self.yaw += delta.x * self.look_sensitivity;
        self.pitch = (self.pitch - delta.y * self.look_sensitivity).clamp(-1.54, 1.54);

        let distance = (camera.target - camera.position).length().max(1.0e-4);
        camera.target = camera.position + self.direction() * distance;
    }

    /// Move the camera using local axes. Each axis is typically in `-1..=1`.
    pub fn fly(
        &self,
        camera: &mut Camera,
        forward_axis: f32,
        right_axis: f32,
        up_axis: f32,
        dt: f32,
    ) {
        let (forward, right, up) = self.basis();
        let distance = (camera.target - camera.position).length().max(1.0e-4);

        let step =
            (forward * forward_axis + right * right_axis + up * up_axis) * self.speed * dt.max(0.0);
        camera.position += step;
        camera.target = camera.position + forward * distance;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbit_round_trips_camera_pose() {
        let mut camera = Camera::default();
        let mut orbit = OrbitCameraController::default();
        orbit.apply(&mut camera);

        orbit.sync_from_camera(&camera);
        let mut synced = camera.clone();
        orbit.apply(&mut synced);

        assert!((camera.position - synced.position).length() < 1.0e-4);
        assert!((camera.target - synced.target).length() < 1.0e-4);
    }

    #[test]
    fn zoom_is_clamped() {
        let mut orbit = OrbitCameraController::default();
        orbit.zoom(100_000.0);
        assert!(orbit.distance >= orbit.min_distance);
        orbit.zoom(-100_000.0);
        assert!(orbit.distance <= orbit.max_distance);
    }

    #[test]
    fn fly_moves_along_facing_direction() {
        let mut camera = Camera::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        let fly = FlyCameraController::default();
        let before = camera.position;
        fly.fly(&mut camera, 1.0, 0.0, 0.0, 1.0);
        assert!(camera.position.z < before.z);
        assert!((camera.target - camera.position - Vec3::NEG_Z).length() < 1.0e-4);
    }

    #[test]
    fn fly_look_rotates_in_place_and_keeps_the_look_distance() {
        let mut camera = Camera::new(Vec3::ZERO, Vec3::new(0.0, 0.0, -10.0));
        let mut fly = FlyCameraController::default();
        fly.sync_from_camera(&camera);

        fly.look(&mut camera, Vec2::new(100.0, 0.0));

        assert!(camera.position.length() < 1.0e-6);
        assert!(((camera.target - camera.position).length() - 10.0).abs() < 1.0e-4);
        assert!(
            camera.forward().x > 0.05,
            "moving the mouse right must turn the view right"
        );
    }

    #[test]
    fn fly_keeps_the_look_distance_while_moving() {
        let mut camera = Camera::new(Vec3::ZERO, Vec3::new(0.0, 0.0, -10.0));
        let fly = FlyCameraController::default();
        fly.fly(&mut camera, 1.0, 0.0, 0.0, 1.0);

        assert!((camera.position.z + fly.speed).abs() < 1.0e-4);
        assert!(((camera.target - camera.position).length() - 10.0).abs() < 1.0e-4);
        assert!((camera.forward() - Vec3::NEG_Z).length() < 1.0e-4);
    }
}
