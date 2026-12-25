//! Platform-agnostic input state shared by the editor and scripting runtime.

use std::collections::HashSet;

use glam::Vec2;

/// Mouse buttons understood by the engine input layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
    Back,
    Forward,
    Other(u16),
}

/// Keyboard and mouse state for one frame of gameplay.
///
/// Key names are normalized to uppercase without surrounding whitespace, so
/// `"w"`, `" W "` and `"W"` all refer to the same key. The editor feeds this
/// structure from `winit`; the scripting API only reads it.
#[derive(Debug, Clone, Default)]
pub struct InputState {
    held_keys: HashSet<String>,
    just_pressed_keys: HashSet<String>,
    just_released_keys: HashSet<String>,
    held_mouse_buttons: HashSet<MouseButton>,
    just_pressed_mouse_buttons: HashSet<MouseButton>,
    just_released_mouse_buttons: HashSet<MouseButton>,
    mouse_delta: Vec2,
    mouse_wheel: Vec2,
}

impl InputState {
    pub fn new() -> Self {
        Self::default()
    }

    fn normalize_key(key: &str) -> String {
        key.trim().to_ascii_uppercase()
    }

    /// Update a key's held state. A transition from up to down records a
    /// just-pressed event; repeated down events do not.
    pub fn set_key_down(&mut self, key: impl AsRef<str>, down: bool) {
        let key = Self::normalize_key(key.as_ref());
        if key.is_empty() {
            return;
        }

        if down {
            if self.held_keys.insert(key.clone()) {
                self.just_pressed_keys.insert(key.clone());
                self.just_released_keys.remove(&key);
            }
        } else if self.held_keys.remove(&key) {
            self.just_released_keys.insert(key);
        }
    }

    /// Mark a key as held and just pressed in this frame.
    pub fn press_key(&mut self, key: impl AsRef<str>) {
        self.set_key_down(key, true);
    }

    pub fn release_key(&mut self, key: impl AsRef<str>) {
        self.set_key_down(key, false);
    }

    pub fn is_key_down(&self, key: &str) -> bool {
        self.held_keys.contains(&Self::normalize_key(key))
    }

    pub fn was_key_pressed(&self, key: &str) -> bool {
        self.just_pressed_keys.contains(&Self::normalize_key(key))
    }

    pub fn was_key_released(&self, key: &str) -> bool {
        self.just_released_keys.contains(&Self::normalize_key(key))
    }

    /// Returns `-1.0`, `0.0` or `1.0` depending on which of the two keys is
    /// held. Holding both cancels out.
    pub fn axis(&self, negative_key: &str, positive_key: &str) -> f32 {
        let negative = self.is_key_down(negative_key);
        let positive = self.is_key_down(positive_key);
        f32::from(positive) - f32::from(negative)
    }

    pub fn set_mouse_button(&mut self, button: MouseButton, down: bool) {
        if down {
            if self.held_mouse_buttons.insert(button) {
                self.just_pressed_mouse_buttons.insert(button);
                self.just_released_mouse_buttons.remove(&button);
            }
        } else if self.held_mouse_buttons.remove(&button) {
            self.just_released_mouse_buttons.insert(button);
        }
    }

    pub fn press_mouse_button(&mut self, button: MouseButton) {
        self.set_mouse_button(button, true);
    }

    pub fn release_mouse_button(&mut self, button: MouseButton) {
        self.set_mouse_button(button, false);
    }

    pub fn is_mouse_button_down(&self, button: MouseButton) -> bool {
        self.held_mouse_buttons.contains(&button)
    }

    pub fn was_mouse_button_pressed(&self, button: MouseButton) -> bool {
        self.just_pressed_mouse_buttons.contains(&button)
    }

    pub fn was_mouse_button_released(&self, button: MouseButton) -> bool {
        self.just_released_mouse_buttons.contains(&button)
    }

    pub fn add_mouse_delta(&mut self, delta: Vec2) {
        self.mouse_delta += delta;
    }

    pub fn set_mouse_delta(&mut self, delta: Vec2) {
        self.mouse_delta = delta;
    }

    pub fn mouse_delta(&self) -> Vec2 {
        self.mouse_delta
    }

    pub fn add_mouse_wheel(&mut self, delta: Vec2) {
        self.mouse_wheel += delta;
    }

    pub fn set_mouse_wheel(&mut self, delta: Vec2) {
        self.mouse_wheel = delta;
    }

    pub fn mouse_wheel(&self) -> Vec2 {
        self.mouse_wheel
    }

    /// Clear per-frame edge events and mouse motion. Held keys and buttons stay
    /// down until the platform reports a release.
    pub fn end_frame(&mut self) {
        self.just_pressed_keys.clear();
        self.just_released_keys.clear();
        self.just_pressed_mouse_buttons.clear();
        self.just_released_mouse_buttons.clear();
        self.mouse_delta = Vec2::ZERO;
        self.mouse_wheel = Vec2::ZERO;
    }

    /// Clear every key, button and edge event. Used when the window loses focus
    /// or Play Mode ends.
    pub fn clear(&mut self) {
        self.held_keys.clear();
        self.just_pressed_keys.clear();
        self.just_released_keys.clear();
        self.held_mouse_buttons.clear();
        self.just_pressed_mouse_buttons.clear();
        self.just_released_mouse_buttons.clear();
        self.mouse_delta = Vec2::ZERO;
        self.mouse_wheel = Vec2::ZERO;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_names_are_normalized_and_edges_are_tracked() {
        let mut input = InputState::new();
        input.press_key(" w ");
        input.press_key("W");

        assert!(input.is_key_down("W"));
        assert!(input.is_key_down("w"));
        assert!(input.was_key_pressed("W"));

        input.end_frame();
        assert!(input.is_key_down("W"));
        assert!(!input.was_key_pressed("W"));

        input.release_key("w");
        assert!(!input.is_key_down("W"));
        assert!(input.was_key_released("W"));
        input.end_frame();
        assert!(!input.was_key_released("W"));
    }

    #[test]
    fn axis_reports_negative_positive_and_cancel() {
        let mut input = InputState::new();
        assert_eq!(input.axis("A", "D"), 0.0);

        input.press_key("A");
        assert_eq!(input.axis("a", "d"), -1.0);

        input.press_key("D");
        assert_eq!(input.axis("A", "D"), 0.0);

        input.release_key("A");
        assert_eq!(input.axis("A", "D"), 1.0);
    }

    #[test]
    fn mouse_buttons_delta_and_wheel_reset_at_frame_end() {
        let mut input = InputState::new();
        input.press_mouse_button(MouseButton::Left);
        input.add_mouse_delta(Vec2::new(4.0, -2.0));
        input.add_mouse_wheel(Vec2::new(0.0, 1.0));

        assert!(input.is_mouse_button_down(MouseButton::Left));
        assert!(input.was_mouse_button_pressed(MouseButton::Left));
        assert_eq!(input.mouse_delta(), Vec2::new(4.0, -2.0));
        assert_eq!(input.mouse_wheel(), Vec2::new(0.0, 1.0));

        input.end_frame();
        assert!(input.is_mouse_button_down(MouseButton::Left));
        assert!(!input.was_mouse_button_pressed(MouseButton::Left));
        assert_eq!(input.mouse_delta(), Vec2::ZERO);
        assert_eq!(input.mouse_wheel(), Vec2::ZERO);

        input.release_mouse_button(MouseButton::Left);
        assert!(input.was_mouse_button_released(MouseButton::Left));
        assert!(!input.is_mouse_button_down(MouseButton::Left));
    }
}
