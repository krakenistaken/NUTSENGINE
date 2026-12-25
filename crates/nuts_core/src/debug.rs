//! Lightweight world-space debug drawing shared by scripts and the renderer.

use glam::Vec3;

/// One colored world-space line submitted by `Debug.draw_line`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DebugLine {
    pub start: Vec3,
    pub end: Vec3,
    pub color: [f32; 4],
}

impl DebugLine {
    pub fn new(start: Vec3, end: Vec3, color: [f32; 4]) -> Self {
        Self { start, end, color }
    }
}
