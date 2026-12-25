use std::time::Instant;

/// Smoothed frame timing shown in the inspector.
pub struct FrameStats {
    last_frame: Instant,
    smoothed_frame_ms: f32,
    frames: u64,
}

impl FrameStats {
    pub fn new() -> Self {
        Self {
            last_frame: Instant::now(),
            smoothed_frame_ms: 0.0,
            frames: 0,
        }
    }

    /// Call once at the beginning of every rendered frame.
    pub fn begin_frame(&mut self) {
        let now = Instant::now();
        let raw_ms = now.duration_since(self.last_frame).as_secs_f32() * 1000.0;
        self.last_frame = now;
        self.frames = self.frames.saturating_add(1);

        let sample_ms = raw_ms.clamp(0.01, 250.0);
        if self.smoothed_frame_ms <= 0.0 {
            self.smoothed_frame_ms = sample_ms;
        } else {
            self.smoothed_frame_ms = self.smoothed_frame_ms * 0.9 + sample_ms * 0.1;
        }
    }

    /// Reset the clock so time spent minimized does not count as a huge frame.
    pub fn reset_clock(&mut self) {
        self.last_frame = Instant::now();
    }

    pub fn fps(&self) -> f32 {
        if self.smoothed_frame_ms <= 0.0 {
            0.0
        } else {
            1000.0 / self.smoothed_frame_ms
        }
    }

    pub fn frame_time_ms(&self) -> f32 {
        self.smoothed_frame_ms
    }
}
