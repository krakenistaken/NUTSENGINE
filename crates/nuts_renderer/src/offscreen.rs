use egui::TextureId;

/// Color format used by the scene viewport's offscreen target.
pub const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// Depth format used while rendering the 3D scene.
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Upper bound for offscreen attachments, keeping extreme/window-minimized sizes safe.
///
/// 4096 is enough for 4K viewports while avoiding multi-gigabyte allocations if a
/// platform reports a very large or nonsensical viewport size.
pub const MAX_DIMENSION: u32 = 4096;

fn clamp_dimension(value: u32, max: u32) -> u32 {
    value.clamp(1, max.max(1))
}

/// Offscreen color + depth target registered with the egui renderer as a texture.
pub struct OffscreenTarget {
    width: u32,
    height: u32,
    color_texture: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    texture_id: TextureId,
}

impl OffscreenTarget {
    /// Color format used by the scene viewport's offscreen target.
    pub const COLOR_FORMAT: wgpu::TextureFormat = crate::offscreen::COLOR_FORMAT;
    /// Depth format used while rendering the 3D scene.
    pub const DEPTH_FORMAT: wgpu::TextureFormat = crate::offscreen::DEPTH_FORMAT;

    /// Create a new offscreen target and register its color texture with egui.
    pub fn new(
        device: &wgpu::Device,
        egui_renderer: &mut egui_wgpu::Renderer,
        width: u32,
        height: u32,
    ) -> Self {
        let (width, height) = clamp_size(device, width, height);
        let (color_texture, color_view) = create_color_texture(device, width, height);
        let (depth_texture, depth_view) = create_depth_texture(device, width, height);

        let texture_id =
            egui_renderer.register_native_texture(device, &color_view, wgpu::FilterMode::Linear);

        log::debug!("Created offscreen target {width}x{height} ({COLOR_FORMAT:?})");

        Self {
            width,
            height,
            color_texture,
            color_view,
            depth_texture,
            depth_view,
            texture_id,
        }
    }

    /// Resize both attachments, clamping to a safe `1..=MAX_DIMENSION` range.
    ///
    /// The egui texture registration is kept stable; only its backing GPU texture is
    /// replaced, so the UI can keep displaying the same [`TextureId`].
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        egui_renderer: &mut egui_wgpu::Renderer,
        width: u32,
        height: u32,
    ) {
        let (width, height) = clamp_size(device, width, height);
        if width == self.width && height == self.height {
            return;
        }

        let (color_texture, color_view) = create_color_texture(device, width, height);
        let (depth_texture, depth_view) = create_depth_texture(device, width, height);

        egui_renderer.update_egui_texture_from_wgpu_texture(
            device,
            &color_view,
            wgpu::FilterMode::Linear,
            self.texture_id,
        );

        self.color_texture = color_texture;
        self.color_view = color_view;
        self.depth_texture = depth_texture;
        self.depth_view = depth_view;
        self.width = width;
        self.height = height;

        log::debug!("Resized offscreen target to {width}x{height}");
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn aspect(&self) -> f32 {
        self.width as f32 / self.height.max(1) as f32
    }

    pub fn texture_id(&self) -> TextureId {
        self.texture_id
    }

    pub fn color_texture(&self) -> &wgpu::Texture {
        &self.color_texture
    }

    pub fn color_view(&self) -> &wgpu::TextureView {
        &self.color_view
    }

    pub fn depth_texture(&self) -> &wgpu::Texture {
        &self.depth_texture
    }

    pub fn depth_view(&self) -> &wgpu::TextureView {
        &self.depth_view
    }
}

fn clamp_size(device: &wgpu::Device, width: u32, height: u32) -> (u32, u32) {
    let max = device
        .limits()
        .max_texture_dimension_2d
        .min(MAX_DIMENSION)
        .max(1);
    (clamp_dimension(width, max), clamp_dimension(height, max))
}

fn create_color_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("nuts-offscreen-color"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: COLOR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_depth_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("nuts-offscreen-depth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_dimension_handles_zero_and_extremes() {
        assert_eq!(clamp_dimension(0, 4096), 1);
        assert_eq!(clamp_dimension(1, 4096), 1);
        assert_eq!(clamp_dimension(1920, 4096), 1920);
        assert_eq!(clamp_dimension(4096, 4096), 4096);
        assert_eq!(clamp_dimension(u32::MAX, 4096), 4096);
    }

    #[test]
    fn clamp_dimension_never_returns_zero_even_with_bad_limit() {
        assert_eq!(clamp_dimension(0, 0), 1);
        assert_eq!(clamp_dimension(u32::MAX, 0), 1);
    }
}
