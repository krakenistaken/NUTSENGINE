use egui_dock::{DockState, NodeIndex};

use crate::tools::prettify_tool_id;

/// All tabs available in the editor dock.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Tab {
    Hierarchy,
    SceneViewport,
    /// Pure runtime game view rendered from the active main camera.
    Game,
    /// Isolated character and rig animation timeline.
    AnimationEditor,
    /// Unity-style animation state-machine graph.
    Animator,
    Inspector,
    /// Unity-style asset browser for `assets/`.
    Assets,
    Console,
    /// A custom Lua editor tool, identified by its file stem.
    LuaTool(String),
    /// Browser for the Lua editor tools in `assets/editor_tools`.
    ToolStudio,
    /// Standalone build configuration and export results.
    BuildSettings,
}

impl Tab {
    /// Naming alias for the Scene Viewport used by older Phase 28 notes.
    #[allow(dead_code, non_upper_case_globals)]
    pub const Viewport: Self = Self::SceneViewport;

    pub fn title(&self) -> String {
        match self {
            Self::Hierarchy => "Hierarchy".to_owned(),
            Self::SceneViewport => "Scene".to_owned(),
            Self::Game => "Game".to_owned(),
            Self::AnimationEditor => "Animation".to_owned(),
            Self::Animator => "Animator".to_owned(),
            Self::Inspector => "Inspector".to_owned(),
            Self::Assets => "Assets".to_owned(),
            Self::Console => "Console".to_owned(),
            Self::LuaTool(id) => prettify_tool_id(id),
            Self::ToolStudio => "Lua Tool Studio".to_owned(),
            Self::BuildSettings => "Build Settings".to_owned(),
        }
    }

    pub fn id(&self) -> egui::Id {
        match self {
            Self::LuaTool(id) => egui::Id::new(("nuts-lua-tool", id)),
            other => egui::Id::new(other.title()),
        }
    }

    /// Custom tool and build tabs can be closed and reopened from the menus.
    pub fn closeable(&self) -> bool {
        matches!(
            self,
            Self::LuaTool(_)
                | Self::ToolStudio
                | Self::BuildSettings
                | Self::AnimationEditor
                | Self::Animator
        )
    }
}

/// Build the default editor layout:
///
/// ```text
/// +-----------+-----------------------------+-----------+
/// | Hierarchy |       Scene Viewport        | Inspector |
/// |           |                             |           |
/// |           +-----------------------------+           |
/// |           | Assets / Console / Build    |           |
/// |           | Settings / Lua tools        |           |
/// +-----------+-----------------------------+-----------+
/// ```
///
/// `initial_tool` is the id of the first custom Lua editor tool; when present
/// that tool opens as a docked tab by default.
pub fn default_layout(initial_tool: Option<&str>) -> DockState<Tab> {
    let mut state = DockState::new(vec![Tab::Viewport, Tab::Game, Tab::AnimationEditor]);

    let bottom_tabs = match initial_tool {
        Some(id) => vec![
            Tab::Assets,
            Tab::Console,
            Tab::BuildSettings,
            Tab::LuaTool(id.to_owned()),
        ],
        None => vec![Tab::Assets, Tab::Console, Tab::BuildSettings],
    };

    let surface = state.main_surface_mut();
    let [center, _hierarchy] = surface.split_left(NodeIndex::root(), 0.18, vec![Tab::Hierarchy]);
    let [center, _inspector] = surface.split_right(center, 0.67, vec![Tab::Inspector]);
    let [_viewport, _bottom] = surface.split_below(center, 0.72, bottom_tabs);

    state
}
