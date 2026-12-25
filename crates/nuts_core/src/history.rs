//! Snapshot-based undo/redo history for scene editing.
//!
//! Full [`SceneData`] snapshots keep undo simple and make every edit undoable
//! without per-field commands: transform drags, inspector changes, hierarchy
//! operations, component edits and Lua editor-tool changes all flow through the
//! same stack. The editor coalesces continuous edits (drag a slider, drag a
//! gizmo) into one entry before calling [`EditHistory::push`].

use crate::scene::{EntityId, Scene, SceneData};

/// Default maximum number of states kept by [`EditHistory`].
pub const DEFAULT_HISTORY_LIMIT: usize = 100;

/// One restorable editor state: the scene plus the selection it was edited with.
#[derive(Debug, Clone, PartialEq)]
pub struct HistoryState {
    pub scene: SceneData,
    pub selection: Option<EntityId>,
}

/// Linear undo/redo stack of full scene snapshots.
#[derive(Debug, Clone)]
pub struct EditHistory {
    states: Vec<HistoryState>,
    cursor: usize,
    saved_cursor: Option<usize>,
    limit: usize,
}

impl EditHistory {
    /// Create a history containing `scene` as its first (and saved) state.
    pub fn new(scene: &Scene, selection: Option<EntityId>) -> Self {
        Self::with_limit(scene, selection, DEFAULT_HISTORY_LIMIT)
    }

    /// Create a history with an explicit snapshot limit (minimum `2`).
    pub fn with_limit(scene: &Scene, selection: Option<EntityId>, limit: usize) -> Self {
        Self {
            states: vec![HistoryState {
                scene: scene.snapshot(),
                selection,
            }],
            cursor: 0,
            saved_cursor: Some(0),
            limit: limit.max(2),
        }
    }

    /// Start over with `scene` as a fresh baseline (New Scene / Load Scene).
    pub fn reset(&mut self, scene: &Scene, selection: Option<EntityId>, saved: bool) {
        self.states = vec![HistoryState {
            scene: scene.snapshot(),
            selection,
        }];
        self.cursor = 0;
        self.saved_cursor = if saved { Some(0) } else { None };
    }

    /// Number of stored states, including the baseline.
    pub fn len(&self) -> usize {
        self.states.len()
    }

    pub fn can_undo(&self) -> bool {
        self.cursor > 0
    }

    pub fn can_redo(&self) -> bool {
        self.cursor + 1 < self.states.len()
    }

    /// Undo steps currently available.
    pub fn undo_steps(&self) -> usize {
        self.cursor
    }

    /// Redo steps currently available.
    pub fn redo_steps(&self) -> usize {
        self.states.len().saturating_sub(self.cursor + 1)
    }

    /// State the editor currently matches.
    pub fn current(&self) -> &HistoryState {
        &self.states[self.cursor]
    }

    /// True when the current state differs from the last saved state.
    pub fn is_modified(&self) -> bool {
        self.saved_cursor != Some(self.cursor)
    }

    /// Record the current state as the saved one (Save Scene).
    pub fn mark_saved(&mut self) {
        self.saved_cursor = Some(self.cursor);
    }

    /// Mark the scene dirty without a matching saved state (failed load).
    pub fn mark_unsaved(&mut self) {
        self.saved_cursor = None;
    }

    /// Push the current scene, dropping any redo branch.
    ///
    /// Returns `false` when the scene is identical to the current state so
    /// no-op edits never pollute the history.
    pub fn push(&mut self, scene: &Scene, selection: Option<EntityId>) -> bool {
        let state = HistoryState {
            scene: scene.snapshot(),
            selection,
        };
        if state.scene == self.current().scene {
            return false;
        }

        // A new edit after undoing discards the abandoned redo branch.
        if self.can_redo() {
            self.states.truncate(self.cursor + 1);
            if matches!(self.saved_cursor, Some(saved) if saved > self.cursor) {
                self.saved_cursor = None;
            }
        }

        self.states.push(state);
        self.cursor = self.states.len() - 1;

        // Keep the stack bounded, dropping the oldest states first.
        while self.states.len() > self.limit {
            self.states.remove(0);
            self.cursor -= 1;
            self.saved_cursor = match self.saved_cursor {
                Some(0) => None,
                Some(index) => Some(index - 1),
                None => None,
            };
        }

        true
    }

    /// Record a forced checkpoint before a continuous edit (for example a
    /// continuous edit session). Unlike [`Self::push`] this keeps an identical
    /// pre-edit snapshot so the stroke can always be undone as one action.
    pub fn checkpoint(&mut self, scene: &Scene, selection: Option<EntityId>) {
        let state = HistoryState {
            scene: scene.snapshot(),
            selection,
        };
        if self.can_redo() {
            self.states.truncate(self.cursor + 1);
            if matches!(self.saved_cursor, Some(saved) if saved > self.cursor) {
                self.saved_cursor = None;
            }
        }
        self.states.push(state);
        self.cursor = self.states.len() - 1;
        while self.states.len() > self.limit {
            self.states.remove(0);
            self.cursor -= 1;
            self.saved_cursor = match self.saved_cursor {
                Some(0) => None,
                Some(index) => Some(index - 1),
                None => None,
            };
        }
    }

    /// Step back one edit, returning the restored state.
    pub fn undo(&mut self) -> Option<HistoryState> {
        if !self.can_undo() {
            return None;
        }
        self.cursor -= 1;
        Some(self.states[self.cursor].clone())
    }

    /// Step forward one undone edit, returning the restored state.
    pub fn redo(&mut self) -> Option<HistoryState> {
        if !self.can_redo() {
            return None;
        }
        self.cursor += 1;
        Some(self.states[self.cursor].clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Transform;

    fn push_named_cube(scene: &mut Scene, history: &mut EditHistory, name: &str) {
        scene.create_entity(name, Transform::default());
        scene.update_world_transforms();
        assert!(history.push(scene, None));
    }

    fn entity_names(state: &HistoryState) -> Vec<&str> {
        state
            .scene
            .entities
            .iter()
            .map(|entity| entity.name.as_str())
            .collect()
    }

    #[test]
    fn undo_and_redo_walk_through_edits() {
        let mut scene = Scene::minimal_scene();
        let mut history = EditHistory::new(&scene, None);
        assert!(!history.can_undo());
        assert!(!history.can_redo());
        assert!(!history.is_modified());

        push_named_cube(&mut scene, &mut history, "Extra Cube");
        assert!(history.can_undo());
        assert!(history.is_modified());
        assert_eq!(history.undo_steps(), 1);

        let previous = history.undo().expect("undo state");
        assert!(!entity_names(&previous).contains(&"Extra Cube"));
        assert!(!history.can_undo());
        assert!(history.can_redo());

        let next = history.redo().expect("redo state");
        assert!(entity_names(&next).contains(&"Extra Cube"));
        assert!(!history.can_redo());
    }

    #[test]
    fn pushing_after_undo_clears_the_redo_branch() {
        let mut scene = Scene::minimal_scene();
        let mut history = EditHistory::new(&scene, None);
        push_named_cube(&mut scene, &mut history, "First");
        push_named_cube(&mut scene, &mut history, "Second");

        let restored = history.undo().expect("undo");
        assert_eq!(history.redo_steps(), 1);
        // The editor replaces its live scene with the restored snapshot, so
        // the next edit starts from the state that is now current.
        scene = Scene::from_snapshot(restored.scene);

        push_named_cube(&mut scene, &mut history, "Replacement");
        assert_eq!(history.redo_steps(), 0);
        assert!(entity_names(history.current()).contains(&"Replacement"));
        assert!(!entity_names(history.current()).contains(&"Second"));
    }

    #[test]
    fn identical_states_are_not_pushed() {
        let scene = Scene::minimal_scene();
        let mut history = EditHistory::new(&scene, None);
        assert!(!history.push(&scene, None));
        assert_eq!(history.len(), 1);
        assert!(!history.is_modified());
    }

    #[test]
    fn history_is_bounded_and_keeps_the_newest_states() {
        let mut scene = Scene::minimal_scene();
        let mut history = EditHistory::with_limit(&scene, None, 3);
        for index in 0..5 {
            push_named_cube(&mut scene, &mut history, &format!("Cube {index}"));
        }

        assert_eq!(history.len(), 3);
        assert_eq!(history.undo_steps(), 2);
        assert!(entity_names(history.current()).contains(&"Cube 4"));

        // Only the three newest states survive: undoing twice reaches the
        // state right after "Cube 2" was added.
        history.undo().expect("first undo");
        let oldest = history.undo().expect("second undo");
        assert!(entity_names(&oldest).contains(&"Cube 0"));
        assert!(entity_names(&oldest).contains(&"Cube 1"));
        assert!(entity_names(&oldest).contains(&"Cube 2"));
        assert!(!entity_names(&oldest).contains(&"Cube 3"));
        assert!(history.undo().is_none());
    }

    #[test]
    fn saved_state_tracks_the_undo_cursor() {
        let mut scene = Scene::minimal_scene();
        let mut history = EditHistory::new(&scene, None);
        push_named_cube(&mut scene, &mut history, "Extra");

        assert!(history.is_modified());
        history.mark_saved();
        assert!(!history.is_modified());

        history.undo().expect("undo");
        assert!(history.is_modified());
        history.redo().expect("redo");
        assert!(!history.is_modified());

        history.mark_unsaved();
        assert!(history.is_modified());
    }

    #[test]
    fn reset_starts_a_fresh_history() {
        let mut scene = Scene::minimal_scene();
        let mut history = EditHistory::new(&scene, None);
        push_named_cube(&mut scene, &mut history, "Extra");
        assert!(history.can_undo());

        history.reset(&scene, None, true);
        assert_eq!(history.len(), 1);
        assert!(!history.can_undo());
        assert!(!history.can_redo());
        assert!(!history.is_modified());

        history.reset(&scene, None, false);
        assert!(history.is_modified());
    }
}
