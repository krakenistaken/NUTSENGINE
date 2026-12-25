-- Selection Tweaker
--
-- A custom NUTSSTUDIO editor tool: one-click cleanup actions for the current
-- selection. Works in Edit Mode and on the live Play Mode scene.

tool_name = "Selection Tweaker"

local SNAP_STEP = 0.5
local GROUND_Y = 0.5

local function selected_id()
    local id = editor.selected_entity()
    if id == nil then
        nuts.warn("Selection Tweaker: select an entity first")
    end
    return id
end

local function round_to(value, step)
    return math.floor(value / step + 0.5) * step
end

local function finish(message)
    editor.mark_dirty()
    nuts.log(message)
end

local function snap_to_grid()
    local id = selected_id()
    if id == nil then
        return
    end
    local x, y, z = nuts.get_position(id)
    nuts.set_position(
        id,
        round_to(x, SNAP_STEP),
        round_to(y, SNAP_STEP),
        round_to(z, SNAP_STEP)
    )
    finish(string.format("Snapped %s to the %.2f grid", nuts.get_name(id), SNAP_STEP))
end

local function drop_to_ground()
    local id = selected_id()
    if id == nil then
        return
    end
    local x, _, z = nuts.get_position(id)
    nuts.set_position(id, x, GROUND_Y, z)
    finish(string.format("Dropped %s to the ground", nuts.get_name(id)))
end

local function randomize_pastel_color()
    local id = selected_id()
    if id == nil then
        return
    end

    -- Pastel tones: high value, mild saturation.
    local r = 0.55 + math.random() * 0.4
    local g = 0.55 + math.random() * 0.4
    local b = 0.55 + math.random() * 0.4
    local ok, err = pcall(nuts.set_color, id, r, g, b, 1.0)
    if not ok then
        nuts.warn(string.format("Selection Tweaker: %s", tostring(err)))
        return
    end
    finish(string.format("Randomized the color of %s", nuts.get_name(id)))
end

local function spin_y()
    local id = selected_id()
    if id == nil then
        return
    end
    nuts.rotate(id, 0.0, 45.0, 0.0)
    finish(string.format("Spun %s by +45 degrees around Y", nuts.get_name(id)))
end

function on_gui()
    ui.heading("Selection Tweaker")

    local id = editor.selected_entity()
    if id == nil then
        ui.label("Nothing is selected. Click an entity in the viewport.")
    else
        ui.label(string.format("Selected: %s (#%d)", nuts.get_name(id), id))
    end
    if editor.is_playing() then
        ui.label("Play Mode: changes are temporary.")
    end
    ui.separator()

    if ui.button("Snap to Grid (0.5)") then
        snap_to_grid()
    end
    if ui.button("Drop to Ground (Y = 0.5)") then
        drop_to_ground()
    end
    if ui.button("Randomize Pastel Color") then
        randomize_pastel_color()
    end
    if ui.button("Spin +45° Y") then
        spin_y()
    end
end
