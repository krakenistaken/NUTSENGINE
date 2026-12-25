-- Grid & Scatter Spawner
--
-- A custom NUTSSTUDIO editor tool: build a parented cube grid or a ring of
-- sprite quads straight into the scene that is open in the editor. Rediscovered
-- and hot-reloaded from assets/editor_tools while the editor runs.

tool_name = "Grid & Scatter Spawner"

local rows = 3
local columns = 4
local spacing = 1.25
local tint = { 0.35, 0.62, 1.0, 1.0 }

-- Entities this tool created, so "Clear Spawned Items" only removes its own
-- work. Ids are pruned against the scene in case they were deleted elsewhere.
local spawned = {}

local function alive_ids()
    local alive = {}
    for _, id in ipairs(editor.all_entities()) do
        alive[id] = true
    end
    return alive
end

local function prune_spawned()
    local alive = alive_ids()
    local kept = {}
    for _, id in ipairs(spawned) do
        if alive[id] then
            kept[#kept + 1] = id
        end
    end
    spawned = kept
end

local function remember(id)
    if id ~= nil then
        spawned[#spawned + 1] = id
    end
    return id
end

-- Blend the base tint towards white by `amount` (0..1).
local function tinted_white(amount)
    return tint[1] + (1.0 - tint[1]) * amount,
        tint[2] + (1.0 - tint[2]) * amount,
        tint[3] + (1.0 - tint[3]) * amount
end

local function spawn_cube_grid()
    prune_spawned()
    local root = remember(nuts.spawn_empty("Cube Grid"))
    if root == nil then
        nuts.warn("Grid & Scatter Spawner: could not create the grid parent")
        return
    end

    local count = 0
    local span = math.max(rows + columns - 2, 1)
    for row = 0, rows - 1 do
        for column = 0, columns - 1 do
            local x = (column - (columns - 1) * 0.5) * spacing
            local z = (row - (rows - 1) * 0.5) * spacing
            local id = remember(nuts.spawn_primitive("Grid Cube", "Cube", x, 0.5, z))
            if id ~= nil then
                editor.set_parent(id, root)
                local r, g, b = tinted_white((row + column) / span * 0.45)
                nuts.set_color(id, r, g, b, tint[4])
                count = count + 1
            end
        end
    end

    editor.set_selected_entity(root)
    editor.mark_dirty()
    nuts.log(string.format("Spawned a %d x %d cube grid (%d cubes)", columns, rows, count))
end

local function spawn_sprite_ring()
    prune_spawned()
    local root = remember(nuts.spawn_empty("Sprite Ring"))
    if root == nil then
        nuts.warn("Grid & Scatter Spawner: could not create the ring parent")
        return
    end

    local count = math.max(columns, 3)
    local radius = math.max(spacing * 1.5, 1.0)
    for index = 0, count - 1 do
        local angle = index / count * math.pi * 2.0
        local x = math.cos(angle) * radius
        local z = math.sin(angle) * radius
        local id = remember(nuts.spawn_primitive("Ring Sprite", "SpriteQuad", x, 0.75, z))
        if id ~= nil then
            editor.set_parent(id, root)
            -- Sprite quads face +Z, so rotate them to look outwards.
            nuts.set_rotation(id, 0.0, 90.0 - math.deg(angle), 0.0)
            nuts.set_scale(id, 0.85, 0.85, 0.85)
            local r, g, b = tinted_white(0.2 + 0.5 * index / math.max(count - 1, 1))
            nuts.set_color(id, r, g, b, tint[4])
        end
    end

    editor.set_selected_entity(root)
    editor.mark_dirty()
    nuts.log(string.format("Spawned a ring of %d sprites", count))
end

local function clear_spawned()
    prune_spawned()
    local removed = 0
    -- Delete back to front so children go before the parents that hold them.
    for index = #spawned, 1, -1 do
        if nuts.despawn(spawned[index]) then
            removed = removed + 1
        end
    end
    spawned = {}
    if removed == 0 then
        nuts.log("Nothing to clear")
        return
    end
    editor.set_selected_entity(nil)
    editor.mark_dirty()
    nuts.log(string.format("Removed %d spawned item(s)", removed))
end

function on_gui()
    ui.heading("Grid & Scatter Spawner")
    ui.label("Build grouped primitives directly into the active scene.")
    ui.separator()

    rows = math.floor(ui.slider("Rows", rows, 1, 12) + 0.5)
    columns = math.floor(ui.slider("Columns", columns, 1, 12) + 0.5)
    spacing = ui.slider("Spacing", spacing, 0.25, 4.0)
    tint[1], tint[2], tint[3], tint[4] =
        ui.color_edit("Base Tint", tint[1], tint[2], tint[3], tint[4])

    ui.separator()
    ui.horizontal(function()
        if ui.button("Spawn Cube Grid") then
            spawn_cube_grid()
        end
        if ui.button("Spawn Sprite Ring") then
            spawn_sprite_ring()
        end
    end)

    ui.separator()
    ui.label(string.format(
        "%d tracked item(s) in a scene of %d entities",
        #spawned,
        editor.entity_count()
    ))
    if ui.button("Clear Spawned Items") then
        clear_spawned()
    end
end
