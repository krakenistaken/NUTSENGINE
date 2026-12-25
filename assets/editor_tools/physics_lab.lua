-- Physics & Texture Lab
--
-- A custom NUTSSTUDIO editor tool for the Phase 5 playground: it spawns a
-- bouncy rigid body, fires impulses at the current selection and cycles the
-- texture of the selected mesh. Everything happens on the live scene, so hit
-- Play (or Step) to watch gravity, contacts and `on_collision` scripts run.

tool_name = "Physics & Texture Lab"

local BOUNCE_HEIGHT = 4.5
local BOUNCE_RESTITUTION = 0.75
local BOUNCE_TEXTURE = "assets/textures/crate_box.png"
local IMPULSE_Y = 6.0

-- Texture cycle: checker -> crate -> badge -> None -> checker ...
local TEXTURE_CYCLE = {
    "assets/textures/checker.png",
    "assets/textures/crate_box.png",
    "assets/textures/badge_star.png",
}

local function selected_id(action)
    local id = editor.selected_entity()
    if id == nil then
        nuts.warn(string.format("Physics & Texture Lab: select an entity to %s", action))
    end
    return id
end

local function next_texture(current)
    if current == nil then
        return TEXTURE_CYCLE[1]
    end
    for index, path in ipairs(TEXTURE_CYCLE) do
        if path == current then
            -- Past the last entry the cycle wraps back to "no texture".
            return TEXTURE_CYCLE[index + 1]
        end
    end
    return TEXTURE_CYCLE[1]
end

local function spawn_bouncy_drop_cube()
    local id = nuts.spawn_primitive("Bouncy Drop Cube", "Cube", 0.0, BOUNCE_HEIGHT, 0.0)
    if id == nil then
        nuts.warn("Physics & Texture Lab: could not spawn the bouncy cube")
        return
    end

    nuts.add_rigidbody(id, "dynamic", BOUNCE_RESTITUTION)
    nuts.add_box_collider(id, 0.5, 0.5, 0.5)
    nuts.set_texture(id, BOUNCE_TEXTURE)
    nuts.set_color(id, 1.0, 0.94, 0.82, 1.0)
    editor.set_selected_entity(id)
    editor.mark_dirty()
    nuts.log(string.format(
        "Spawned bouncy drop cube #%d at Y = %.2f (restitution %.2f)",
        id,
        BOUNCE_HEIGHT,
        BOUNCE_RESTITUTION
    ))
end

local function launch_impulse_up()
    local id = selected_id("receive an impulse")
    if id == nil then
        return
    end

    -- `apply_impulse` needs a RigidBody; report the error instead of failing.
    local ok, err = pcall(nuts.apply_impulse, id, 0.0, IMPULSE_Y, 0.0)
    if not ok then
        nuts.warn(string.format("Physics & Texture Lab: %s", tostring(err)))
        return
    end

    editor.mark_dirty()
    local vx, vy, vz = nuts.get_velocity(id)
    nuts.log(string.format(
        "Applied +%.1f Y impulse to %s - velocity is now (%.2f, %.2f, %.2f)",
        IMPULSE_Y,
        nuts.get_name(id),
        vx,
        vy,
        vz
    ))
end

local function cycle_texture()
    local id = selected_id("change the texture of")
    if id == nil then
        return
    end

    local ok, current = pcall(nuts.get_texture, id)
    if not ok then
        nuts.warn(string.format("Physics & Texture Lab: %s", tostring(current)))
        return
    end

    local upcoming = next_texture(current)
    nuts.set_texture(id, upcoming)
    editor.mark_dirty()
    nuts.log(string.format(
        "Texture of %s: %s -> %s",
        nuts.get_name(id),
        current or "None",
        upcoming or "None"
    ))
end

local function explosion_shockwave()
    local id = selected_id("receive an explosion")
    if id == nil then
        return
    end
    local x, y, z = nuts.get_position(id)
    local ok, err = pcall(function()
        nuts.add_explosion_force(
            id,
            14.0,
            x - 1.5,
            y - 0.75,
            z,
            9.0,
            0.5,
            ForceMode.Impulse
        )
    end)
    if not ok then
        nuts.warn(string.format("Physics & Texture Lab: %s", tostring(err)))
        return
    end
    editor.mark_dirty()
    nuts.log(string.format("Explosion shockwave applied to %s", nuts.get_name(id)))
end

local function torque_spin_impulse()
    local id = selected_id("receive a torque impulse")
    if id == nil then
        return
    end
    local ok, err = pcall(function()
        nuts.add_torque(id, 0.0, 32.0, 0.0, ForceMode.Impulse)
    end)
    if not ok then
        nuts.warn(string.format("Physics & Texture Lab: %s", tostring(err)))
        return
    end
    editor.mark_dirty()
    nuts.log(string.format("Applied Y torque impulse to %s", nuts.get_name(id)))
end

function on_gui()
    ui.heading("Physics & Texture Lab")
    ui.label("Spawns rigid bodies, fires impulses and cycles mesh textures.")
    if editor.is_playing() then
        ui.label("Play Mode: gravity, contacts and on_collision run every frame.")
    else
        ui.label("Press Play (or Step) to run the solver on this scene.")
    end
    ui.separator()

    if ui.button("Spawn Bouncy Drop Cube") then
        spawn_bouncy_drop_cube()
    end
    if ui.button("Launch Impulse Up (+6 Y)") then
        launch_impulse_up()
    end
    if ui.button("Explosion Shockwave (AddExplosionForce)") then
        explosion_shockwave()
    end
    if ui.button("Torque Spin Impulse") then
        torque_spin_impulse()
    end
    if ui.button("Cycle Texture on Selected") then
        cycle_texture()
    end

    ui.separator()
    local id = editor.selected_entity()
    if id == nil then
        ui.label("Nothing selected.")
    else
        ui.label(string.format("Selected: %s (#%d)", nuts.get_name(id), id))
    end
    ui.label(string.format("%d entities in the scene", editor.entity_count()))
end
