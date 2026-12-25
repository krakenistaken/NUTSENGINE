-- Hero Cube controller.
-- Always shows motion in Play Mode, with additive WASD / arrow movement.

local last_bob = 0.0
local pulse = 0.0
local last_collision_log = -1.0

function on_start(id)
    nuts.log("Hero Cube controller started for entity #" .. id)
    last_bob = 0.0
    pulse = 0.0
    last_collision_log = -1.0
end

-- Phase 5 physics contacts arrive after the solver runs. Resting contacts fire
-- every frame, so keep the Console readable with a half-second cooldown.
function on_collision(id, other_id, nx, ny, nz, is_trigger)
    local now = nuts.elapsed_time()
    if is_trigger or now - last_collision_log < 0.5 then
        return
    end
    last_collision_log = now
    nuts.log(string.format(
        "Hero Cube collided with entity #%d (normal %.2f, %.2f, %.2f)",
        other_id,
        nx,
        ny,
        nz
    ))
end

function on_update(id, dt)
    local x, y, z = nuts.get_position(id)

    -- Keyboard movement. A/D and left/right move on X; W/S and
    -- up/down move on Z. Holding both directions cancels out.
    local move_x = nuts.axis("A", "D")
    if move_x == 0.0 then
        move_x = nuts.axis("LEFT", "RIGHT")
    end

    local move_z = nuts.axis("W", "S")
    if move_z == 0.0 then
        move_z = nuts.axis("UP", "DOWN")
    end

    x = x + move_x * 2.4 * dt
    z = z + move_z * 2.4 * dt

    -- Preserve Inspector edits by applying only the change in bob height.
    local bob = math.sin(nuts.elapsed_time() * 2.2) * 0.16
    y = y + (bob - last_bob)
    last_bob = bob

    nuts.set_position(id, x, y, z)
    nuts.rotate(id, 0.0, 55.0 * dt, 0.0)

    if nuts.was_key_pressed("SPACE") then
        pulse = 1.0
        nuts.log("Hero pulse triggered for entity #" .. id)
    end

    if pulse > 0.0 then
        pulse = math.max(0.0, pulse - dt * 2.5)
        -- Flash warmer without drowning the crate texture in a color tint.
        local glow = pulse
        nuts.set_color(
            id,
            1.0,
            0.94 - 0.26 * glow,
            0.86 - 0.50 * glow,
            1.0
        )
    else
        nuts.set_color(id, 0.98, 0.94, 0.86, 1.0)
    end
end
