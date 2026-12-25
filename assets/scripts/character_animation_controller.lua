-- Character animation controller for a .nutchar with Idle, Walk and Attack takes.
-- The selected/default take starts automatically when gameplay begins.

local walking = false

local function has_animation(id, wanted)
    for _, name in ipairs(nuts.get_animation_names(id)) do
        if string.lower(name) == string.lower(wanted) then
            return true
        end
    end
    return false
end

local function play(id, name, transition, loop)
    if has_animation(id, name) then
        nuts.play_animation(id, name, transition, loop)
        return true
    end
    return false
end

function on_start(id)
    if not play(id, "Idle", 0.0, true) then
        nuts.warn("Character animation: no Idle take found on entity #" .. id)
    end
end

function on_update(id, dt)
    local wants_walk = nuts.is_key_down("W")
    if wants_walk ~= walking then
        walking = wants_walk
        play(id, walking and "Walk" or "Idle", 0.2, true)
    end

    if nuts.was_mouse_button_pressed("left") then
        -- One-shot attack: the previous Walk/Idle take resumes automatically
        -- with the same 0.15-second crossfade after the attack finishes.
        play(id, "Attack", 0.15, false)
    end
end
