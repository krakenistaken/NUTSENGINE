-- Child Badge Sprite: local Y spin plus a gentle color pulse.
--
-- The vertex color multiplies the badge texture, so the pulse stays bright
-- and warm to keep the star readable next to the tinted glow.

function on_start(id)
    nuts.log("Badge spinner started for entity #" .. id)
end

function on_update(id, dt)
    nuts.rotate(id, 0.0, 120.0 * dt, 0.0)

    local wave = 0.5 + 0.5 * math.sin(nuts.elapsed_time() * 3.0)
    nuts.set_color(
        id,
        1.0,
        0.82 + 0.18 * wave,
        0.55 + 0.45 * wave,
        1.0
    )
end
