---
name: localnav-pointnav-geo-based-executor-front
description: For the front-only RGB interface with explicit turns. Drive the RGBD-backprojected navmesh local navigator — mark a point on anything you can see and the bridge snaps it to the navmesh and walks there with a greedy follower. Covers how to pick the point, how to read what comes back, and what to do on every status.
---

# Local Point Navigation (Geo-Based Executor)

For ordinary travel use **`hab_visual_point_navigate(point=[x, y])`**.
For a confirmed target follow NM-TERM-001. When available, use
**`hab_final_approach(view="front", point=[x, y])`**.

You mark a point on the picture you are looking at; the bridge back-projects that
pixel through the depth channel into a 3D hint, snaps it to the nearest reachable
navmesh point, and a greedy navmesh follower walks there. No learned policy, no
map shown to you, no coordinates accepted. **One call per hop: the call executes
immediately — there is no preview/confirm round-trip and no confirm_token.**

## How to pick the point

- The point uses the latest front RGB image automatically. The interface accepts
  neither `view` nor `image_ref`. To mark something off-screen, first turn until
  it is visible and choose the point on that new image.
- Mark **anything you can currently see** in the view. The point is **not restricted
  to floor**: an object body, a wall, a doorframe, or a doorway opening all work,
  because the pixel is back-projected through depth and the bridge then searches a
  small neighborhood around the anchor for a reachable navmesh point. If you can see
  it and depth exists there, it is a legal mark.
- `[x, y]` are normalized to the image: `x` 0 = left edge, 1 = right edge; `y` 0 = top,
  1 = bottom. `[0.5, 0.5]` is dead centre.
- What the bridge does with your mark, in order: sample depth in a small cross around
  the pixel → unproject to a 3D hint → generate candidate standoff points around it
  (default `standoff_m` 0.7) → snap each candidate to the navmesh (candidates whose
  snap is worse than ~0.75 m are rejected) → walk the best reachable candidate with
  the follower, stopping within `goal_radius` (default 0.3 m) of the snapped point.
  Consequences:
  - Marking a visible object gives you a waypoint at a standoff from its surface.
    Verify the active goal's identity before using the final approach procedure.
  - Marking the **floor past a doorway threshold**, centred in the opening, is the
    reliable way to cross it — the snap puts the goal inside the next room.
  - Marking a wall or doorframe is fine as a proxy — the follower walks to the
    reachable floor nearest that surface.
  - Only sky/ceiling above the horizon line is pointless: no depth, no hint.
- There is **no per-hop step cap and no geodesic distance cap** in this deployment:
  a single call walks as far as the navmesh path requires (default budget 200
  follower steps, effectively unlimited horizon). A long mark is legal, but every
  hop still ends with exactly one fresh front RGB observation — prefer chained bounded hops
  through visible proxies over one long shot when you need the intermediate
  observation.
- The camera sits at 1.25 m. Floor closer than about 1.7 m is below the bottom
  edge of the frame — you cannot mark the floor at your own feet or at the base
  of a target you are already standing next to. Use the visible target surface for
  the final approach point. When planning travel, keep in mind that floor far
  away bunches just below the horizon, so near the middle line a small vertical
  difference is several meters on the floor — something far away sits close to
  the horizon line, not at the bottom of the frame.
- The point belongs to the **latest** capture. After any movement, turn, or new
  observation, old points and image references are stale — mark a fresh one.

## What comes back

`status` plus a FRESH front RGB image. Every next hop MUST be marked on that
latest front RGB observation — never reuse a previous call's point, and never aim from memory.

| status | meaning | what to do |
|---|---|---|
| `reached_visual_point` | the follower arrived at the snapped point near your mark — **not** necessarily at your target; a fresh front RGB observation is attached | look at the attached front RGB observation: if the target is still metres away, the hop simply moved you closer, so mark the next point |
| `en_route_visual_point` | the hop moved but did not report arrival | inspect the fresh front RGB observation and re-mark from where you now stand |
| `navigation_blocked` | the follower reported blocked/unreachable/error mid-hop | inspect the fresh front RGB observation; turn toward a retreat route, then mark its current front image, then mark a clearly more open route |
| `self_check_required` (`near_zero_motion`) | the mark was valid but produced near-zero movement — usually the snap landed on your current patch | inspect `overlay_image`; mark a farther point, or accept that you are already on the spot |
| `self_check_required` (`target_too_close`) | the snapped goal is already within reach | you are effectively there; verify on the front RGB observation and proceed to the next decision |
| `no_depth_near_anchor` | no valid depth around the marked pixel (sky, glass, sensor hole) | mark a slightly different pixel on the same visible structure, or a nearby surface with clean depth |
| `no_reachable_point_near_anchor` / `snap_too_far` | nothing near the mark snaps onto the navmesh (beyond a wall, through glass, outside the walkable mesh) | the mark is not walkable from here — pick a visible proxy that is (open floor, doorway threshold) |
| `path_exceeds_horizon` | the geodesic path to the snap exceeds the horizon | effectively unreachable in this deployment (horizon is practically unbounded); if you passed an explicit small `horizon_m`, drop it or mark an intermediate proxy |
| `stale_image_ref` / `invalid_image_ref` | the point referred to an old capture | mark a fresh point on the latest front RGB observation |
| `missing_visual_anchor` / `point_required` / `bbox_not_allowed` | `hab_visual_point_navigate` requires `point=[x,y]` | retry with a normalized `point` on the latest view |

Every movement result also carries `planned_path_m` (geodesic length of the hop),
`displacement_m` (how far you actually moved), `steps_executed`,
`distance_to_visual_target`, and an `overlay_image` showing where your mark
landed. Use them to sanity-check the hop before deciding the next one.

## Working with the rest of the loop

1. `hab_init_scene`, every hop, and `hab_turn` return only the current front
   image. Choose when and where to observe; no scan sequence is prescribed.
2. Only points visible in the latest front image are accepted. `hab_turn`
   changes the heading and returns the new image.
3. Mark a point and call `hab_visual_point_navigate`. The call executes
   immediately — the returned front RGB observation is the post-move observation.
4. On `reached_visual_point`, inspect the attached front RGB observation; if the target is
   not actually there, keep going — mark the next point.
5. Use `post_move_surface` for the horizontal distance from your new position to
   the originally clicked surface. To check a different visible surface without
   moving, optionally call `hab_measure_distance(view="front", point=[x,y])` on its interior.
   Use `horizontal_distance_m` for the gap and `depth_m` for optical depth.
   For mixed or invalid depth, choose a clear point on the latest view.
6. Once a target is identified, use NM-TERM-001. When available, call `hab_final_approach(view="front", point=[x, y])` once, even
   if already close. Set point=[x, y] to a single pixel inside the nearest
   visible target surface. Normalize from the top left. Avoid edges, supports,
   floor and occluders. Apply NM-TERM-001 to the result, including its limit of
   one additional direct move per target. The ordinary hop recovery rules apply
   only to travel before this final approach.


## Reference

- `references/failure-playbook.md` — worked examples of each status, and how the
  hop numbers look in each case.
