---
name: render-check
description: Visually verify the raycaster or a model rollout by saving frames and GIFs. Use after changing rendering, movement, collision, or when evaluating rollouts.
---
1. Render from 4 fixed poses defined in tests/poses.py and save PNGs scaled 8x
   to outputs/render_check/.
2. Save a GIF of 40 left turns from the start pose and a GIF of walking forward
   into the nearest wall.
3. Check and report: walls are straight (no fisheye), 40 turns return to the
   first frame exactly, walking into a wall stops movement, wall colours match
   the map's wall types.
4. Run pytest tests/test_env.py and report results.
