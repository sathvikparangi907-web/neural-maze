# Compass strip

The top 4 rows of the picture show which way the player looks: orange east, black south, blue-green
west, white north, with the direction straight ahead in the middle. It shows 144 degrees, and one
turn of 4.5 degrees moves it by exactly 2 pixels (`game/compass.py`).

- **Recordings**: the strip is drawn from the saved angles while reading, so there is no second copy
  of the data. It is the same as in the game for all 550,500 recorded frames.
- **Play**: the AI draws the strip itself. It gets a real one only in its start frames (and in the
  live game after R or T).
- **Comparison**: `compass` and `normal_more` both carry on from Model 2 for 25,000 steps, with the
  same samples and noise. The strip covers 4 rows that the other model does see.
- **Scores**: all models are scored without the top 4 rows. That hardly changes the older scores
  (`normal_more`: right place 12.3% both ways, valid view 89.0% -> 88.8%).

`strip.png`: real pictures after 0, 1, 2, 20 and 40 turns to the right, and inside the exit, from two places.

## Checks before the real run

| Check | Result |
|---|---|
| 1,000 samples, 10,000 steps from scratch | maze error 17x lower than copying the last frame, strip 30x lower; strip exactly right 99.8% |
| Trial of 2,000 steps: one-step error of the maze part | 0.00210 (Model 2: 0.00193) |
| Trial: strip exactly right after one step | 94.0% |
| Trial: own compass right in play, at frame 10 / 50 / 100 / 500 | 65% / 15% / 8% / 2% |
| Trial: own compass right in play, average of 500 frames | 9.0% |
| Trial: right place, 40 validation episodes | 12.6% (Model 2: 10.2%), +2.3 points [-1.3, +6.0] |

After 2,000 steps the strip slips by a pixel in 11 to 14% of the turns, and these slips add up. The
real run is 12 times longer. If the strip still slips then, the compass cannot help for long.

The success rule is in `LOG.md` (2027-01-02).
