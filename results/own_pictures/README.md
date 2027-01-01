# Training on the model's own pictures

Every model so far only saw real past frames in training, but sees its own pictures while playing.
Two runs carry on from Model 2 (`memory_actions`, step 150,000) for 25,000 steps:

- `own_pictures`: in three quarters of the steps the newest 1 to 8 past frames are made by the model
  itself, with the play settings (3 sampling steps, context noise 0.1). The keys and the target stay
  real. The other quarter are normal steps.
- `normal_more`: normal training, to compare with. It gets the same samples and the same training noise.

## Short trials (2,000 steps, before the real runs)

Fresh starts with the real past from 800 points of the validation episodes:

| | One-step validation loss | Wrong place after 5 steps | after 10 | after 20 | Broken pictures after 20 |
|---|---|---|---|---|---|
| Model 2, the start | 0.00216 | 8.2% | 15.0% | 32.9% | 8.6% |
| normal training | 0.00214 | 7.0% | 14.2% | 30.2% | 10.0% |
| own pictures, no limit | 0.00248 | 12.0% | 22.0% | 41.9% | 18.0% |
| own pictures, with the limit | 0.00228 | 7.4% | 15.1% | 32.6% | 8.8% |

The first version made the model worse (+7.0 points [+4.6, +9.5] after 10 steps). Once its pictures
show another place, the real next frame contradicts them, and the model learns to mix the two. So
`own_limit: 0.008` was added: a sample keeps its real frames if the newest own picture is further
than this (mean squared error) from the real one. It keeps 95% of the samples after 1 own picture
and 66% after 8. That removed the harm, but 2,000 steps show no gain yet: +0.1 points [-1.6, +1.9].

The success rule is in `LOG.md` (2027-01-01).
