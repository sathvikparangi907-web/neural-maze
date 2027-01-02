# Interview questions

Short answers to say out loud. New questions go under their topic.

## Diffusion (step 1.4, MNIST)

**Why use EDM instead of DDPM?**
Speed. On MNIST, EDM gave readable digits in 10 network calls; our DDPM sampler
uses 1,000. A real-time game needs very few calls per frame.

**What does preconditioning do?**
It scales the network's input and output so they stay a similar size at every
noise level. It also mixes in the noisy input, so an almost clean image passes
through nearly unchanged.

**How does the model know which digit to draw?**
Each digit has a learned vector, which is added to the noise-level vector. The
result scales and shifts the features in every block. The maze model will take
the player's action the same way.

## World Models (2018)

**Why does the car drive better with the memory h than with z alone?**
z only describes the current frame. h also carries what has been happening and
what the model expects next, such as speed and an upcoming turn, so the
controller can act early instead of only reacting.

**Why did a more random dream produce a better agent in the real game?**
The dream has mistakes that an agent can exploit. Randomness makes those tricks
unreliable, so the agent has to learn behaviour that also works in the real game.
Too much randomness makes the dream impossible to learn from.

## DIAMOND (2024)

**Why does drift matter more in a world model than in an image generator?**
A world model feeds its own output back in, so small errors build up frame after
frame. An image generator makes each image once, so its errors stay in that image.

**Why can one sampling step give a blurry frame?**
When several futures are possible, one step gives roughly their average, which
looks blurry. More steps let the model commit to one.

## GameNGen (2024)

**Why does GameNGen add noise to the context frames?**
In training the model sees perfect past frames, but in play it sees its own
slightly wrong ones. Adding noise to the context during training teaches it to
correct imperfect frames instead of copying their errors, which reduces drift.
The noise level is also given to the network, so it knows how much to trust them.

## Raycasting (steps 2.1 and 2.2)

**How does a raycaster make a flat map look 3D?**
It sends one ray per screen column and draws a vertical stripe where the ray hits
a wall. Height is 64 divided by the distance, so near walls look taller.

**Why use DDA instead of moving along the ray in small steps?**
DDA jumps from one grid line to the next, so it gives the exact distance and
can't miss a wall corner. Small steps are slower and can skip corners.

**Why use perpendicular distance?**
Rays at the edge of the view travel further to the same flat wall. Using their
full length would make the wall look curved (fisheye). The perpendicular distance
is the same for every ray that hits a wall you face straight on, so it looks flat.

## Movement and speed (steps 2.3 to 2.5)

**How does the player slide along walls?**
x and y are checked separately. If moving in x would hit a wall but moving in y
would not, only the y move happens, so the player slides instead of sticking.

**How did you make the renderer faster?**
The simple version follows 64 rays one after another in Python. The fast one keeps
all 64 in NumPy arrays and moves them together, so there are far fewer Python
steps. On one core it went from about 4,400 to 7,900 frames per second.

**How do you know the fast renderer is correct?**
The simple version is kept as a reference. A test draws 100 random positions, plus
some straight along the grid, with both and requires every pixel to be identical.

## Bots and data (steps 2.6 to 2.8)

**How do you know each action is matched to the right frame?**
A test restarts the game from each episode's saved starting state, replays the
saved actions and requires every frame to be identical. A second test shifts the
actions by one step and checks that the replay no longer matches.

**Why not just record random play?**
Random play wanders around one area, so many places would be rare and the model
would draw them badly. Explorer, spinner and exit-seeking bots add long walks,
full turns and the exit.

**How did you make sure the whole maze is covered?**
I measured the share of frames in each cell. With random targets only 48 of 67
cells reached 1%. Starting episodes at, and sending bots to, the least visited
cells brought all 67 above 1%.

## Full dataset (step 2.9)

**Why split by episode and not by frame?**
Neighbouring frames are almost identical. Splitting by frame would put near copies
of training frames in the test set, so the test score would look too good.

**How do you know the 500,000 frames are correct?**
Every episode was replayed in the game from its saved start and actions, and every
frame matched exactly. No two episodes have the same start and actions.

**How can 500,000 frames fit in 265 MB?**
Uncompressed they are about 6 GB. The pictures are large areas of flat colour, so
the fast lossless LZF compression shrinks them about 23 times.

## Plain U-Net baseline (steps 3.1-3.2)

**Why compare with repeating the last frame?**
Neighbouring frames are very similar, so even a useless model can get a low error.
Copying is the simplest guess. My model's error is 4 times lower for back, 10 times
for forward and 22 times for turns. For "none" copying is already perfect.

**Why are single predictions good, but long rollouts bad?**
In a rollout the model reads its own output. Small mistakes go back in as input and
grow, and it never saw such damaged frames in training. In one rollout the error went
from 0.0004 at frame 1 to 0.55 at frame 100.

**Why does a model trained with mean squared error give blurry pictures?**
When several next frames are possible, the average of them has the lowest error, and
an average of sharp pictures is blurry. A diffusion model samples one of them instead.

## Diffusion model (steps 3.3-3.5)

**Why is sigma_data=0.5 right when the frames have a standard deviation of 0.42?**
EDM's formulas assume the data is centred on 0, but the frames average -0.29. What
matters is the typical size of a pixel value, the root mean square, which is 0.51.

**What does the preconditioning in EDM do?**
It scales the input and output so the network always sees and predicts values of a
normal size. At low noise most of the noisy input is kept; at high noise the network
has to draw the whole picture.

**Why was sampling with 1 or 2 steps bad, and what fixes it?**
Sampling starts at noise level 80, but training draws levels around 0.3 and almost
never sees 80, so the first guess is poor. With 1 or 2 steps nothing corrects it.
Starting at 5 cut the 1-step error 11 times in the overfit test.

## Context noise (steps 4.1-4.3)

**Why train a second copy without context noise?**
The context-noise model also got 50,000 extra steps. Without the second copy, a gain could
come from the noise or from the extra training, and nobody could tell which.

**Why is the noise level given to the network?**
So it knows how far to trust the past frames. When the level is high, it relies on them
less. The level can then also be chosen at play time.

**Why choose the play-time level on validation episodes, not on the drift test?**
Choosing on the test set would make the test score look better than it really is. The test
should only measure a choice that is already made.

## Memory experiment

**How did you separate a memory problem from errors adding up?**
I restarted the model from real frames, so there were no built-up errors. It still got lost
about twice as often from ambiguous starts, so missing memory plays a part.

**Why space the past frames out up to 64 steps back, instead of using the last 65?**
Nearby frames look almost the same. Spacing them out reaches 64 steps back with only 8
pictures, so the model stays small and fast.

**Why do the new inputs start with zero effect?**
So they cannot disturb what the model already knows. It starts with the same output as the
trained model and learns to use the new inputs gradually.

## Memory experiment: results

**Longer memory did not help. Why is that still a useful result?**
Part A only showed that getting lost goes together with ambiguous frames. The experiment
tested the cause directly, and the obvious fix failed. The success rule was written before
training, so I could not pick a flattering score afterwards.

**How do you know the memory models did not just get lost before they could use their memory?**
I restarted them from 2,000 real points with their real past frames and actions. Even when a
clear view was in memory, they got lost as often as the model with 4 frames.

**What does a 95% interval of [-3.1, +1.4] tell you?**
The true difference could be a small loss or a small gain, so there is no proof of either. It
does make a big gain very unlikely.

## Step 5.1: the live game

**Why measure both smooth movement and right place?**
They catch different failures. A model can move correctly but be lost, and one score alone
would hide that.

**How do you know the smooth movement score works?**
I tested it where the answer is known. Real frames score 97%, opposite keys 12%, and pictures
from random places 1%.

**How did you reach 20 steps per second?**
The model uses only 3 sampling steps per picture and is compiled. Without compiling, the loop
ran at 17 to 19 steps per second.

## Step 4.4: memory check and logic tests

**How did you check whether a model uses its memory?**
I replaced only the old frames or keys and kept the random numbers the same. The picture
changed less than it does from randomness alone, so the memory was mostly ignored.

**Why score against both the real game and the AI's own pictures?**
A model could invent a different maze but stay consistent in it. The two scores separate
"wrong but consistent" from "not consistent at all". Mine was mostly the second.

**Why does a model with tiny one-step errors still get lost?**
Each picture becomes the input for the next one, so small errors add up. In training it only
saw real frames, so it never learned to correct its own mistakes.

## Training on the model's own pictures

**Why train a model on its own pictures?**
In training it only sees real frames, but while playing it sees its own, slightly wrong ones.
Training on them lets it practise the situation it is really used in.

**Your first trial made the model worse. What did you do?**
I checked that the inputs matched the play loop, then looked at the targets. When its pictures had
drifted to another place, the real next frame contradicted them. Leaving those samples out removed the harm.

**Why do you need a comparison run if you already have Model 2?**
25,000 more steps could help on their own. The comparison run gets the same steps, samples and
noise, so any difference comes from the own pictures.

## Own pictures: the result

**Your model scored higher. Why do you say it failed?**
The rule, written before training, needed the whole 95% range above 0. It was -0.6 to +3.5, so
the gain could be chance.

**It was smoother, so why not use it in the game?**
I tested the game's rules too. It reached the exit in only 8 of 20 walks, against 19 for the
current model. Average scores hid that.

**What can a compass fix, and what can't it?**
It shows direction, which removes about a third of the confusion between places that look alike.
It doesn't show position, so two identical corridors facing the same way still look the same.

## Compass strip: before training

**Why draw a compass inside the picture instead of giving the model the angle?**
The model must run on its own output. If the game gave it the true angle while playing, it would
no longer be a game made only by the network.

**How do you make sure the compass is the only difference between the two runs?**
Same start model, steps, samples, noise and settings; a test checks that the configs differ in one
line. All models are scored without the strip's rows, so drawing it well earns nothing by itself.

**The one-step strip accuracy was 94%. Why is that not good enough?**
Each picture is built on the last one, so small slips add up. In the trial the compass was right
65% of the time after 10 frames, but only 8% after 100.
