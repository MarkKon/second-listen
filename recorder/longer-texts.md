# Longer texts to dictate

Read them at your normal dictation pace. Pause where it feels natural and fix whatever comes out wrong. Saying it slightly differently is fine, as long as the saved text matches what you actually said.

## 1. Strong and weak convergence

So the question we keep coming back to is the difference between strong and weak convergence. Strong convergence measures how close the numerical path stays to the true path, driven by the same Brownian motion. Weak convergence only asks whether expectations of smooth functions of the solution are close. For the Euler–Maruyama scheme the strong order is one half, but the weak order is one. If you want strong order one, you can use the Milstein scheme, which adds a correction term involving the derivative of the diffusion coefficient. With commutative noise that's cheap, but in general you need to simulate Lévy areas, and that's where it gets expensive. In our experiments we halved the step size from zero point zero one to zero point zero zero five, and the error dropped by roughly a factor of the square root of two, which is exactly what you'd expect for order one half.

## 2. Instructions to an agent

Okay, can you please do the following, and read this carefully before starting. Don't modify anything in the tests folder. Only change the training script and the config file. In the config, set the learning rate to three times ten to the minus four, the batch size to thirty-two, and the number of warm-up steps to five hundred. Then run a short job on Datalab with SLURM, one GPU, a two-hour time limit, and write the checkpoints to the scratch directory, not to my home folder. When it's done, don't commit anything yet. Instead, give me a short summary of the validation loss after every epoch, and tell me whether anything looks off. If the loss goes up after epoch three, stop and ask me before trying anything else.

## 3. Flow matching and adjoint matching

The idea behind flow matching is surprisingly simple. You pick a probability path between a simple distribution, usually a standard Gaussian, and the data distribution. Then you regress a neural network onto the conditional vector field of that path. There's no simulation during training, which is what makes it so much cheaper than the older continuous normalising flows. Now, adjoint matching tackles a different problem: reward fine-tuning. You already have a pretrained flow or diffusion model, and you want to tilt it toward samples with a higher reward, without destroying everything it learned. The trick is to turn the stochastic optimal control problem into a regression problem on the lean adjoint state, which you get by solving an ODE backwards in time. What I'm still not sure about is how sensitive this is to the choice of the memoryless noise schedule.

## 4. NMR

Looking at the proton NMR spectrum, the aromatic region between seven and eight ppm has two doublets, each integrating to two protons, which points to a para-substituted benzene ring. The coupling constant is about eight point five hertz, so these are ortho couplings. Then there's a singlet at three point eight ppm, integrating to three, which is almost certainly a methoxy group. In the carbon spectrum we'd expect the ipso carbon next to the oxygen to sit around one hundred and sixty ppm. What I don't understand yet is the small broad peak near one point six ppm. It might just be water in the deuterated chloroform, but I'd like to rerun the sample after drying it, and maybe also take a COSY and an HSQC to be sure.

## 5. This project

So the plan for the dictation project is as follows. We use Cohere Transcribe 2 Nano as the main model, because it's small, fast and already more accurate on my voice than Parakeet. The larger two-billion-parameter model acts as a teacher and as a second opinion. Every time I correct a transcription, we store the audio, the original text and my correction, and that becomes training data. Once we have about an hour of verified speech, we fine-tune Nano with LoRA, probably rank sixteen, and compare it against the base model on a held-out test set, including some technical terms it has never seen during training. If that works, the next step is a native Mac app with a global shortcut, and eventually something that runs on my iPhone. And honestly, if it gets Kioku, Codex and Euler–Maruyama right every single time, I'll be very happy.

## 6. Free-form, no script

Pick one of these and just talk for a minute or two, thinking aloud the way you'd dictate to an agent:

- Explain what you're working on this week and what's blocking you.
- Walk through how you would debug a training run whose loss suddenly becomes NaN.
- Describe your ideal research setup: tools, agents, home server, and how they fit together.
