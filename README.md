# Warm-Starting Soft Actor-Critic with Behavioral Cloning for Cluttered Manipulation

Cornell CS 5335 (Robot Learning) final project — testing whether pretraining a SAC agent's actor network on Behavioral Cloning weights accelerates learning on a cluttered obstacle-sorting task.

**Team:** Mihili Herath, Janice Shen, Troy Wu
**My contribution:** Implemented the SAC and BC-warm-started SAC training loops, ran all training experiments (400,000 environment steps per condition on Google Colab), and produced the diagnostic metrics used in the analysis.

[📄 Full report (PDF)](./report.pdf) · [📓 Training notebook](./RL_SAC.ipynb)

---

## What we tested

A simulated Franka Panda arm must pick up three cluttered block obstacles and place them in a target zone (built in RLBench/CoppeliaSim). We compared two initialization strategies for a Soft Actor-Critic agent:
- **SAC cold start** — actor and critics initialized randomly
- **BC-SAC** — actor's shared trunk warm-started from a Behavioral-Cloning-pretrained policy (80 expert demonstrations, ~22K training pairs), critics still random

Hypothesis: the BC prior encodes collision-avoiding behavior that random exploration would take much longer to discover, so BC-SAC should converge faster.

## What we found

Neither condition reached non-zero task success after 400,000 environment steps. Rather than stop there, we used the diagnostic metrics (critic loss, entropy coefficient, actor loss) to characterize *how* the two methods differed even while sharing the same headline outcome — BC-SAC's critic loss started an order of magnitude lower and the two methods converged to statistically indistinguishable values by 400k steps, meaning the warm-start advantage didn't survive fine-tuning under this setup.

We also root-caused a gripper-control bug through direct inspection of the action-output distribution (the original single-Gaussian BC head produced a distribution that rarely crossed into valid gripper-open range), which drove a fix to a split Gaussian/Bernoulli action head architecture.

Full method, hyperparameters, and analysis in the [report](./report.pdf).

## Tech stack

Python, PyTorch, RLBench, PyRep, CoppeliaSim, Google Colab (GPU)

## Reproducing

The notebook is written to run top-to-bottom on a fresh Colab GPU runtime — it installs CoppeliaSim, PyRep, and RLBench, mounts Drive for checkpointing, and runs both training conditions sequentially. Each condition takes ~56 hours due to CoppeliaSim's simulation overhead (~2 env steps/sec).
