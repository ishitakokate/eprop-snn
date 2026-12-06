hi# E-Prop SNN
### Implementing Eligibility Propagation in Spiking Neural Networks

**Status:** Active — building from foundations toward full recurrent implementation  
**Author:** Ishita, Undergraduate Student, Mumbai.  
**Framework:** Brian2 (Python)  
**Based on:** Bellec et al. (2020), "A solution to the learning dilemma for recurrent networks of spiking neurons", Nature Communications

---

## Overview

This repository implements eligibility propagation (e-prop), a biologically 
plausible learning algorithm for recurrent spiking neural networks introduced 
by Bellec et al. in 2020. E-prop bridges the gap between biologically realistic 
local learning rules (like STDP) and the task performance achievable with 
backpropagation, using three components:

1. **Eligibility traces** — synapse-local decaying memory of recent activity
2. **Learning signal** — top-down error signal from output layer
3. **Weight update** — eligibility trace × learning signal

Unlike backpropagation through time (BPTT), e-prop is online, local in time, 
and nearly local in space which makes it a serious candidate for implementation 
on neuromorphic hardware like Intel's Loihi 2.

---

## Repository Structure
eprop-snn/
├── notebooks/ ← implementation notebooks, building up from foundations
├── experiments/ ← rigorous multi-seed experimental runs
├── figures/ ← publication-quality figures
└── papers/ ← key literature informing this work


---

## Notebooks

### 01 — E-Prop Foundations
It implements a minimal e-prop circuit: input → hidden → output, with 
the hidden→output weight trained via eligibility trace × learning signal. 
It deemonstrates clean convergence from w=0.3 to reliable output firing after 
64 trials. It establishes the three core e-prop components and contrasts 
with STDP as the e-prop adds task-specific error signal to local trace-based 
learning, enabling goal-directed rather than purely correlational weight updates.

### 02 — Precise Spike Timing
Attempts to train e-prop for millisecond-precision output timing (target: 
80ms). Documents two failed approaches (learning signal redesign, 
subthreshold delay neuron) before identifying the correct architectural 
solution: explicit synaptic transmission delay, and achieves 96% success rate 
with 0.30ms mean timing error after resolving a discrete-time trace 
sampling artifact. It is a rigorous debugging narrative demonstrating that 
learning signal design cannot compensate for architectural limitations.

### 03 — Multi-Neuron Hidden Layer
Scales e-prop to 5 simultaneously-trained hidden neurons. Documents four 
experimental attempts, including two uninformative results (task 
pre-solved by chance; one dead neuron) before identifying that membrane 
time constant only creates firing-time diversity under continuous 
integration, not instantaneous threshold crossing. Final architecture 
(bias-driven neurons with varying tau_mem) produces a clean, 
theoretically-predictable finding: e-prop assigns credit proportional to 
each neuron's temporal proximity to the evaluation point, directly 
following from eligibility trace decay mathematics. 

### 04 — Recurrent Connections
Adds recurrent connections between hidden neurons, the defining e-prop 
feature from Bellec et al. (2020). Documents extensive debugging of dense 
all-to-all recurrent connectivity, discovering sharp bistability between 
silence and runaway synchrony via a 49-condition systematic sweep, 
unresolved even with E/I balancing, and resolves this by switching to sparse 
chain connectivity, producing stable single-pass propagation. Demonstrates 
e-prop credit assignment through genuine recurrent dynamics — neurons 
firing closer to the evaluation point receive proportionally larger 
weight updates, extending notebook 03's finding to causally interdependent 
(not just parallel) architectures. 

### 05 — Pattern Classification
Trains two independent sparse-chain networks to drive a shared output 
neuron, achieving 100% classification accuracy (10/10 verification 
trials) discriminating between two input patterns. Investigates whether 
one chain's frozen weights indicated accidental non-learning (as in 
notebook 03) or genuine correct behavior — confirms the latter through 
direct testing. Completes the core e-prop implementation arc (01-05), 
demonstrating the algorithm can learn genuine input-dependent decisions, 
not just fixed-timing outputs.

### 06 — Robustness to Noisy Learning Signals
Tests e-prop's pattern classifier under corrupted learning signals 
(dropout and noise). Discovers that excess training trials (200) mask 
fragility entirely; reducing to 40 trials reveals sharp breakdown points 
for both corruption types. Critically, dropout and noise produce opposite 
failure mechanisms at identical 50% accuracy scores — dropout causes 
underlearning ("always silent"), noise causes overlearning via spurious 
signals ("always fires"). Demonstrates that accuracy alone is an 
insufficient diagnostic metric for neural network failure analysis.

### 07 — E-Prop vs STDP vs R-STDP: A Comparative Analysis
Directly compares three learning rules on identical architecture and task. 
Confirms predictions for STDP (chance-level, 52%) and e-prop (perfect, 
100%), but discovers R-STDP performs below chance (24%) due to a 
"bootstrap collapse" — naive symmetric reward treatment punishes 
untrained networks for not-yet-firing on the class that should fire, 
while rewarding accidental correct silence on the other class, creating 
a deterministic spiral toward exactly the wrong behavior. Demonstrates 
that poorly-designed reward signals can be actively worse than no task 
signal at all — a genuine and counterintuitive finding for reward-modulated 
neuromorphic learning system design.

### 08 — E-Prop Under Dopamine Dysregulation
Bridges Project Dopamine's adaptive threshold mechanism with the e-prop 
classifier, testing whether background reward schedule quality affects 
task learning. Documents three distinct debugging episodes (a kernel-state 
boolean logic bug, a corrupted function, and an unverified timing 
assumption) before reaching valid results. Finds mild dysregulation costs 
sensitivity (2.9x threshold) with zero accuracy impact, while harsh 
dysregulation costs both sensitivity (5.0x) AND accuracy, producing 
persistent oscillating instability rather than clean degradation. 
Confirms Project Dopamine's beneficial reward schedule protects sensitivity 
in a genuinely different context — an actively learning network, not just 
a passive reward-response neuron.

### 09 — E-Prop Coincidence Detection
Applies e-prop to the coincidence detection task, training a single shared synaptic weight from a binary success/failure signal (tau fixed at 10 ms) to fire on inputs 2 ms apart but stay silent on inputs 15 ms apart. Documents three distinct debugging episodes (an eligibility trace attached to the wrong object that froze learning entirely, a "learning curve" that was really a single update, and a trace sampled before the second input had arrived) before reaching valid results. Finds the weight converges into the analytically derived working window (~0.44–0.66) from both sides, using only potentiation from a too-weak start (0.2 → 0.4614) and only depression from a too-strong start (0.8 → 0.6592), validating both halves of the signed learning rule. Also finds e-prop halts the moment errors stop, parking the weight at the edge of the working range with little robustness margin, which motivates the upcoming noise and dropout mitigation notebook.

---

## Connection to Project Dopamine

This repository builds directly on the eligibility trace foundations 
established in the Project Dopamine arc (notebooks 10-12 of 
neuromorphic-experiments). The reward-modulated learning rules explored 
there connect naturally to e-prop's learning signal mechanism — e-prop 
can be seen as a generalization that replaces the simple global reward 
signal with a structured, task-specific error signal....

---

## Key Reference

Bellec, G., Scherr, F., Subramoney, A., Hajek, E., Salaj, D., Legenstein, R., 
& Maass, W. (2020). A solution to the learning dilemma for recurrent networks 
of spiking neurons. *Nature Communications*, 11, 3625.
https://doi.org/10.1038/s41467-020-17236-y

---

## Dependencies

brian2
numpy
matplotlib
scipy
jupyter

Install: `pip install brian2 numpy matplotlib scipy jupyter`
