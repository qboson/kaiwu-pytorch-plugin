---
title: '1.3 The Need for Noise: Escaping Spurious Minima'
slug: kpp-theoretical-foundations-stat-noise
sidebar_position: 2
hide: false
hide_child: false
---


# 1.3 The Need for Noise: Escaping Spurious Minima

> The Boltzmann distribution provides a probabilistic description of equilibrium, but it does not, by itself, explain *why* we must introduce stochasticity into neural dynamics. To appreciate the essential role of noise, we must first examine its absence: the deterministic Hopfield network and its notorious tendency to become trapped in **spurious minima**.

## The Hopfield Network: Deterministic Descent
A Hopfield network is a recurrent neural network with symmetric weights $w_{ij} = w_{ji}$ and no self-connections $w_{ii} = 0$. Its states are $x_i \in \{-1,+1\}$. In the deterministic sign update (Eq. {eq}`eq-sign-update`, Section 1.1), one unit $i$ is selected at each time step and its new state is determined by the sign of its total input:

$$x_i \leftarrow \text{sign}\left( \sum_{j \neq i} w_{ij} x_j + b_i \right)$$

This update rule has a crucial property: it never increases the energy of the network. To see this, consider the change in energy when unit $i$ flips from $x_i$ to $x_i'$:

$$\Delta E = E(\mathbf{x}') - E(\mathbf{x}) = -(x_i' - x_i)\left( \sum_{j \neq i} w_{ij} x_j + b_i \right)$$

If the sign of the input matches the new state, the energy decreases; if it matches the old state, the energy remains unchanged. The dynamics therefore implements a strict **gradient descent** on the energy landscape: the network state slides inexorably downhill toward the nearest local minimum, where it remains indefinitely.

## Memories as Energy Minima
The Hopfield network was originally proposed as a model of **associative memory**. By storing a set of patterns $\{\boldsymbol{\xi}^1, \boldsymbol{\xi}^2, \ldots, \boldsymbol{\xi}^P\}$ using the Hebbian learning rule (Eq. {eq}`eq-hebbian`, Section 1.1):

$$w_{ij} = \frac{1}{N} \sum_{\mu=1}^P \xi_i^\mu \xi_j^\mu$$

each stored pattern becomes a local minimum of the energy function. When presented with a corrupted or partial version of a memory as the initial state, the deterministic dynamics can flow downhill and restore the complete pattern, provided the cue falls within that pattern's **basin of attraction** and the cross-talk from other stored memories is small. Retrieval is therefore conditional, not guaranteed: a heavily corrupted cue or substantial interference may instead settle into a spurious state. This is **content-addressable memory**: retrieval is driven by similarity to the stored patterns rather than by an explicit address, with stability holding only under the stated conditions.

## The Curse of Spurious Minima
The Hebbian learning rule, however, is imperfect. The weight matrix $\mathbf{W}$ contains not only the intended contributions from the stored patterns but also unwanted **cross-talk** terms arising from overlaps between different memories. These cross-talk terms create additional local minima in the energy landscape—states that are stable under the deterministic dynamics but do not correspond to any stored pattern. Such states are called **spurious minima** (or *spurious memories*).

Spurious minima manifest in several forms:

- **Mixture states**: Linear combinations of an odd number of stored patterns (e.g., $ \text{sign}(\xi^1 + \xi^2 + \xi^3)$) often form stable attractors.
- **Spin-reversed states**: When the network has no external bias ($b_i = 0$), the global negation of every stored pattern (all spins flipped) is also an energy minimum. A non-zero bias breaks this symmetry, because the field term changes sign under the flip.
- **Random valleys**: Even random weight matrices produce numerous local minima purely due to quenched disorder.

As the number of stored patterns $P$ increases relative to the number of neurons $N$, the density of spurious minima grows catastrophically. Beyond a critical **storage capacity** of approximately $0.14 N$, the network undergoes a phase transition: the intended memories are no longer stable, and the landscape becomes dominated by spurious attractors. Retrieval fails entirely.

## The Limits of Deterministic Search
Deterministic downhill dynamics face a fundamental limitation: once the state enters the basin of attraction of a spurious minimum, it can never escape. The network is **trapped**, and the only remedy is external intervention—resetting the state and hoping for a better trajectory. This brittleness makes deterministic Hopfield networks unsuitable as generative models of complex data distributions, where the energy landscape is inherently rugged and multimodal.

The core problem is that the network lacks any mechanism for **exploration**. It always takes the greedy, myopic path downhill, never venturing uphill to discover potentially deeper valleys elsewhere. In optimization terms, deterministic descent is a **local** search method with no capacity for global exploration.

## Enter Noise: Stochastic Dynamics and Thermal Fluctuations
The Boltzmann machine resolves this impasse by introducing **thermal noise**. For binary states $x_i \in \{0,1\}$, the state is sampled stochastically (Eq. {eq}`eq-stoch-update`):

$$P(x_i = 1) = \sigma\left( \frac{\sum_j w_{ij} x_j + b_i}{T} \right)$$

where $\sigma(z) = 1/(1+\exp(-z))$ is the sigmoid function, and $T > 0$ is the **temperature** parameter.

For $\{-1,+1\}$ spins, the corresponding update uses $\sigma(2H_i/T)$ with the spin local field $H_i$, as explained in Section 1.1. Switching encodings also requires transforming the energy coefficients; see Section 1.2.

At finite temperature, the probability of transitioning to a state with *higher* energy is non-zero. Specifically, the ratio of probabilities for two states differing only in unit $i$ satisfies:

$$\frac{P(x_i = 1)}{P(x_i = 0)} = \exp\left( \frac{\Delta E_i}{T} \right)$$

where $\Delta E_i = E_{x_i=0} - E_{x_i=1}$ is the energy *decrease* when unit $i$ turns on. If $\Delta E_i$ is positive (turning on lowers energy), the probability ratio favors the on state. Crucially, even if $\Delta E_i$ is negative (turning on *increases* energy), the probability of turning on remains greater than zero. Thermal fluctuations occasionally push the system **uphill**.

This ability to climb energy barriers is precisely what enables escape from spurious minima. A network trapped in a shallow local minimum can, after a sequence of unfavorable thermal fluctuations, surmount the surrounding energy barrier and descend into a deeper, more favorable basin. The noise provides the **exploration** mechanism that deterministic dynamics lack.

## Noise as Thermal Equilibrium
The introduction of noise is not merely an algorithmic trick; it is a direct consequence of the **canonical ensemble** derived in Section [1.2 The Boltzmann Distribution and Equilibrium](kpp-theoretical-foundations-stat-boltzmann.md). When a system is in thermal contact with a heat reservoir at temperature $T$, the probability of occupying any microstate is given by the Boltzmann distribution. The stochastic update rule for a single neuron is precisely the conditional probability $P(x_i = 1 \mid \mathbf{x}_{-i})$ derived from the Boltzmann distribution:

$$
\begin{align*}
P(x_i = 1 \mid \mathbf{x}_{-i}) &= \frac{\exp(-E(x_i=1, \mathbf{x}_{-i})/T)}{\exp(-E(x_i=1, \mathbf{x}_{-i})/T) + \exp(-E(x_i=0, \mathbf{x}_{-i})/T)} \\
&= \sigma\left( \frac{\sum_j w_{ij} x_j + b_i}{T} \right)
\end{align*}
$$

Fix all units except $i$ and let $d>0$ be the energy gap between its two states. When $i$ is selected, the probability of moving from the lower to the higher energy is $p=1/(1+\exp(d/T))$. The reverse transition has probability $1-p$. Their ratio $p/(1-p)=\exp(-d/T)$ equals the ratio of the two Boltzmann weights, as required by detailed balance. For $d=T\ln 3$, the uphill and downhill probabilities are $1/4$ and $3/4$, giving a ratio of $1/3$.

## Simulated Annealing: From Exploration to Exploitation
Noise alone, however, is not a panacea. If the temperature remains high, the network never settles: it wanders endlessly across the energy landscape, sampling configurations roughly uniformly. To obtain a meaningful low-energy state, we must gradually reduce the temperature over time, a process known as **simulated annealing**.

The annealing schedule typically starts with a high temperature $T_{\text{high}}$, where the system easily escapes local minima and explores the global structure of the landscape. The temperature is then slowly lowered according to a cooling schedule, often geometric:

$$T_{k+1} = \alpha T_k, \quad 0 < \alpha < 1$$

At low temperatures, uphill moves become rare, and geometric cooling can leave the network trapped in a nonglobal minimum. Under the conditions in [Hajek (1988)](https://doi.org/10.1287/moor.13.2.311), a logarithmic schedule $T_k = c/\log(1+k)$ gives convergence in probability to the set of global minima when $c$ is at least the escape depth of the deepest nonglobal local minimum.

In practice, true global optimization is rarely achievable for large networks due to the exponential slowdown of mixing times at low temperatures (critical slowing down). Nonetheless, simulated annealing provides a powerful heuristic for finding deep, low-energy states that correspond to likely configurations under the model's learned distribution.

## The Dual Role of Noise in Learning
In the context of Boltzmann machine *learning*, noise serves a second, equally vital purpose. The learning algorithm relies on comparing two distinct phases of network operation:

- **Positive phase (clamped)**: Visible units are held fixed to a training example, and hidden units are allowed to fluctuate. Noise ensures the hidden units explore all configurations consistent with the visible data, providing an unbiased estimate of the *data-dependent* statistics.
- **Negative phase (free-running)**: The entire network runs freely without external input. Noise drives the system toward its equilibrium distribution, generating samples that reflect the model's current beliefs about the data.

Without stochasticity, the network would simply collapse to the nearest deterministic attractor in both phases, failing to capture the full distribution of hidden causes or to generate diverse samples. **Noise is not a bug to be eliminated, but an essential feature that enables the Boltzmann machine to represent and learn complex probability distributions.**

## Summary: From Deterministic Traps to Stochastic Freedom
The deterministic Hopfield network demonstrates that symmetric recurrent networks can store memories as energy minima, but its greedy descent dynamics render it brittle and prone to entrapment in spurious states. The Boltzmann machine inherits the energy-based architecture but replaces deterministic updates with **stochastic sampling governed by temperature**.

This single modification confers two transformative capabilities:

1. **Escape from local minima** during inference, enabling the network to find globally consistent interpretations of ambiguous inputs.
2. **Exploration of the full state space** during learning, providing the statistical samples required for gradient estimation in the presence of an intractable partition function.

The following sections will formalize the energy functions used in Boltzmann machines and introduce the specific architectures—most notably the Restricted Boltzmann Machine (RBM), that make stochastic sampling computationally tractable.
