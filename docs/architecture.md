# The agent's architecture

This document gives every equation of the agent and one step of its computation, exactly as the
code computes it. Training and acting compute the same function (Section 5): training feeds the
teacher's utterance where acting feeds the agent's own.

The values are those of the main configuration: the $9\times9$ field of view, with utterances,
16 working-memory latents, width 128. Section 1.4 lists what each variation changes, and
Section 10 says where each part is in the code.

1. [Overview](#1-overview)
2. [Notation and building blocks](#2-notation-and-building-blocks)
3. [The modules, in the order a step computes them](#3-the-modules-in-the-order-a-step-computes-them)
4. [One step, written out](#4-one-step-written-out)
5. [Training and acting](#5-training-and-acting)
6. [Losses](#6-losses)
7. [Initialisation](#7-initialisation)
8. [Optimiser](#8-optimiser)
9. [Parameter count](#9-parameter-count)
10. [Where each part is in the code](#10-where-each-part-is-in-the-code)

---

## 1. Overview

### 1.1 Inputs at a step

At step $t$ of a problem the agent receives two things.

**The field of view.** A square of $(2r+1)\times(2r+1)$ cells centred on the body, $r=4$ for the
$9\times9$ view, so $C = 81$ cells. The cells are numbered row by row from the top-left cell: the
cell in row $i$ and column $j$ (both counted from 0) is cell $k = i(2r+1) + j$. For each cell the
agent receives

- its character $c_{t,k}$: an ASCII code $0$–$127$, or $128$ for an empty cell (a cell outside
  the written area is empty);
- its offset from the body, $(\Delta x_k, \Delta y_k) = (j - r,\ r - i)$, with $x$ to the right
  and $y$ upwards; the offsets are the same at every step;
- its arm flag $a_{t,k}\in\{0,1\}$, which is 1 at exactly one cell, the arm's.

**The heard utterance** $u_t$ (with utterances only): the characters uttered at step $t-1$ (in
training, the teacher's; Section 5), at most $L_u = 14$ ASCII characters. When the agent acts, it
is empty at a problem's first step and after a silent step. It enters as $L_u$ tokens: its
characters, then the padding token PAD.

The agent receives nothing else: no absolute position, no step count, nothing outside the view,
and nothing that says who produced the heard utterance.

### 1.2 Outputs at a step

- An **action type**, one of MoveBody, MoveArm, Write, Erase, Submit and NoOp (indices 0 to 5,
  in this order).
- Its **argument**: for MoveBody one of the eight directions; for MoveArm one of the $C$ cells
  in view; for Write one of the 128 ASCII characters. Erase, Submit and NoOp take none.
- With utterances, an **utterance** $y_t$ of at most 14 characters, emitted one character at a
  time, possibly empty. The workspace gives it back as the next step's heard utterance,
  $u_{t+1}$. Utterances do not enter scoring.

### 1.3 Memories

| What the agent keeps | Contents | Between steps | At a new problem |
|---|---|---|---|
| Working memory $Z_t$ | $M = 16$ latent vectors, $M\times d$ | carried through a learned gate | set to the learned initial value $Z_0$ |
| Short-term memory | an ordered list of entries, each $4\times d$; the newest $S=16$ are read | carried | emptied |
| The last view | step $t-1$'s characters and arm flags | carried | cleared |

The working memory and the short-term memory are the agent's two memories. The last view is
kept only to decide whether the view has changed, which decides whether the view enters the
short-term memory (Section 3.3); it enters no other equation. The heard utterance is not kept by
the agent: the workspace returns it.

The parameters are fixed while the agent acts.

### 1.4 What the variations change

| Configuration | Change to the agent |
|---|---|
| Main configuration | none: $C=81$, $L_u = 14$, $M=16$ |
| $5\times5$ view | $r = 2$, $C = 25$ |
| $13\times13$ view | $r = 6$, $C = 169$ |
| 64 latents | $M = 64$ |
| No utterances | no heard utterance, no utterance entries, no text decoder, no utterance in the action module; NoOp does not exist and its score is $-\infty$ |
| Staged curriculum, burn-in, whole episodes | none: they change training only (Section 5.4) |

No parameter depends on $C$, so the three views have the same parameters.

---

## 2. Notation and building blocks

### 2.1 Symbols

| Symbol | Meaning | Value |
|---|---|---|
| $d$ | width, the size of every token vector | 128 |
| $h$ | attention heads | 4 |
| $s$ | head size, $d/h$ | 32 |
| $F$ | hidden size of the gated feed-forward layer, $8\lceil 8d/24\rceil$ | 344 |
| $c$ | convolution channels | 64 |
| $r$, $C$ | view radius, cells in view | 4, 81 |
| $L_u$ | utterance length in characters | 14 |
| $M$ | working-memory latents | 16 |
| $S$ | short-term-memory entries read | 16 |
| | short-term-memory queries | 2 |
| | vectors per short-term-memory entry | 4 |

A set of $n$ tokens is a matrix $X\in\mathbb{R}^{n\times d}$ with one token per row; $X_p$ is
row $p$. A linear map $W\in\mathbb{R}^{a\times b}$ maps a vector $x$ to $Wx$ and a matrix $X$ row
by row to $XW^\top$. **No linear map has a bias unless this document gives it one.** Every
symbol names its own parameters: the $W_Q$ of one attention and the $W_Q$ of another are
different matrices, and so are any two normalisations. Parameters are shared only where this
document says so. Indices count from 0.

$\sigma(z) = 1/(1+e^{-z})$; $\mathrm{SiLU}(z) = z\,\sigma(z)$;
$\mathrm{GELU}(z) = z\,\Phi(z)$ with $\Phi$ the standard normal distribution function (the exact
form, not the $\tanh$ approximation); $\mathrm{softplus}(z) = \ln(1+e^z)$;
$\mathrm{CE}(\ell, y) = \ln\sum_k e^{\ell_k} - \ell_y$ for scores $\ell$ and a target class $y$.

### 2.2 The character table

One learned table $\mathbf{E}\in\mathbb{R}^{256\times d}$ embeds the cells' characters, the heard
and uttered characters, and the text decoder's inputs; $e(\tau)$ is its row $\tau$. So a 7 in a
cell and a 7 in an utterance start as the same vector. The rows the agent reads are

| Token | Row |
|---|---|
| ASCII characters | 0–127 |
| empty cell | 128 |
| PAD, the padding of an utterance | 129 |
| BOS, the text decoder's first input | 132 |
| EOS, the end of an utterance | 133 |

The other rows are never read (Section 9). No output layer shares the table.

### 2.3 Root-mean-square normalisation

For a token $x\in\mathbb{R}^d$,

$$
N(x) = g\odot\frac{x}{\sqrt{\frac1d\sum_{i=1}^{d}x_i^2+\epsilon}},\qquad \epsilon=10^{-6},
$$

with a learned gain $g\in\mathbb{R}^d$; it applies to each token of a set on its own.

### 2.4 Multi-head attention

Queries $X\in\mathbb{R}^{n\times d}$ attend to a context $Y\in\mathbb{R}^{m\times d}$, where an
allowed set $A\subseteq\{0,\dots,n-1\}\times\{0,\dots,m-1\}$ says which query may attend to which
key; every query has at least one allowed key, and without a stated $A$ every pair is allowed.

$$
Q = XW_Q^\top,\qquad K = YW_K^\top,\qquad V = YW_V^\top,\qquad W_Q, W_K, W_V\in\mathbb{R}^{d\times d}.
$$

Head $i\in\{0,\dots,h-1\}$ takes columns $is$ to $(i+1)s-1$ of each, giving
$Q^{(i)}\in\mathbb{R}^{n\times s}$ and $K^{(i)}, V^{(i)}\in\mathbb{R}^{m\times s}$. Then

$$
\lambda^{(i)}_{pq} = \frac{Q^{(i)}_p\cdot K^{(i)}_q}{\sqrt{s}},\qquad
\alpha^{(i)}_{pq} = \frac{[(p,q)\in A]\;e^{\lambda^{(i)}_{pq}}}{\sum_{q'}[(p,q')\in A]\;e^{\lambda^{(i)}_{pq'}}},
$$

$$
\mathrm{MHA}(X, Y; A) = \big[\alpha^{(0)}V^{(0)},\ \alpha^{(1)}V^{(1)},\ \dots,\ \alpha^{(h-1)}V^{(h-1)}\big]\,W_O^\top,\qquad W_O\in\mathbb{R}^{d\times d},
$$

the heads' outputs placed side by side in head order. A key outside $A$ gets weight exactly
zero (its score is $-\infty$). Where rotary positions are used, $Q^{(i)}_p$ and $K^{(i)}_q$ are
replaced by $\mathrm{Rot}(Q^{(i)}_p, p)$ and $\mathrm{Rot}(K^{(i)}_q, q)$ before the scores; the
values are not rotated.

### 2.5 Rotary position encoding

For a head vector $v\in\mathbb{R}^{s}$ at position $p$, with halves $v' = (v_0,\dots,v_{s/2-1})$
and $v'' = (v_{s/2},\dots,v_{s-1})$ and frequencies

$$
\theta_k = 10000^{-k/(s/2)} = 10000^{-k/16},\qquad k = 0,\dots,s/2-1,
$$

$$
\mathrm{Rot}(v, p) = \big(\,v'\odot\cos(p\theta) - v''\odot\sin(p\theta)\ ;\ \ v'\odot\sin(p\theta) + v''\odot\cos(p\theta)\,\big).
$$

Rotary positions are used in two places only: the text encoder's block and the text decoder's
self-attention. Nothing else in the agent has positions.

### 2.6 Gated feed-forward layer

$$
\mathrm{FFN}(x) = W_3\big(\mathrm{SiLU}(W_1x)\odot W_2x\big),\qquad
W_1, W_2\in\mathbb{R}^{F\times d},\ W_3\in\mathbb{R}^{d\times F},\ F = 344.
$$

### 2.7 Transformer block

A pre-norm block with residuals, no dropout and no normalisation at its output:

$$
X' = X + \mathrm{MHA}\big(N_1(X), N_1(X); A\big),\qquad
\mathrm{Block}(X) = X' + \mathrm{FFN}\big(N_2(X')\big).
$$

Queries, keys and values all come from the same normalised tokens. Each use below states its
positions and its allowed set.

### 2.8 Transformer decoder block

A block reading a memory $Z$ as well:

$$
\begin{aligned}
X' &= X + \mathrm{MHA}_{\mathrm{self}}\big(N_1(X), N_1(X); A_{\mathrm{causal}}\big)\quad\text{with rotary positions } 0,\dots,n-1,\\
X'' &= X' + \mathrm{MHA}_{\mathrm{cross}}\big(N_2(X'), N_3(Z)\big),\\
\mathrm{DecBlock}(X; Z) &= X'' + \mathrm{FFN}\big(N_4(X'')\big),
\end{aligned}
$$

where $A_{\mathrm{causal}} = \{(p,q): q\le p\}$. The cross-attention has no positions and reads
every row of $Z$.

### 2.9 Pooling by learned queries

$n$ learned query vectors $P\in\mathbb{R}^{n\times d}$ read a set of tokens $Y$ and return $n$
tokens:

$$
\mathrm{Pool}(Y; A) = P + \mathrm{MHA}\big(P, N(Y); A\big).
$$

The queries are not normalised; there is no feed-forward layer and no position.

### 2.10 Source vectors

Five learned vectors mark where a token came from: $\psi_{\mathrm{view}}$,
$\psi_{\mathrm{heard}}$, $\psi_{\mathrm{stm}}$, $\psi_{\mathrm{null}}$ and
$\psi_{\mathrm{own}}$, each in $\mathbb{R}^d$. They are five rows of a table of ten; the other
five are never read (Section 9). Adding a source vector to a set of tokens adds it to every row:
$X + \psi$ has rows $X_p + \psi$.

---

## 3. The modules, in the order a step computes them

### 3.1 Grid encoder

Each cell enters as its character's embedding, its arm flag and its offset from the body,
$d + 3 = 131$ input channels on the $(2r+1)\times(2r+1)$ grid:

$$
G^{(0)}_t[:, i, j] = \big(\,50\,e(c_{t,k})\ ;\ a_{t,k}\ ;\ \Delta x_k\ ;\ \Delta y_k\,\big),\qquad k = i(2r+1)+j.
$$

The factor $50 = 1/0.02$ brings the character embedding, drawn with standard deviation 0.02, to
unit scale; the arm flag and the offsets enter unscaled, the offsets as the integers $-r$ to $r$.

Three $3\times3$ convolutions, each followed by GELU, with stride 1 and zero padding of one cell,
so the grid keeps its size and there is no pooling:

$$
G^{(l)}_t[o, i, j] = \mathrm{GELU}\Big(b^{(l)}_o + \sum_{c'}\ \sum_{u=-1}^{1}\ \sum_{v=-1}^{1}
\mathcal{K}^{(l)}[o, c', u+1, v+1]\ G^{(l-1)}_t[c', i+u, j+v]\Big),\qquad l = 1, 2, 3,
$$

where $G^{(l-1)}_t[\cdot, i+u, j+v] = 0$ outside the grid (zeros, not the empty cell's
embedding), $\mathcal{K}^{(1)}\in\mathbb{R}^{64\times131\times3\times3}$,
$\mathcal{K}^{(2)},\mathcal{K}^{(3)}\in\mathbb{R}^{64\times64\times3\times3}$ and
$b^{(l)}\in\mathbb{R}^{64}$. Each cell's 64 features are then mapped to one token:

$$
V_{t,k} = W_{\mathrm{grid}}\,G^{(3)}_t[:, i, j],\qquad W_{\mathrm{grid}}\in\mathbb{R}^{d\times64},
$$

giving the encoded view $V_t\in\mathbb{R}^{C\times d}$, one token per cell in the cells' order. A
cell's place reaches its token only through the offset channels and the convolutions'
neighbourhoods; no position encoding is added later.

### 3.2 Text encoder

The text encoder reads $L_u = 14$ tokens $w_0,\dots,w_{13}$: an utterance's characters, then
PAD. Let $\rho_p = [w_p\neq\mathrm{PAD}]$ mark the real characters and let
$\kappa_q = \rho_q \lor [q = 0]$ mark the keys any position may attend to. One transformer block
with rotary positions $0,\dots,13$:

$$
\mathrm{TextEnc}(w) = \mathrm{Block}_{\mathrm{text}}\Big(\big[e(w_0); \dots; e(w_{13})\big];\ A = \{(p,q): \kappa_q\}\Big)\in\mathbb{R}^{14\times d}.
$$

Since an utterance has no PAD before its last character, each real character attends to the
real characters alone. Position 0 is always allowed so that an empty utterance still gives
finite values; those values are never used, because every later step masks the PAD positions
and an empty utterance adds no entry.

The same encoder, with the same parameters, encodes two things at each step: the heard
utterance,

$$
H_t = \mathrm{TextEnc}(u_t),\qquad \rho_t\ \text{its real positions},
$$

and the agent's own utterance for the action module (Section 3.6).

### 3.3 Short-term memory

**Entries.** An entry is four vectors, $4\times d$. The view and the heard utterance are each
pooled to an entry by four learned queries for their kind, and marked with their source:

$$
\hat V_t = \mathrm{Pool}^{\mathrm{view}}_{\mathrm{entry}}(V_t) + \psi_{\mathrm{view}},\qquad
\hat H_t = \mathrm{Pool}^{\mathrm{utt}}_{\mathrm{entry}}\big(H_t;\ A=\{(p,q):\kappa_q\}\big) + \psi_{\mathrm{heard}}.
$$

The two poolings share their normalisation and their $W_Q, W_K, W_V, W_O$, and differ only in
their query sets, $P^{\mathrm{view}}, P^{\mathrm{utt}}\in\mathbb{R}^{4\times d}$. The view's
pooling reads all $C$ cells.

**When an entry is added.** At step $t$, after the entries of earlier steps of the problem, and
in this order:

1. the view entry $\hat V_t$, if step $t$ is the problem's first step, or if any cell's
   character or any arm flag differs from step $t-1$'s;
2. the utterance entry $\hat H_t$, if $u_t$ is not empty.

So a step adds 0, 1 or 2 entries. A body move whose new view shows the same characters, with the
arm in the same place in it, adds no view entry.

**Which entries are read, and their ages.** Let $m_0,\dots,m_{n-1}$ be the problem's entries
after this step's, oldest first. The newest $S = 16$ are visible. Entry $j$'s age is the number
of entries added after it,

$$
\mathrm{age}_j = n - 1 - j,
$$

0 for the newest. An entry that has left the newest 16 is never read again, and the agent
discards it.

**The read.** Two queries are computed from the working memory as carried into this step,
$Z^-_t$ (Section 3.4):

$$
Q^{\mathrm{stm}}_t = \mathrm{Pool}_{\mathrm{stm}}(Z^-_t)\in\mathbb{R}^{2\times d},
$$

a pooling with its own two learned queries $P_{\mathrm{stm}}\in\mathbb{R}^{2\times d}$ that reads
all $M$ latents. Each query $q\in\{0,1\}$ scores each visible entry $j$ by its mean vector, less
a penalty that grows with age, and scores a learned blank key $k_\varnothing\in\mathbb{R}^d$:

$$
\bar m_j = \tfrac14\sum_{i=0}^{3} m_{j,i},\qquad
\lambda_{qj} = \frac{Q^{\mathrm{stm}}_{t,q}\cdot W_{\mathrm{stm}}\bar m_j}{\sqrt{d}} - \mathrm{softplus}(\gamma_q)\,\mathrm{age}_j,\qquad
\lambda_{q\varnothing} = \frac{Q^{\mathrm{stm}}_{t,q}\cdot k_\varnothing}{\sqrt{d}},
$$

with $W_{\mathrm{stm}}\in\mathbb{R}^{d\times d}$ and one learned rate $\gamma_q$ per query. The
weights are a softmax over the visible entries and the blank,

$$
\beta_{qj} = \frac{e^{\lambda_{qj}}}{e^{\lambda_{q\varnothing}} + \sum_{j'\ \mathrm{visible}} e^{\lambda_{qj'}}},
$$

and the read is the weighted sum of the entries themselves, the blank adding nothing:

$$
R_{t,q} = \sum_{j\ \mathrm{visible}}\beta_{qj}\,m_j\in\mathbb{R}^{4\times d},\qquad
R_t = \begin{bmatrix}R_{t,0}\\ R_{t,1}\end{bmatrix}\in\mathbb{R}^{8\times d}.
$$

This read has one head of full width (scaled by $\sqrt{d}$, not $\sqrt{s}$), no normalisation and
no value map. The entries keep the source vectors they were made with, and weight on the blank
shrinks the read towards zero. The read includes the entries this step added.

### 3.4 Working memory

**The gate.** At a problem's first step the working memory starts at its learned initial value;
at every later step a learned gate returns part of each latent towards that value:

$$
Z^-_t =
\begin{cases}
Z_0, & t \text{ the problem's first step},\\[2pt]
\Gamma_t\odot Z_{t-1} + (1-\Gamma_t)\odot Z_0,\quad \Gamma_t = \sigma\big(Z_{t-1}W_g^\top + \mathbf{1}b_g^\top\big), & \text{otherwise},
\end{cases}
$$

with $Z_0\in\mathbb{R}^{M\times d}$, $W_g\in\mathbb{R}^{d\times d}$ and a bias
$b_g\in\mathbb{R}^d$; the gate is computed for each latent and each component.

**The read.** One cross-attention reads four buffers, joined in this order:

| Buffer | Tokens | Rows | Allowed keys |
|---|---|---|---|
| view | $V_t + \psi_{\mathrm{view}}$ | $C = 81$ | all |
| heard | $H_t + \psi_{\mathrm{heard}}$ | $L_u = 14$ | the real characters, $\rho_t$ |
| short-term memory | $R_t + \psi_{\mathrm{stm}}$ | $8$ | all |
| null | $z_\varnothing + \psi_{\mathrm{null}}$ | $1$ | all |

so $X_t\in\mathbb{R}^{104\times d}$, where $z_\varnothing\in\mathbb{R}^d$ is a learned null
vector. Let $\mathrm{buf}(q)$ be the buffer of row $q$, and $\omega_{\mathrm{view}},
\omega_{\mathrm{heard}}, \omega_{\mathrm{stm}}, \omega_{\mathrm{null}}$ four learned scalars, one
per buffer, added to every score of that buffer's tokens in every head:

$$
Q = N_z(Z^-_t)\,W_Q^\top,\qquad K = N_x(X_t)\,W_K^\top,\qquad V = N_x(X_t)\,W_V^\top,
$$

$$
\lambda^{(i)}_{pq} = \frac{Q^{(i)}_p\cdot K^{(i)}_q}{\sqrt{s}} + \omega_{\mathrm{buf}(q)},
$$

and then the weights, head outputs and $W_O$ as in Section 2.4, with the allowed keys of the
table. A buffer scalar shifts the scores of all its buffer's tokens together, so the read can
learn to offset the view's larger number of tokens; the null token gives the read a place to put
weight on nothing in particular. Then

$$
Z^+_t = Z^-_t + \mathrm{MHA}_{\mathrm{read}},\qquad
Z_t = \mathrm{Block}_{\mathrm{wm}}(Z^+_t),
$$

one transformer block over the $M$ latents, every latent attending to every latent, with no
positions. $Z_t$ is what the text decoder and the action module read, and what is carried to
the next step.

### 3.5 Text decoder

Two decoder blocks read $Z_t$ and emit the utterance one character at a time. The inputs are the
start token and then each character already emitted:

$$
X^{(0)}_0 = e(\mathrm{BOS}),\qquad X^{(0)}_j = e(y_{t,j-1})\quad (j\ge1),
$$

$$
X^{(1)} = \mathrm{DecBlock}_1(X^{(0)}; Z_t),\qquad X^{(2)} = \mathrm{DecBlock}_2(X^{(1)}; Z_t),\qquad
\ell_{t,j} = W_{\mathrm{char}}\,N_{\mathrm{dec}}\big(X^{(2)}_j\big) + b_{\mathrm{char}}\in\mathbb{R}^{129},
$$

with $W_{\mathrm{char}}\in\mathbb{R}^{129\times d}$ and a bias. Class $k<128$ is the ASCII
character $k$; class 128 is the end of the utterance.

**Choosing the characters.** At $j = 0, 1, \dots$ the decoder takes the most probable class,
$\arg\max_k\ell_{t,j,k}$ (the lowest index on a tie). Class 128 ends the utterance, and the token
fed back for it is EOS. After 14 characters the utterance ends whatever the scores. The
utterance $y_t$ is the characters before the end: possibly none, at most 14.

Because the self-attention is causal, $\ell_{t,j}$ depends only on the inputs at positions $0$
to $j$; so the scores for a given prefix are the same whether the positions are computed one at a
time, as when acting, or all at once, as in training.

### 3.6 Action module

**The utterance it reads.** The step's own utterance is laid out as 14 tokens $w'$, its
characters then PAD, and encoded by the text encoder of Section 3.2 (the same parameters) with
its own source vector:

$$
U_t = \mathrm{TextEnc}(w') + \psi_{\mathrm{own}},\qquad \rho'_p = [w'_p\neq\mathrm{PAD}].
$$

**Cross-attention, then blocks.** Each cell in view attends to the working memory and the
utterance together, $K_t = [Z_t; U_t]\in\mathbb{R}^{(M+14)\times d}$, every latent allowed and
the utterance's real characters allowed:

$$
Y^{(0)} = V_t + \mathrm{MHA}_{\mathrm{act}}\big(N_v(V_t),\ N_k(K_t);\ A\big),\qquad
A = \{(p, q): q < M\}\cup\{(p, M + q'): \rho'_{q'}\}.
$$

Then two transformer blocks over the $C$ cells, every cell attending to every cell, with no
positions, and a normalisation of each cell:

$$
Y^{(2)} = \mathrm{Block}_{\mathrm{act},2}\big(\mathrm{Block}_{\mathrm{act},1}(Y^{(0)})\big),\qquad
\tilde Y = N_{\mathrm{act}}(Y^{(2)}),\qquad
\bar y = \frac1C\sum_{k=0}^{C-1}\tilde Y_k .
$$

**Heads.** Linear heads on the mean $\bar y$ give the type, the direction and the character; a
pointer scores each cell for MoveArm:

$$
\begin{aligned}
\ell^{\mathrm{type}} &= W_{\mathrm{type}}\,\bar y + b_{\mathrm{type}}\in\mathbb{R}^{6},\\
\ell^{\mathrm{dir}} &= W_{\mathrm{dir}}\,\bar y + b_{\mathrm{dir}}\in\mathbb{R}^{8},\\
\ell^{\mathrm{write}} &= W_{\mathrm{write}}\,\bar y + b_{\mathrm{write}}\in\mathbb{R}^{128},\\
\ell^{\mathrm{arm}}_k &= \frac{(W_{\mathrm{aq}}\bar y)\cdot(W_{\mathrm{ak}}\tilde Y_k)}{\sqrt{d}},\qquad k = 0,\dots,C-1,
\end{aligned}
$$

with $W_{\mathrm{aq}}, W_{\mathrm{ak}}\in\mathbb{R}^{d\times d}$ and no bias in the pointer.

**The mask.** A type that the workspace does not have scores $-\infty$: NoOp without utterances.
No other type is ever masked in the paper's configurations, and nothing caps the number of NoOp
steps (they count towards the step limit).

**Choosing the action.** The type is the one with the highest masked score; then its argument is
the highest-scoring class of that type's head (the lowest index on a tie, in both):
$\ell^{\mathrm{dir}}$ for MoveBody, $\ell^{\mathrm{arm}}$ for MoveArm and $\ell^{\mathrm{write}}$
for Write. The heads of the other types are computed but not read. The arguments mean:

- direction $e = 0,\dots,7$: N, NE, E, SE, S, SW, W, NW, the moves
  $(\Delta x,\Delta y) = (0,1), (1,1), (1,0), (1,-1), (0,-1), (-1,-1), (-1,0), (-1,1)$;
- cell $k$: the offset $\big(k \bmod (2r+1) - r,\ \ r - \lfloor k/(2r+1)\rfloor\big)$ from the
  body;
- character $k$: the ASCII character $k$.

The action module reads the view tokens $V_t$ and the latents $Z_t$ without source vectors. It
does not read the short-term memory or the heard utterance: they reach it only through $Z_t$.
Without utterances, $K_t = Z_t$ and every latent is allowed.

---

## 4. One step, written out

The state before step $t$ is $Z_{t-1}$, the problem's visible entries (at most 16) and the last
view; at a problem's first step there is none of these.

1. **Lay out the observation**: the characters $c_t$ and arm flags $a_t$ on the
   $(2r+1)\times(2r+1)$ grid, the fixed offsets, and the heard utterance $u_t$ as 14 tokens.
2. **Encode the view**: $V_t\in\mathbb{R}^{C\times d}$ (3.1).
3. **Encode the heard utterance**: $H_t\in\mathbb{R}^{14\times d}$ and its real positions
   $\rho_t$ (3.2).
4. **Pool the entries**: $\hat V_t$ and $\hat H_t$, each $4\times d$ (3.3).
5. **Add the entries**: $\hat V_t$ at the problem's first step or if the view changed, then
   $\hat H_t$ if $u_t$ is not empty; find the 16 newest and their ages (3.3).
6. **Gate the working memory**: $Z^-_t = Z_0$ at the problem's first step, the gated value
   otherwise (3.4).
7. **Read the short-term memory**: queries $Q^{\mathrm{stm}}_t$ from $Z^-_t$, read
   $R_t\in\mathbb{R}^{8\times d}$ (3.3).
8. **Update the working memory**: read the view, heard, short-term-memory and null buffers,
   $Z^+_t = Z^-_t + \mathrm{MHA}_{\mathrm{read}}$; then $Z_t = \mathrm{Block}_{\mathrm{wm}}(Z^+_t)$
   (3.4).
9. **Utter**: decode $y_t$ from $Z_t$, character by character, each the most probable (3.5).
10. **Encode the utterance**: $U_t = \mathrm{TextEnc}(y_t) + \psi_{\mathrm{own}}$ (3.6).
11. **Act**: the cells attend to $[Z_t; U_t]$, two blocks, the heads; mask; choose the type,
    then its argument (3.6).
12. **Emit and keep**: the action goes to the workspace with $y_t$ as its utterance. The agent
    keeps $Z_t$, its visible entries and the view $(c_t, a_t)$. The workspace returns $y_t$ as
    $u_{t+1}$.

Without utterances, steps 3, 9 and 10 are left out, step 5 adds only view entries, step 8 reads
the view, short-term-memory and null buffers ($C + 9$ rows), and step 11's cells attend to $Z_t$
alone.

What each part reads and produces:

| Part | Reads | Produces |
|---|---|---|
| Grid encoder | $c_t$, $a_t$, the offsets | $V_t$ |
| Text encoder | $u_t$ | $H_t$, $\rho_t$ |
| Entry pooling | $V_t$; $H_t$ | $\hat V_t$; $\hat H_t$ |
| Gate | $Z_{t-1}$, $Z_0$ | $Z^-_t$ |
| Short-term-memory read | $Z^-_t$, the visible entries and their ages | $R_t$ |
| Working-memory read and block | $Z^-_t$; $V_t$, $H_t$, $R_t$, the null vector | $Z_t$ |
| Text decoder | $Z_t$ | $y_t$ |
| Text encoder, again | $y_t$ | $U_t$ |
| Action module | $V_t$, $Z_t$, $U_t$ | type and argument |

The agent can act on several problems at once; each has its own memories, and no problem's
computation reads another's.

---

## 5. Training and acting

### 5.1 The same function

Training computes steps 1 to 11 of Section 4 at every step of a window of a demonstration, with
two substitutions:

- the text decoder's inputs are the **teacher's utterance** for the step (its characters, then
  EOS), so every position's scores are computed in one pass, and no character is chosen;
- the action module encodes the **teacher's utterance** for the step as $U_t$.

The heard utterance $u_t$ at each step is what that step of the demonstration heard: the
teacher's utterance at the step before. No choice is made in training; the scores go to the
losses (Section 6).

Only steps 5 to 8 depend on earlier steps, through $Z_{t-1}$, the entries and the last view.
Training computes steps 1 to 4, 9 to 11 and the keys and values of the read's buffers for every
step of a batch at once, since each depends on its own step alone, and runs steps 5 to 8 one step
at a time, in order. With the decoder's causal self-attention (Section 3.5), this gives, for the
same observations, heard utterances and utterance, the same $Z_t$ and the same scores as acting,
up to floating-point rounding. The model's `teacher_forced_step` runs acting's path with the
teacher's utterance in place of the decoder's choices, so that the two can be compared step by
step: over the 154 steps of the teacher's demonstration of $47\times26$, with randomly perturbed
parameters, every score agrees with training's to within $10^{-5}$.

The agent has no dropout and no batch statistics, so nothing changes between training and
testing except the utterance it reads and the choices it makes. Every computation is in 32-bit
floating point, with TF32 arithmetic switched off on GPUs.

### 5.2 What differs

| | Training | Acting alone |
|---|---|---|
| Decoder inputs and the action module's $U_t$ | the teacher's utterance for the step | the agent's own, chosen character by character |
| Heard utterance $u_t$ | the teacher's utterance at the step before | the agent's own utterance at the step before |
| Observations | the teacher's demonstration | those that follow from the agent's own actions |
| Memory starts empty | at the first step of every window, which can be any step of a demonstration | only at the problem's first step |
| Steps run from empty memory | at most 40 (main configuration) | until Submit or the step limit |
| Choices | none: every score goes to the losses | the type, its argument and each character, each the most probable |

The first step of a window is computed as a problem's first step: the working memory starts at
$Z_0$ without the gate, the short-term memory is empty, and the view entry is added. A window
that starts after a demonstration's first step still hears the teacher's utterance from the step
before it, so its first step can add an utterance entry too. When the agent is tested, on the
validation set during training and on the in-range and longer-length test sets after it, it acts
alone with fixed parameters, from empty memory at each problem's first step.

### 5.3 Windows and batches

In the main configuration:

- Each demonstration is cut into windows: the first ends at a step drawn uniformly from 1 to 40
  (one draw per problem, from the run's window-offsets seed), each later window holds the next 40
  steps, and the last holds what remains. Every step is in exactly one window, and every window
  has 1 to 40 steps.
- Problems are drawn in blocks of 1,000. A block's windows are shuffled together (from the run's
  batch-order seed), every 64 windows form one batch and one update, and the windows left over,
  fewer than 64, join the next block's.
- A batch's windows are padded to the longest with absent steps (empty cells, no arm flag, empty
  utterances), placed after each window's real steps; they come after every real step of their
  window, so they cannot change it, and the losses leave them out.
- Each window is backpropagated whole: the gradient of every step's loss reaches, through
  $Z_t$ and the entries, every module at every earlier step of the window.

[training.md](training.md) gives the cut, the shuffle and the carry of left-over windows in full.

### 5.4 The variations that change training

- **Burn-in.** Each window is preceded by up to 40 earlier steps of its demonstration, computed
  from empty memory at the first of them, with no targets. They carry gradient: the whole
  sequence, up to 80 steps, is backpropagated, so every loss reaches back to the first burn-in
  step.
- **Whole episodes.** Each demonstration is one sequence, and each update uses the
  demonstrations of the next 32 problems in draw order. The memories' values carry through the
  whole demonstration, but the gradient is cut: the demonstration is split into segments of 40
  steps, the state entering a segment is detached, and the gradient of segment $k$'s losses is
  carried back through segment $k$ and segment $k-1$ and no further. A step's loss therefore
  reaches back between 40 and 79 steps (or to the demonstration's first step, if nearer).
- **Staged curriculum.** The same agent and windows; it changes which problems are drawn.

The same segment rule applies to every sequence, but a window of at most 40 steps is one segment,
and a burn-in sequence of at most 80 is two, so in both every loss reaches the sequence's first
step.

---

## 6. Losses

A batch holds $B$ windows of $T$ steps. Let $\mathrm{m}_{b,t} = 1$ for a real, supervised step
and 0 otherwise: absent (padding) steps and burn-in steps are not supervised; in the main
configuration every real step is. At step $(b,t)$ the teacher gives an action type $\tau$, an
argument $\xi$ for the types that take one, and the utterance target $z_0,\dots,z_{14}$: the
characters of the teacher's utterance, then EOS, then PAD; a silent step's target is EOS alone.

**Action.** The type is scored with the masked type scores, except that the target type keeps
its unmasked score (in the paper's configurations no target type is ever masked); the argument
is scored by the head of the target type alone:

$$
\mathcal{L}^{\mathrm{act}}_{b,t} = \mathrm{CE}\big(\ell^{\mathrm{type}}_{b,t},\ \tau_{b,t}\big)
+ \big[\tau_{b,t}\in\{\text{MoveBody},\text{MoveArm},\text{Write}\}\big]\ \mathrm{CE}\big(\ell^{\mathrm{head}(\tau_{b,t})}_{b,t},\ \xi_{b,t}\big),
$$

$$
\mathcal{L}_{\mathrm{BC}} = \frac{\sum_{b,t}\mathrm{m}_{b,t}\,\mathcal{L}^{\mathrm{act}}_{b,t}}{\sum_{b,t}\mathrm{m}_{b,t}}.
$$

**Utterance.** Every target up to and including EOS is scored by the decoder's scores at its
position (the position fed the target before it, or BOS for the first). The class of an ASCII
character is its code, and the class of EOS is 128:

$$
\mathcal{L}_{\mathrm{TC}} = \frac{\sum_{b,t,j}\mathrm{m}_{b,t}\,[z_{b,t,j}\neq\mathrm{PAD}]\ \mathrm{CE}\big(\ell_{b,t,j},\ \mathrm{class}(z_{b,t,j})\big)}{\sum_{b,t,j}\mathrm{m}_{b,t}\,[z_{b,t,j}\neq\mathrm{PAD}]}.
$$

**Total.**

$$
\mathcal{L} = \mathcal{L}_{\mathrm{BC}} + \lambda\,\mathcal{L}_{\mathrm{TC}},\qquad \lambda = 1.
$$

Both averages run over the whole batch at once: $\mathcal{L}_{\mathrm{BC}}$ is a mean over its
supervised steps, and $\mathcal{L}_{\mathrm{TC}}$ a mean over their character targets, so a step
with a longer utterance contributes more targets, and a silent step contributes one (EOS).
Without utterances, $\mathcal{L} = \mathcal{L}_{\mathrm{BC}}$. What the losses leave out:
padding and burn-in steps; PAD positions of the utterance target; the argument of Erase,
Submit and NoOp; and every argument head but the target type's. Every step has weight 1. The
losses are computed in 32-bit floating point.

---

## 7. Initialisation

All parameters are drawn from one generator seeded by the run's initialisation seed. The
learned vectors ($Z_0$, the null vector and the poolings' query sets) are drawn as the agent is
built; then every linear map and table is drawn, then the convolution kernels, and last the
poolings' value and output maps are drawn again at their own scale. The order of these draws
fixes each run's initial parameters. The initial values:

| Parameters | Initial value |
|---|---|
| every linear map's matrix (attention maps, feed-forward maps, the gate $W_g$, $W_{\mathrm{grid}}$, $W_{\mathrm{stm}}$, the heads, the pointer's $W_{\mathrm{aq}}, W_{\mathrm{ak}}$) | normal, mean 0, standard deviation 0.02 |
| the character table $\mathbf{E}$ and the source vectors | normal, standard deviation 0.02 |
| every bias of a linear map ($b_g$, $b_{\mathrm{char}}$, $b_{\mathrm{type}}$, $b_{\mathrm{dir}}$, $b_{\mathrm{write}}$) | 0 |
| the convolution kernels $\mathcal{K}^{(l)}$ | normal, standard deviation 0.02 |
| the convolution biases $b^{(l)}$ | 0 |
| $W_V$ and $W_O$ of the two poolings ($\mathrm{Pool}_{\mathrm{entry}}$, $\mathrm{Pool}_{\mathrm{stm}}$) | normal, standard deviation $1/\sqrt{d}\approx0.0884$ |
| the poolings' query sets $P^{\mathrm{view}}, P^{\mathrm{utt}}, P_{\mathrm{stm}}$ | normal, standard deviation 0.02 |
| $Z_0$ and the null vector $z_\varnothing$ | normal, standard deviation 0.02 |
| the blank key $k_\varnothing$ | 0 |
| the recency rates $\gamma_q$ | 0, so $\mathrm{softplus}(\gamma_q) = \ln 2\approx0.693$ |
| the buffer scalars $\omega$ | 0 |
| every normalisation gain $g$ | 1 |

Two choices keep the signals at a usable scale from the start. The grid encoder's input
multiplies the character embedding by $50 = 1/0.02$ (Section 3.1), so the convolutions see the
characters at unit scale. The poolings' value and output maps start at standard deviation
$1/\sqrt{d}$, so a pooled entry and the short-term-memory queries are not near zero at the start.

---

## 8. Optimiser

**AdamW** with $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, in two groups:

- **weight decay 0.1** on the matrices of every linear map, the convolution kernels, and the
  character table $\mathbf{E}$ (1,869,376 parameters);
- **no weight decay** on everything else: biases, normalisation gains, $Z_0$, the null vector,
  the poolings' query sets, the blank key, the recency rates, the buffer scalars and the source
  vectors (8,533 parameters).

**Learning rate.** A linear rise over the first 50 updates, then constant. Update
$n = 1, 2, \dots$ uses

$$
\eta_n = \eta\cdot\min\!\Big(1,\ \frac{n}{51}\Big),
$$

so the first update uses $\eta/51$, the 50th $50\eta/51$, and every update from the 51st uses
$\eta$. The main configuration's $\eta$ is $3\times10^{-4}$; each variation uses its own rate
from the search.

**One update.**

1. Compute $\mathcal{L}$ on the batch of 64 windows (Section 6) and its gradient $g$ with
   respect to every parameter.
2. If $\mathcal{L}$ is not finite, no update is taken, and training ends.
3. Clip the gradient's global norm to 1:

   $$
   g \leftarrow g\cdot\min\!\Big(1,\ \frac{1}{\lVert g\rVert_2 + 10^{-6}}\Big),
   $$

   with $\lVert g\rVert_2$ the norm over all parameters together.
4. For each parameter $\theta$ with gradient $g$ and update count $n$:

   $$
   \begin{aligned}
   \theta &\leftarrow \theta\,(1 - \eta_n\,w), \qquad w = 0.1 \text{ or } 0 \text{ by group},\\
   \mu &\leftarrow \beta_1\mu + (1-\beta_1)\,g,\qquad
   \nu \leftarrow \beta_2\nu + (1-\beta_2)\,g^2,\\
   \theta &\leftarrow \theta - \eta_n\,\frac{\mu/(1-\beta_1^{\,n})}{\sqrt{\nu/(1-\beta_2^{\,n})} + \epsilon},
   \end{aligned}
   $$

   with $\mu$ and $\nu$ starting at 0.

The code can also accumulate the gradient over smaller parts of a batch, where memory requires
it (the setting `rows`, which no run settings file sets); each part's losses are divided by the whole
batch's counts, so the gradient changes only by rounding.

---

## 9. Parameter count

Counted by building the agent of the main configuration and summing the sizes of its
parameters: **1,877,909**, about 1.9 million.

| Module | Parts | Count |
|---|---|---:|
| Character table | $\mathbf{E}$: $256d$ | 32,768 |
| Source vectors | $10d$, of which five are used (2.10) | 1,280 |
| **Grid encoder** | $\mathcal{K}^{(1)}$ and $b^{(1)}$: $64\cdot131\cdot9 + 64$ = 75,520; $\mathcal{K}^{(2)}, \mathcal{K}^{(3)}$ and biases: $2(64\cdot64\cdot9+64)$ = 73,856; $W_{\mathrm{grid}}$: $64d$ = 8,192 | 157,568 |
| **Text encoder** | one block: $4d^2 + 3dF + 2d$ | 197,888 |
| **Short-term memory** | entry pooling: query sets $8d$, normalisation $d$, four maps $4d^2$ = 66,688; read: $W_{\mathrm{stm}}$ $d^2$, blank key $d$, two rates = 16,514 | 83,202 |
| **Working memory** | $Z_0$: $Md$ = 2,048; null vector $d$ = 128; gate $d^2 + d$ = 16,512; read: four maps $4d^2$, two normalisations $2d$, four buffer scalars = 65,796; one block $4d^2+3dF+2d$ = 197,888; query pooling: $2d + d + 4d^2$ = 65,920 | 348,292 |
| **Text decoder** | two decoder blocks, each $8d^2 + 3dF + 4d$ = 263,680; final normalisation $d$; head $129d + 129$ = 16,641 | 544,129 |
| **Action module** | two normalisations $2d$; cross-attention $4d^2$ = 65,536; two blocks $2(4d^2+3dF+2d)$ = 395,776; final normalisation $d$; type head $6d+6$ = 774; direction head $8d+8$ = 1,032; character head $128d+128$ = 16,512; pointer $2d^2$ = 32,768 | 512,782 |
| **Total** | | **1,877,909** |

With $d = 128$ and $F = 344$: a transformer block has $4d^2 = 65{,}536$ attention parameters,
$3dF = 132{,}096$ feed-forward parameters and $2d = 256$ normalisation gains.

The count includes parameters that are never read: rows 130, 131 and 134–255 of the character
table (124 rows, 15,872 parameters) and five unused source vectors (640 parameters), 16,512 in
all. Both tables keep these rows because removing them would change the order and number of the
parameters drawn from a seed, and so every run's initialisation.

The variations:

| Configuration | Parameters | Difference from the main configuration |
|---|---:|---|
| $5\times5$ view, $13\times13$ view | 1,877,909 | none: no parameter depends on $C$ |
| 64 latents | 1,884,053 | $Z_0$ has $48d = 6{,}144$ more |
| No utterances | 1,333,779 | no text decoder ($-544{,}129$) and no heard buffer scalar ($-1$); the text encoder (197,888), the utterance query set (512) and two more source vectors (256) are built but never read |
| Staged curriculum, burn-in, whole episodes | 1,877,909 | none |

---

## 10. Where each part is in the code

Paths are under `src/ssap_arithmetic/`. The agent is `models/torch/agent/`, registered in
SSAPling's model registry as `agent`. In the code an entry of the short-term memory is a *card*,
and a working-memory read is a *tick*.

| Part | Where |
|---|---|
| The agent's settings | `models/torch/agent/settings.py`, `AgentSettings` |
| Character table, grid and text encoders, text decoder, masks | `models/torch/agent/core.py`, `Core` |
| Action module and its heads | `models/torch/agent/core.py`, `ActionModule` |
| Convolutions of the grid encoder | `models/torch/encoder.py`, `Encoder` |
| Normalisation, attention, rotary positions, blocks, decoder blocks, pooling | `models/torch/blocks.py`: `RMSNorm`, `Attention`, `rotate`, `Block`, `DecoderBlock`, `SwiGLU`, `Pool` |
| Entries (`Cards`), the short-term-memory read (`STMReader`), the visible window (`window`), the working memory and its read (`WorkingMemory`, `BufferRead`) | `models/torch/agent/memory.py` |
| The read's buffers, in order | `models/torch/agent/registry.py` |
| Source vectors | `models/torch/agent/sources.py` |
| One step: `perceive`, `remember`, `utterance`, `action`; training's preparation of a chunk (`prepare`) | `models/torch/agent/network.py`, `AgentNetwork` |
| Initialisation and optimiser | `models/torch/agent/optimiser.py`: `initialise`, `decayed`, `Optimiser` |
| Learning (the gradient segments are its *chunks* of `window` steps), acting, decoding, `teacher_forced_step` | `models/torch/agent/model.py`, `AgentModel` |
| Losses ($\mathcal{L}_{\mathrm{BC}}$ is `bc`, $\mathcal{L}_{\mathrm{TC}}$ is `tc`) | `models/torch/losses.py` |
| The greedy choice | `models/torch/decoders.py`, `Greedy` |
| Token ids, action types, directions | `models/vocabulary.py` |
| A step's inputs as tensors; a batch of windows | `models/torch/layout.py`; `models/torch/collation.py` (the collator `steps`) |
| What each training step sees and its targets | `models/training_view.py`, `training_items` |
| Precision | `models/torch/device.py`, `computing("fp32")` |
| How many steps the entries span (for the table of model costs) | `models/torch/agent/span.py` |

The settings and the values the runs use (`model.settings` in `configs/baseline/run.yaml`, the
same in the redesign's and the control's run settings):

| Symbol | Setting | Value |
|---|---|---|
| $d$ | `d` | 128 |
| $h$ | `heads` | 4 |
| $M$ | `latents` | 16; 64 in the 64-latents variation (the design factor `latents`) |
| working-memory blocks | `wm_layers` | 1 |
| $S$ | `stm_context` | 16 |
| gradient segment | `window` | 40 |
| $\lambda$ | `utterance_weight` | 1.0 |
| learning-rate rise | `warmup` | 50 |
| $\eta$ | `learning_rate` | each configuration file's (`configs/<name>.yaml`) |
| $L_u$, the view, utterances, NoOp | `max_utterance_length`, `fov`, `utterances`, `noop` | copied from the workspace's condition: 14; `[4, 4]`; `U1`; `true` |
| $c$, convolutions, text-encoder blocks, decoder blocks, action-module blocks | `channels`, `convolutions`, `text_layers`, `decoder_layers`, `action_layers` | the defaults: 64, 3, 1, 2, 2 |
| queries to the short-term memory, vectors per entry | `stm_queries`, `card_tokens` | the defaults: 2, 4 |
| weight decay, clip | `weight_decay`, `clip` | the defaults: 0.1, 1.0 |
| the choice when acting | `decoding` | the default, `{name: greedy}` |

The defaults of `stm_context` (32) and `warmup` (500) in `AgentSettings` are not the values the
runs use; the run settings set 16 and 50.
