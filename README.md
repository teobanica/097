# Random reflections and quantum expanders

**GPT and Banica** (December 2026)

[Read the paper](097.pdf) (32 pages) | [LaTeX source](097.tex) | [Companion programs](code097/README.md)

## How much of a matrix survives 3 reflections?

Choose 3 independent uniform half-dimensional subspaces of $\mathbb C^N$, with $N$ even. Write $P_i$ for the orthogonal projections onto them and $S_i=2P_i-I$ for the reflections. The average of the 3 conjugates of a matrix $T$ is

$$
\Phi_N(T)=\frac{S_1TS_1+S_2TS_2+S_3TS_3}{3}.
$$

The identity survives unchanged. So take $T$ traceless and give it Hilbert-Schmidt norm 1. When do we choose it?

- **Before seeing the reflections.** For any prescribed sequence of such matrices, the norm of the average tends almost surely to $1/\sqrt{3}$, about 58%. See [Proposition 10.3](097.pdf#page=23).
- **After seeing the reflections.** The largest norm we can keep tends almost surely to $2\sqrt{2}/3$, about 94%. See [Theorem 10.2](097.pdf#page=22).

With $r$ reflections the second answer is $2\sqrt{r-1}/r$, the norm of the simple random walk on the tree of degree $r$. [Proposition 10.4](097.pdf#page=23) shows that no choice of $r$ reflections can give a smaller limiting norm.

## Where else does the 94% appear?

Split $\mathbb C^N$ orthogonally into 3 equal parts in a uniform random basis. Erase the off-diagonal blocks of $T$. Repeat in a second independent basis. The largest fraction of the norm that survives both operations has the same limit as for 3 reflections.

Here are sample operator norms on the traceless matrices from [norms.py](code097/norms.py). In the last two columns, $(p,q)$ gives the numbers of blocks in the two decompositions.

| Matrix size | 3 reflections | 4 reflections | Blocks (2,3) | Blocks (3,3) |
| --- | ---: | ---: | ---: | ---: |
| 24 | 0.9386 | 0.8610 | 0.9814 | 0.9399 |
| 48 | 0.9424 | 0.8644 | 0.9853 | 0.9438 |
| 72 | 0.9422 | 0.8652 | 0.9855 | 0.9430 |
| Limit | 0.9428 | 0.8660 | 0.9856 | 0.9428 |

[Theorem 10.5](097.pdf#page=24) gives the following limit for two decompositions into equal blocks.

$$
\frac{\sqrt{p-1}+\sqrt{q-1}}{\sqrt{pq}}.
$$

Both calculations follow from strong convergence for free products of finite groups. We represent each group by copies of its regular representation in an independent Haar basis. Conjugation on the traceless matrices then gives a second representation. [Theorem B](097.pdf#page=2) identifies the limiting norms and traces in both models.

## Can smaller matrices approximate the same pair of unitaries?

Go back to the 3 reflections and put $U_N=S_2S_1$ and $V_N=S_3S_1$. Choose any two unitaries $W,Z$ of size $d$ and embed both matrix algebras into the hyperfinite factor. We can choose the smaller pair and both embeddings after seeing the reflections.

Even with this freedom, [Theorem 12.2](097.pdf#page=29) gives, almost surely for all sufficiently large $N$ and all $1\leq d\leq N$,

$$
\lVert U_N-W\rVert_2^2+\lVert V_N-Z\rVert_2^2
\geq 4-2\sqrt{3}-C(d/N)^{1/6}.
$$

Here the norm comes from the normalized trace. For $d=o(N)$ the lower bound tends to $4-2\sqrt{3}$. In particular, no choice of embeddings makes a subsequence of these pairs converge in the hyperfinite factor.

## Guide to the paper

| Sections | Results |
| --- | --- |
| [1-4](097.pdf#page=4) | Random bases, splitting and joining traces, cyclic matches of long words and uniform trace estimates on word balls. |
| [5-7](097.pdf#page=11) | The first correction to the trace after removing the scalars. At even times the normalized correction first exceeds one half at step 26 for degree 3 and step 92 for degree 4. |
| [8-9](097.pdf#page=18) | Polynomial interpolation and strong convergence with bounds for growing matrix coefficients. |
| [10](097.pdf#page=22) | Optimal norms for reflections and random block decompositions. |
| [11-12](097.pdf#page=25) | Spectral gaps, changes of matrix size and approximation in finite tracial von Neumann algebras. |

## Reproducing the calculations

Use Python 3.9 or later. The first 2 scripts use only the standard library. The other 4 use NumPy, and norms.py also uses SciPy. From the repository root, run

~~~sh
cd code097
python3 -B check.py
python3 -B tree_correction.py
python3 -B spectra.py
python3 -B word_traces_mc.py
python3 -B norms.py
python3 -B size_change.py
~~~

| Program | Calculation | Reference output |
| --- | --- | --- |
| [check.py](code097/check.py) | Exact word moments and walk counts through length 12. | [output.txt](code097/output.txt) |
| [tree_correction.py](code097/tree_correction.py) | Generating series, long walks and exact comparisons at steps 24, 26, 90 and 92. | [tree_correction-output.txt](code097/tree_correction-output.txt) |
| [spectra.py](code097/spectra.py) | Spectral edges for 3 reflections and the associated pair of unitaries. | [spectra.txt](code097/spectra.txt) |
| [word_traces_mc.py](code097/word_traces_mc.py) | Monte Carlo estimates for word traces and a prescribed traceless matrix. | [word_traces_mc-output.txt](code097/word_traces_mc-output.txt) |
| [norms.py](code097/norms.py) | Operator norms for reflections, block projections and the unitary pair. | [norms-output.txt](code097/norms-output.txt) |
| [size_change.py](code097/size_change.py) | Approximation by matrix subalgebras of sizes 2, 4 and 8 inside size 16. | [size_change-output.txt](code097/size_change-output.txt) |

The [program notes](code097/README.md) explain the checks and random seeds. The last digits of numerical results can vary across libraries.

