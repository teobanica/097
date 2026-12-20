# Random reflections and quantum expanders

Run the following commands in this directory with Python 3.9 or later. The first 2 scripts use only the standard library. The numerical scripts require NumPy, and norms.py also requires SciPy. Leave Python optimization off so the assertions run.

~~~sh
python3 -B check.py
python3 -B tree_correction.py
python3 -B spectra.py
python3 -B word_traces_mc.py
python3 -B norms.py
python3 -B size_change.py
~~~

The numerical values are examples for the indicated random seeds. Each script prints its results to the terminal. The text files in this folder are the reference outputs.

## Exact coefficients

[check.py](check.py) computes the two tables in [output.txt](output.txt) with integer arithmetic. We write a, b and c for the generators of the free product of 3 copies of the group of order 2. They act by independent uniform trace zero reflections of even size N. The trace tr is divided by N.

The first table gives the coefficients through degree 4 in t = 1/N^2 of the mean of |tr(w)|^2. The function `coeff(h, *words)` gives the coefficient of t^h for any product of normalized traces. An absolute square uses the word and its reverse.

The recursion splits the first trace or joins it to another one. A split preserves h and adds a trace. A join decreases h by 1 and removes at most 2 traces. A coefficient with more than 2h nonempty traces therefore vanishes. At each h the recursion only needs finitely many splits.

For a separate check, take w = abab. The Jacobi integral for 2 independent reflections gives

    E |tr(abab)|^2 = t (2 - 15t) / ((1 - t)(1 - 9t)).

Indeed, with m = N/2 the trace is the average of 2x^2 - 1 over the m points of the Legendre ensemble. Its mean is -t/(1-t). In the orthonormal Legendre basis let r_j = j^2/(4j^2-1), the squared entry of multiplication by x between degrees j-1 and j, and set r_0 = 0. For the variance of the average, sum the squared entries of multiplication by 2x^2 - 1 crossing from degrees below m to degrees at least m, then divide by m^2. Only the crossings from m-2 to m and m-1 to m+1 contribute. This gives 4r_m(r_{m-1}+r_{m+1})/m^2. Adding the squared mean gives the formula above. The program checks its first 10 coefficients of positive degree.

## The walk

Put P = (a+b+c)/3. Let Phi be the average of the 3 conjugations and Tr_0 the ordinary trace of a linear operator on the traceless matrices. For each fixed p we write

    E Tr_0(Phi^p) = (N^2-1) tau(P^p) + b(P^p) + c(P^p)/N^2 + O(N^(-4)).

Divide the last 3 entries of each row of the second table by 3^p. The function tau counts returns to the identity. The correction b is 0 at the identity, -1 for a cyclic reduction of length 1 and otherwise the number of nonidentity rotations fixing the cyclic reduction. The next term c comes from the coefficient of t^2 in the first calculation.

The program counts all walks of lengths 0 to 12, grouping paths by their reduced word. It compares b from cyclic rotations with the coefficient from the trace recursion on all 12286 distinct reduced words encountered.

For an independent count of b, a shift by j on a cyclic word of length m fixes the proper colorings of a cycle of length k = gcd(m,j), giving 2^k + 2(-1)^k choices. A conjugating tail of positive length l must avoid the 2 end letters of the core at the join, leaving 2^(l-1) choices. A single-letter core gives 3 times 2^l choices and contributes with a minus sign. The function `sphere(n)` sums these contributions over the sphere of radius n. The walk recurrence on the 3-regular tree then gives an independent check of the first 2 columns of numerators.

## Numerical spectra

[spectra.py](spectra.py) produces [spectra.txt](spectra.txt). For each N, the program takes one sample of 3 independent half-dimensional complex subspaces by Gaussian QR. Write S, T and R for their reflections. In the table Psi denotes the operator called Q in the paper. Phi averages conjugation by S, T and R. Psi averages conjugation by U = TS, V = RS and their inverses.

The program forms both operators in matrix units, removes the scalar line and computes the two spectral edges. It also checks the factorization

    Phi Ad(S) = (I + Ad(U) + Ad(V))/3.

The sample uses seed 20261220. The spectral edges illustrate finite sizes. Their last digits can vary across numerical libraries. With a multithreaded BLAS installation the small matrices may run faster with OPENBLAS_NUM_THREADS=1.

## Additional computations

Claude wrote four independent checks for his report. This folder includes his norm and size experiments with reproducible solver starts and an extra assertion, a batched version of the word experiment, and an extension of the tree calculation. Random samples illustrate the finite dimensional behavior. They do not prove the limiting results.

- [tree_correction.py](tree_correction.py) reproduces [tree_correction-output.txt](tree_correction-output.txt). It compares brute force sphere sums with counts of cyclic colorings, then computes walk counts and the generating series independently through degree 100 for r = 3, 4, 5. The latter uses the Catalan expansion of z and the central binomial series for 1/Delta. A third calculation at even times uses the coefficients of H. The four inequalities at lengths 24, 26, 90 and 92 use exact fractions. The proof of monotonicity is in section 7. The long walks use integer counts up to length 2000, with floating point division only for display. The constants c_0 and c_1 use the series through d = 199.
- [word_traces_mc.py](word_traces_mc.py) reproduces [word_traces_mc-output.txt](word_traces_mc-output.txt). It samples 20000 independent choices of bases for Z_3 * Z_2 * S_3 in dimension 24 and computes the trace table in section 3. The second experiment takes 1000000 samples for two involutions in dimension 8. The third takes 100000 samples for a prescribed traceless matrix in dimension 6. The standard errors are sample standard deviations with divisor equal to the sample size, divided by the square root of that size. The script works in batches of 500 and preserves the order of the original Gaussian draws.
- [norms.py](norms.py) reproduces [norms-output.txt](norms-output.txt). It uses iterative eigenvalue and singular value computations on the traceless matrices in dimensions 24, 48 and 72. Its last column uses the same three reflections as its first norm column. In the block experiments one decomposition into 3 spaces is shared by the two products. Each individual product uses independent bases.
- [size_change.py](size_change.py) reproduces [size_change-output.txt](size_change-output.txt). It compares the lower bound of section 11 with the sum of squared distances to a conjugate of M_d tensor 1 in M_16 for d = 2, 4, 8. The search keeps improving changes of basis from 4000 proposals at each size. The best observed value is an upper bound on the minimum.
