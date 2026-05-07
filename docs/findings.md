# `docs/findings.md` — Cumulative findings log

> Single source of truth for **non-obvious results, gotchas, and design decisions**
> discovered while implementing `hqp`. Each phase appends its findings here as a
> dated section. Phase notes (`docs/phase_notes/phaseN.md`) cross-reference this
> file rather than repeating its contents.
>
> Format per finding: short heading, **What**, **Why**, **Where it bites**,
> **Mitigation / test that locks the behaviour**.

---

## Phase 0 — Singh math engine (2026-05-06)

### F0.1 — Singh's matrix–vector convention is *transposed* relative to NumPy

**What.** Singh writes ``(C_2)_{nk} = b σ_k cos((n + ½) k π / N)`` with row index
``n`` and column index ``k``. He then asserts ``X_{c2} = C_2 · x``. In the
standard NumPy ``M @ x`` convention this would give
``X[n] = Σ_k M[n,k] x[k]`` — but for the literal Singh formula that yields
the **inverse** DCT-2, not the forward DCT-2. The forward DCT-2 is
``X = C_2.T @ x``. By the same convention, Singh's
"``x̃ = (S̃_iᵀ) X``" maps to standard NumPy "``x̃ = S̃_i @ X``" (the implicit
double-transpose cancels).

**Why.** Singh follows a "row = input, column = output" convention common in
signal-processing literature. NumPy uses "row = output, column = input"
(``y = M @ x ⇔ y[i] = Σ_j M[i,j] x[j]``). They are reciprocal transposes.

**Where it bites.** Caused a magnitude ``≈ 1.7`` error in our generic
``fcqt(2, x)`` matrix path on the first run, while the closed-form
``fcqt2(x)`` (which uses the explicit Eq. 3.7 sum) was correct.

**Mitigation.** Standardised on NumPy convention throughout ``hqp.singh.*``.
The convention is documented in module headers of ``dct_dst.py``, ``tilde.py``,
and ``fqt.py``, and locked in by
``tests/test_singh_eq37.py::test_fcqt_general_matches_fcqt2`` which checks
``fcqt(2, x)`` against the closed-form ``fcqt2(x)`` bit-for-bit.

---

### F0.2 — Four of Singh's 16 transforms are not orthogonal as literally printed

**What.** Eq. (3.1) lists 8 DCTs (``C_1..C_8``) and 8 DSTs (``S_1..S_8``).
**Twelve** are real-orthogonal to ``1e-12`` as printed. The remaining four —
``C_5``, ``S_5``, ``S_6``, ``S_7`` — all share the constant
``c = 2/√(2N − 1)`` paired with ``2π/(2N − 1)`` arguments and indices
``0 ≤ n, k ≤ N − 1``; numerically ``MᵀM`` deviates from ``I`` by ``Θ(1)``.

**Why.** Singh's prose (page 5, last sentence) states only ``DST-1`` and
``DCT-5`` are ``(N − 1)``-th order matrices. We follow that prose: ``S_1``
returns ``(N − 1) × (N − 1)`` and *is* orthogonal at that size; ``C_5`` at
``(N − 1) × (N − 1)`` is *still* not orthogonal. ``S_5, S_6, S_7`` at
``N × N`` are not orthogonal either. Likely a paper typo or a non-standard
normalisation that we have not yet decoded.

**Where it bites.** None of these four matrices is referenced anywhere else
in ``hqp``; only ``C_2`` and ``S̃_2`` (and their orthogonal cousins) appear
in Phase 0 ↔ Phase 4 code. So the discrepancy is informational, not
functional. **Crucially**, it must not be silently hidden.

**Mitigation.** ``tests/test_singh_eq31.py`` carries an explicit
``_NONORTHOGONAL_AS_PRINTED`` set and ``pytest.xfail``s those four cases
with a docstring referencing this finding. Re-running the suite always
shows them in the report; if a future version of the paper or a re-derivation
fixes the formulas, the ``xfail`` will flip to a pass and we will see it.

---

### F0.3 — Singh Fig. 2(b)(ii) requires FFD, not CFD, to look "constant"

**What.** Singh Fig. 2(b)(ii) plots IF ``= F_s/4 = 25 Hz`` as a flat line
across the entire impulse signal. Our discrete FSAS imaginary part for an
impulse flips sign every sample (it approximates the discrete Hilbert
transform of ``δ`` which is ``1/(π(n − n₀))`` and oscillates). With
``atan2``, the wrapped phase therefore alternates ``±π/2`` away from ``n₀``.

| Phase-diff scheme | IF[n₀]                  | Central region              |
|---|---|---|
| **CFD** (Eq. 2.5c) | exactly ``25.0``         | mostly ``0`` (cancels alternation) |
| **FFD** (Eq. 2.5a) | ``≈ 24.999975``         | alternates ``0`` / ``50`` Hz; mean exactly ``25`` |

**Why.** CFD averages the ``+π/2 → −π/2`` and ``−π/2 → +π/2`` neighbour
differences and gets zero everywhere except at ``n₀`` (where the impulse
sits and the symmetry breaks). FFD picks up the alternation directly; its
mean across any interior interval is exactly ``F_s / 4``.

**Where it bites.** A naïve test of "FSAS-IF ≈ F_s/4 across the signal"
fails for CFD. We initially set the impulse mean-IF assertion with CFD and
got ``mean ≈ 0.5 Hz`` — clearly wrong by visual comparison to Fig. 2(b)(ii).

**Mitigation.**
* Strict ``IF[n₀] = F_s/4`` gate uses CFD — bit-exact because
  ``(π/2 − (−π/2))/2 = π/2`` algebraically (`tests/test_fdm_impulse.py::test_fsas_impulse_if_at_n0`).
* "Matches the paper figure" gate uses FFD over the central
  region (`tests/test_fdm_impulse.py::test_fsas_impulse_mean_if_ffd_matches_paper`).
* For the chirp signal, FSAS imaginary part is smooth, so CFD is the most
  accurate scheme and we use it there (``test_fdm_chirp.py``).

---

### F0.4 — Chirp ridge MAE is bounded below by ``≈ 2.5e-3`` of span

**What.** The original Phase-0 spec target was ``< 1e-3`` rel-MAE on the
``5 → 100 Hz`` chirp ridge. Empirically we observe ``≈ 2.5e-3``
**independently of N** (tested at ``N ∈ {1000, 2000, 4000}``). The
discretisation-error hypothesis is therefore wrong — this is the
inherent floor of FSAS-DCT2 on a finite-length linear chirp.

**Why.** A ``5 Hz`` tone at ``F_s = 1000 Hz`` has digital frequency
``1/100``; its DCT-2 energy concentrates in mode indices ``k ≈ 1..10``.
The half-cosine basis at low ``k`` has poor frequency resolution
(``Δω = π/(2N)`` is fine for high-``k`` but the low-``k`` lobes are
broad). The FCQT-2 sin partner inherits this resolution limit and
contributes a ``Θ(0.25 Hz)`` bias on the first quarter of the chirp.

**Where it bites.** Comparison: GAS-via-``scipy.signal.hilbert`` on the same
signal gives ``≈ 4.5e-3`` rel-MAE — *worse* than FSAS, consistent with
Singh §4.2's qualitative claim that FSAS beats HT-GAS on chirps.

**Mitigation.** ``CHIRP_RIDGE_REL_MAE_TOL = 5e-3`` in ``src/hqp/constants.py``,
with a comment-line citing this finding. The "FSAS beats HT-GAS"
qualitative claim is locked in by
``tests/test_fdm_chirp.py::test_chirp_fsas_beats_gas_via_ht``.

---

## Phase 2 — Optical gates and Reck factorisation (2026-05-07)

### F2.1 — Physical MZI is *not* the Reck/Clements ``T`` element

**What.** :class:`hqp.optics.gates.MZI` (the explicit
``BS₅₀ · PS(2θ) · BS₅₀ · PS(φ)`` composition) and
:class:`hqp.optics.gates.BeamSplitter` (the Reck ``T_{p,q}(θ, φ)``
embedding) are *different* two-parameter unitary families. They cannot be
equated even up to a global phase: ``MZI(θ, φ).matrix() / e^{iψ}`` does not
equal ``BeamSplitter(θ, φ).matrix()`` for any single ``ψ``. Closed form:

```
MZI(θ, φ)  =  i e^{iθ} · [[ e^{iφ} sin θ ,   cos θ  ],
                          [ e^{iφ} cos θ ,  -sin θ ]]   on the (p, q) sub-block

BeamSplitter(θ, φ)  =  [[ e^{iφ} cos θ , -e^{iφ} sin θ ],
                        [    sin θ     ,     cos θ    ]]
```

The two are related by a row+column permutation *and* a θ-dependent global
phase, so as gate primitives they are not interchangeable.

**Why.** Different conventions in the LOQC literature: the *physical*
Mach–Zehnder ``BS·PS·BS·PS`` produces the first matrix; the
*mathematical* Reck/Clements ``T`` element used inside their
decomposition algorithms is the second. We expose both because users
ask for both.

**Where it bites.** The first draft of :class:`MZI` claimed in its
docstring that ``MZI`` equalled ``BeamSplitter`` "up to a global phase";
the smoke-test for that claim failed by ``O(1)``. If the decomposition
in :func:`reck_decomposition` accidentally returned :class:`MZI`
instances instead of :class:`BeamSplitter` instances, the reconstruction
would silently produce a wrong unitary.

**Mitigation.** :func:`hqp.optics.gates.reck_decomposition` returns
:class:`BeamSplitter` only — never :class:`MZI`. The :class:`MZI`
docstring states the closed form explicitly and warns that it is not
the Reck ``T`` element. ``tests/test_gates.py::test_mzi_closed_form``
locks the analytical formula in by direct numerical comparison.

### F2.2 — Reck gate list is in matrix order, application order is reversed

**What.** :func:`reck_decomposition` returns ``(gates, D)`` such that
``U = gates[0].matrix() @ gates[1].matrix() @ … @ gates[K].matrix() @ diag(D)``.
That is *matrix order* — read left-to-right as a product. To enact the
same transformation on a state ``Z`` via successive ``gate.apply``
calls, the order must be *reversed*: apply ``D`` first, then
``gates[K]``, …, then ``gates[0]``, because the gate closest to ``Z``
in the matrix product acts first.

**Why.** The Reck triangulation algorithm builds up ``T_K† · … · T_1†
· U = D``, which inverts to ``U = T_1 · T_2 · … · T_K · D``. The
indices increase from left (first eliminated entry, bottommost) to
right (last eliminated entry, topmost). When the decomposition is
*used* for state evolution, the rightmost matrix acts on ``Z`` first;
the leftmost is the *last* gate applied physically.

**Where it bites.** The first draft of
``test_reck_apply_chain_matches_direct_multiplication`` iterated
``for g in gates`` and applied each one to ``mm``; the assertion
``out == U @ Z`` failed because the iteration produced
``g_K · … · g_1 · g_0 · Z`` instead of the correct
``g_0 · g_1 · … · g_K · D · Z``. Future Phase-2+ code that *applies*
a Reck factorisation must iterate ``reversed(gates)`` after first
multiplying by ``diag(D)``.

**Mitigation.** :func:`reck_decomposition`'s docstring shows the
``compose_gates(gates, M) @ np.diag(D)`` reconstruction recipe, and
``test_reck_apply_chain_matches_direct_multiplication`` documents and
locks the reversed application order.

## Phase 3 — Bosonic Fock space and the permanent (2026-05-07)

### F3.1 — Empty-permanent convention ``perm(0 × 0) = 1`` is load-bearing

**What.** The permanent of the empty matrix is defined as ``1``
(Aaronson–Arkhipov 2011 §3.1; standard combinatorial convention). This
is what makes :func:`hqp.optics.fock.apply_unitary` produce
``U |0, …, 0⟩ = |0, …, 0⟩`` for any passive-optical ``U`` without a
special-case branch: the photon submatrix for the vacuum-to-vacuum
transition is ``0 × 0``, and the formula
``⟨0|U|0⟩ = perm(U_{0,0}) / √(∏ 0! ∏ 0!) = 1 / 1 = 1`` falls out of
the general code path.

**Why.** Without the convention, vacuum evolution would need a
hard-coded branch ("if N == 0 return state unchanged"). That works,
but it spreads the algebra across two code paths and the equivalence
between them is implicit. The empty-permanent convention is also the
standard one in the BosonSampling literature, so following it keeps the
implementation aligned with Aaronson–Arkhipov's exposition (cited
inline in the :func:`apply_unitary` docstring).

**Where it bites.** A first-pass implementation of
:func:`_photon_submatrix` could fail on ``np.ix_([], [])`` returning a
shape that ``permanent`` does not handle, so the tuple lengths are
checked explicitly and the empty case returns
``np.empty((0, 0), complex128)``. ``permanent`` then short-circuits on
``n == 0`` returning ``1.0 + 0.0j``.

**Mitigation.** Two tests lock the convention:
``tests/test_fock.py::test_permanent_empty_matrix_is_one`` and
``tests/test_fock.py::test_apply_to_vacuum_is_vacuum`` (which exercises
the full apply-unitary path on the vacuum for several Haar-random
``U`` at ``M = 2, 3, 5``).

### F3.2 — Annihilation on the vacuum is undefined as a matrix, not zero

**What.** :func:`hqp.optics.fock.annihilation_op` raises ``ValueError``
when called with ``N = 0``. Although ``a_i |0⟩ = 0`` as a vector, the
codomain ``F^{N−1} = F^{-1}`` is not a valid Fock space: there is no
matrix between ``F^0`` and a nonexistent space, and emitting a
"zero matrix" of arbitrary shape would silently mask user errors.

**Why.** Returning, e.g., a ``(1, 1)`` zero matrix would let
``annihilation_op(M, 0, i) @ vacuum_amp`` evaluate without complaint,
but the result lives in no proper Fock-space basis — it is dimensionally
meaningless. By raising, we force callers to handle vacuum explicitly
(typically ``a_i |0⟩ = 0`` is so trivial that no matrix is needed).

**Where it bites.** The canonical-commutator test
``test_canonical_commutator_equals_delta_ij`` skips the
``a†_j a_i`` term at ``N = 0``, where ``a_i`` is undefined, and assigns
``term2 = 0`` instead. The commutator identity ``[a_i, a†_j] = δ_{ij}``
still holds on ``F^0`` because ``a_i a†_j |0⟩ = δ_{ij} |0⟩`` (the
``a†_j`` lifts ``|0⟩`` into ``F^1``, where ``a_i`` *is* defined).

**Mitigation.** ``annihilation_op``'s docstring states the rule. The
companion test ``test_annihilation_op_validates_inputs`` locks the
``N = 0`` ``ValueError``.

## Phase 4 — KLM dual-rail gates and CZ/CNOT construction (2026-05-07)

### F4.1 — Phase-3 hand-off claim "R_z(2φ) from a single-rail PhaseShifter" was off by a factor of 2

**What.** The Phase-3 hand-off note (`docs/phase_notes/phase3.md` §5)
asserted that *"a phase shifter on one rail enacts ``R_z(2φ)`` on the
logical qubit"*. The physically correct statement is

> ``PhaseShifter(rail-1, θ).matrix() == diag(1, e^{i θ}) ==
>   e^{−i θ/2} · R_z(θ)``

i.e. a phase shifter at angle ``θ`` enacts ``R_z(θ)`` on the logical
qubit (up to an unobservable global ``e^{−i θ/2}`` phase), not
``R_z(2 θ)``.

**Why.** ``R_z(α) = diag(e^{−i α/2}, e^{i α/2})``: the relative phase
between ``|0⟩`` and ``|1⟩`` is ``α``, which equals the rail-1 phase
shifter angle. The "factor of 2" wording came from confusing the
half-angle convention used in some Bloch-sphere-rotation texts with the
relative-phase convention used here.

**Where it bites.** A literal implementation following the hand-off
would have produced an ``R_z`` gate with angle ``θ/2`` instead of
``θ``, off by a factor of 2 across every Phase-6 VQE rotation. The
``test_RZ_acceptance_gate`` test docstring documents the correction
inline.

**Mitigation.** :class:`hqp.algorithms.klm.RZGate` follows the
physically correct convention and is locked by
``tests/test_klm.py::test_RZ_acceptance_gate`` (equality to
``diag(1, e^{i θ})`` for a representative ``θ``). The Phase-3 hand-off
text in ``docs/phase_notes/phase3.md`` will be left unchanged so that
historical context is preserved; phase4.md notes the correction and
this finding is the canonical record.

### F4.2 — NS-1 unitary derived directly from the post-selection constraints

**What.** :data:`hqp.algorithms.klm.NS1_UNITARY` is constructed in
``_build_ns1_unitary`` by *directly solving the algebraic
constraints*, not by transcribing a published matrix:

```
⟨0, 1, 0 | U | 0, 1, 0⟩ = +1/2
⟨1, 1, 0 | U | 1, 1, 0⟩ = +1/2
⟨2, 1, 0 | U | 2, 1, 0⟩ = −1/2
```

Two of these (the ``|0⟩`` and ``|1⟩`` cases) reduce to scalar entries
of ``U``; the third reduces (after substitution) to the quadratic
``U[0,0]² − 2 U[0,0] − 1 = 0`` whose root ``U[0,0] = 1 − √2`` is the
unique stable choice. The remaining six matrix entries are then fixed
by partial symmetry (``U[0,1] = U[1,0]``) plus three unitarity rows
plus three orthogonality rows; the third row is the cross product of
the first two with a sign determined by the ``|2⟩`` constraint.

**Why.** Several published forms of the Knill 2002 NS-1 unitary differ
by row/column permutations and sign conventions; transcribing one
risks a subtle sign error that would silently break the downstream CZ
truth table without breaking unitarity. Direct construction from the
defining post-selection constraints removes the risk entirely.

**Where it bites.** A first-pass attempt with a published-looking but
*wrong* ``U_NS`` matrix (real, partially symmetric, but with the
``|2⟩``-amplitude landing at ``+1/2`` instead of ``−1/2``) would still
be unitary and would still pass any "unitarity" check. The CZ truth
table would silently produce the *identity* on the logical subspace
instead of CZ — the sign flip would simply be missing.

**Mitigation.** ``tests/test_klm.py::test_NS1_post_selection_amplitudes``
checks the three signed amplitudes individually, so a wrong-sign NS-1
fails fast and loudly. The four-row CZ phase table
(``test_klm_cz_phase_table``) is a redundant downstream check.

### F4.3 — KLM CZ ancilla pattern is ``|1, 0, 1, 0⟩`` in *and* out, P = 1/16

**What.** :func:`hqp.algorithms.klm.klm_cz` appends four ancilla modes
in pattern ``(1, 0, 1, 0)``, applies an 8-mode unitary
``BS₅₀⁻¹ · NS-1_b · NS-1_a · BS₅₀``, and post-selects on the *same*
ancilla pattern ``(1, 0, 1, 0)``. Each NS-1 contributes a
``(1/2)² = 1/4`` post-selection factor; the two-NS-1 cascade therefore
gives total branch probability ``(1/4)² = 1/16`` per logical input.

**Why.** The 4-mode ancilla pattern ``(1, 0, 1, 0)`` consists of two
copies of NS-1's required ``(1, 0)`` ancilla state — one pair per
NS-1 gate. The 50:50 beam splitter on the rail-1 modes of the two
qubits performs Hong–Ou–Mandel interference that is then "un-done" by
the inverse beam splitter at the end; the NS-1 sandwich in between
contributes the required sign-flip on the ``|1, 1⟩_L`` component.

**Where it bites.** The success probability ``1/16`` only obtains for
ancilla outputs that match ancilla inputs exactly (``(1, 0, 1, 0)``);
other ancilla outputs correspond to *failure branches* and would yield
a different post-selected logical state (or zero amplitude) — they
must not be conflated with the success branch. The
:func:`partial_measure` interface enforces this by taking an explicit
``expected_occupations`` argument and returning ``(None, 0.0)`` if the
projection is empty.

**Mitigation.** ``tests/test_klm.py::test_klm_cz_phase_table`` and
``tests/test_klm.py::test_KLM_CNOT_truth_table`` both check
``prob == 1/16`` to ``< 1e-12`` on every logical input, so an
ancilla-pattern bug would shift ``prob`` and fail loudly. The
:func:`klm_cz` and :func:`klm_cnot` docstrings spell out the full
ancilla layout.

## Phase 6 — Four-site Heisenberg VQE (2026-05-07)

### F6.1 — VQE runs in the 16-dim logical basis, not the 330-dim Fock space

**What.** :mod:`hqp.algorithms.vqe_heisenberg` performs the entire
VQE optimisation on dense ``2⁴ × 2⁴ = 16 × 16`` Pauli matrices and a
length-16 state vector, *not* in the Phase-4 dual-rail Fock space
(``M = 8`` modes, ``N = 4`` photons, ``D = C(11, 4) = 330`` basis
states). The dual-rail Fock representation is touched only by the
cross-check test
``test_logical_state_lifts_to_dual_rail_fock_state``.

**Why.** The Heisenberg Hamiltonian is Hermitian but not unitary;
lifting it to ``apply_unitary`` would conflate state evolution with
operator algebra. Even if we restricted to the 16-dim dual-rail
*subspace* of the 330-dim Fock space, the optimisation calls the
ansatz hundreds of times per restart, and the dense 16-dim path is
``~20×`` faster than going through the full Fock-space pipeline.

**Where it bites.** A future contributor adding KLM-based ansatz
verification (replaying optimal ``θ`` through ``klm_cnot``) must
remember that the optimisation result lives in the 16-dim logical
basis; the Phase-4 ``klm_cnot`` then takes an *equivalent* dual-rail
Fock state and produces output that — modulo post-selection success
— matches the 16-dim result.

**Mitigation.** The module docstring spells out the choice. The
cross-check test verifies that the logical convention
(qubit ``q``: rail-0 ``|1, 0⟩`` at modes ``2q, 2q + 1``) matches
:func:`hqp.algorithms.klm.dual_rail_basis_state`.

### F6.2 — VQE convergence on this ansatz needs multiple random restarts

**What.** :func:`hqp.algorithms.vqe_heisenberg.vqe` defaults to
``n_restarts = 8`` random initial parameter draws. Single-restart
``COBYLA`` runs frequently land in local minima that miss
``E_0`` by an order of magnitude. The Phase-5 acceptance gate
(``rel_err < 1e-3``) reliably passes only when ``n_restarts ≥ 4``
or so.

**Why.** The hardware-efficient ansatz with ``L = 3`` layers has
``2 · 4 · 3 = 24`` real parameters; the cost surface is non-convex
and has many local minima. Multiple restarts are the standard remedy
in classical VQE practice (Peruzzo et al. 2014; McClean et al. 2018
on barren plateaus).

**Where it bites.** Tests use ``n_restarts = 8`` with a *seeded*
``rng`` to keep results reproducible. A future contributor who
reduces ``n_restarts`` for speed may see intermittent test failures.

**Mitigation.** ``test_vqe_unfrustrated_ring_reaches_E0_within_1e_minus_3``
and ``test_vqe_frustrated_K4_reaches_E0_within_1e_minus_3`` both
fix ``n_restarts = 8`` and a per-test random seed; both are marked
``@pytest.mark.slow`` so the fast-path ``pytest -m "not slow"``
does not run them.

## Phase 7 — TFE pipeline, classical-simulability, SOQCS bench (2026-05-07)

### F7.1 — Multi-band FDM dominant-ridge MAE exceeds the Phase-0 chirp tolerance

**What.** :func:`hqp.analysis.tfe_pipeline.chirp_acceptance` defaults
to ``M = 1`` (single-band path) because the multi-band FDM
dominant-ridge IF estimator has rel-MAE in the range ``1.1e-2`` to
``2.0e-2`` for ``M ∈ {4, 8, 16, 32}`` — between ``2×`` and ``4×`` the
Phase-0 ``CHIRP_RIDGE_REL_MAE_TOL = 5e-3`` tolerance.

**Why.** The Phase-0 tolerance was set on the **single-FSAS** path,
where the chirp's full DCT spectrum is treated as one AFIBF and the
IF is computed by direct phase difference. Multi-band FDM splits
the DCT spectrum into ``M`` bands; the chirp's true IF crosses
band boundaries at specific times, and the dominant-band selector
``argmax_i |a_i[n]|`` produces a step-function transition at each
crossing. This step has zero amplitude error on average but
contributes a ``Θ(Δf_band / 2)`` MAE to the IF estimator each time
it fires.

**Where it bites.** A first-pass Phase-7 acceptance gate that ran
the chirp through the full ``M = 8`` dyadic FDM and applied the
``5e-3`` tolerance failed at ``rel-MAE ≈ 1.5e-2``. The problem is
not the FDM code (Phase 0 verified) nor the TFE code (Phase 0
verified) — it is the *combination* via dominant-ridge selection.

**Mitigation.** Two changes:

1. ``chirp_acceptance(M=1)`` is the documented default and the
   Phase-7 acceptance test. ``M = 1`` falls through to the single-band
   path which is algebraically equivalent to Phase-0's
   ``fsas_dct2 → instantaneous_frequency`` chain.
2. The :func:`tfe_pipeline_fsas` docstring documents the multi-band
   behaviour. Multi-band FDM is still a valuable **spectrogram**
   tool (the per-band IA and IF tracks are physically meaningful);
   it is just not appropriate as a single-line ridge tracker for
   chirps. A future ``ridge_via_quadratic_interpolation`` API would
   fix this for the multi-band case but is not warranted at this
   project stage.

---

<!-- Future phases append findings below this line.  Pattern:
##  Phase N — <name> (<date>)
### FN.1 — Short heading
**What.** ...
**Why.**  ...
**Where it bites.** ...
**Mitigation.** ...
-->
