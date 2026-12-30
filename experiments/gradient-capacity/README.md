# Experiment 5 · Single-node gradient capacity

How far can a single Deucalion ARM node go when computing a scalar output
and its full gradient? With an enforced limit of 29,884,416,000 bytes
(27.832 GiB), the three methods produced the following results.

| Method | Largest completed size | Next step |
|---|---:|---|
| Backpropagation | 23 qubits | Out of memory at 24 during the backward pass |
| Adjoint | 28 qubits | Out of memory at 29 during the circuit call |
| Sequential parameter-shift | 24 qubits | Cancelled at 25, capacity above 24 unknown |

Each case used one pinned core on an exclusive A64FX node, a fresh process,
PennyLane `default.qubit` with Torch on CPU, complex128 states and a local
Pauli Z expectation on wire 0. The [protocol](protocol.json) fixes 160 gates
and 96 independent angles, keeping every wire active over the tested range.
Experiment 4 used a different circuit with 100 gates. Each time here covers
one output and gradient, including a status write, after initialization and
warm-up. Peak RSS includes the process baseline and temporary buffers.

## Reconstruct Table 4 without running any jobs

- [Measurements](../../recorded-results/gradient-capacity/capacity-measurements.csv)
  contain 18 successful cases. Divide seconds by 60 and total peak MiB by
  1,024 to obtain minutes and GiB. The 20-qubit rows come from the preliminary run.
- [Capacity summary](../../recorded-results/gradient-capacity/capacity-summary.json)
  gives the terminal classifications, job IDs and gradient agreement.
  Evidence paths in the summary refer to the original run archive.
- [Projected times](../../recorded-results/gradient-capacity/time-extrapolation.csv)
  cover 25–30 qubits for parameter-shift only. These estimates assume enough
  memory. The partial 25-qubit run contributes no timing or memory measurement.

For the projection, count one forward call plus two shifts for each rotation
that can affect the local output. The [model record](../../recorded-results/gradient-capacity/time-extrapolation.json)
includes checks at 6 and 16 qubits as well as the five tabulated sizes
20–24. The 24-qubit measurement alone anchors the time model.

    T(n) = 5257.318768959027 seconds × 2^(n−24) × E(n)/151

Here E(n) increases from 157 to 187 in steps of six for 25–30 qubits.
For example, the 28-qubit projection is 27.08 hours. The measured adjoint
time at that size was 41.34 minutes.

## Execution records

The [worker](measure.py) builds the circuit, measures memory and time, and
records the output and all derivatives. The [controller](run.py) launches
each case in a separate Slurm step and stops at the first unsuccessful case.
The [production launcher](capacity.slurm) checks the source hashes.

1. For the [preliminary submission](../../recorded-results/gradient-capacity/smoke-submission.txt)
   the controller, launcher and checksum list were the versions in
   [smoke-source/](smoke-source/). To reconstruct that directory, copy those
   three files over their counterparts in a separate copy of this folder.
   The worker, protocol and bundled dependency were identical in both phases.
2. Job 2178832 covered 6, 16 and 20 qubits for each method. With fresh
   `smoke-results/`, run `python3 validate_smoke.py` in the working copy.
   The validator uses NumPy and an [independent six-qubit calculation](independent_oracle.py).
   It writes a new validation record with resource review pending.
3. The [production submissions](../../recorded-results/gradient-capacity/production-submissions.txt)
   used the top-level files in this directory after review of preliminary
   measurements. The [plan](execution-plan.json) and [validation record](smoke-validation.json)
   apply to those historical jobs. For a new campaign, review fresh measurements
   against the allocation, update the checksums for the new inputs and use
   the new dependency job ID. The original scripts expect a `logs/` directory
   and the Deucalion environment described in the [repository guide](../../README.md).

The recorded commands allocate cluster resources. Reading the data and running
the repository's offline source verifier require no cluster access.
