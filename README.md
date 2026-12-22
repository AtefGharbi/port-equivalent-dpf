# Distributed power flow of radial feeders with port equivalents

Code and results of "Port-Equivalent Coordination for Distributed Power Flow with a Local Convergence Check".

| Path | Content |
|:--|:--|
| `dpf/feeder.py` | feeder model read from OpenDSS; closed switches removed |
| `dpf/partition.py` | division into areas (any branch can be cut) |
| `dpf/area.py` | equations of one area: sparse Newton (KLU) and compiled sweep (Numba) |
| `dpf/protocol.py` | schemes RAW, RAW-LC, ZEQ, NEQ, JEQ, JEQ-1 (called `DN` in the code), JEQ-16 (`JEQ` with `quant="f16"`), JEQ-L |
| `dpf/comm.py` | link model |
| `experiments/` | one script per study, see below |
| `analysis/` | `make.py`: tables and Figs. 3-6; `concept.py`: Figs. 1 and 2 |
| `tests/` | `check_results.py`: numbers quoted in the text; `check_jacobian.py`: boundary Jacobian against finite differences |
| `results/` | results of every run; `results/repeat/` holds a repetition of the timing studies s2 and s5 |
| `feeders/` | input data, see `THIRD_PARTY.md` |
| `native/` | KLU wrapper; `build.sh <SuiteSparse folder>` builds `libklushim.so` (a Linux x86-64 build is included) |

## Experiments

| Script | Output | Paper |
|:--|:--|:--|
| `s1.py` | `s1.jsonl` | Tables III, V, VI; Fig. 3; Sections VI-A to VI-D |
| `s2.py` | `s2.jsonl` | Tables VIII, IX; Fig. 5 (leave the machine idle) |
| `s3.py` | `s3.jsonl` | Table X; Fig. 6 |
| `s5.py` | `s5.json` | Tables III, IV, VII |
| `s6.py` | `s6.jsonl` | Tables XI, XII |
| `s9.py` | `s9.json` | hour 71 of the LV network, Section VI-H |
| `stubs.py` | `stubs.json` | line stubs of the LV network, Section VI-H |
| `hist.py` | `hist.json` | Fig. 4 |

Numbers missing from the sequence belong to studies that are not part of this paper.

    pip install -r requirements.txt
    python analysis/make.py                    # tables and figures from the saved results
    python tests/check_results.py              # numbers quoted in the text
    python tests/check_jacobian.py
    cd experiments
    python s1.py ../results/s1.jsonl           # and so on; hist.py takes no argument

Running a study overwrites its file in `results/`; give another path to keep the saved one. On two 2.1-GHz cores a study takes from less than a minute to about 15 minutes.

## What to expect

- Rounds, convergence, data volumes and voltage errors do not depend on the machine and repeat exactly.
- Computing times do. No physical network was used: solution times combine measured computing times with the link model of `dpf/comm.py`. In s2 every solution is run three times and the shortest time of each computation is kept.
- The link model adds a 16-byte application header to every message, besides the header of each frame.
- OpenDSS normally switches a load to constant impedance when its voltage leaves a given range. The range is set to 0.70-1.30 p.u. for all loads, so that the load models are the same in both programs.
- At twice the measured demand the centralized Newton method does not converge at hour 71 of the LV record; `s6.py` skips that hour and `s9.py` studies it.
