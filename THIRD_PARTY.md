# Third-party material

- `feeders/IEEETestCases/`, `feeders/EPRITestCircuits/`: test feeders distributed with OpenDSS (EPRI); the OpenDSS licence applies.
- `feeders/EuropeanLV/`: "Non-synthetic European low voltage test system", A. Koirala, L. Suárez-Ramón, B. Mohamed and P. Arboleya, Mendeley Data, doi:10.17632/685vgp64sm.1, CC BY 4.0. Changes: a power-flow master file replaces the original one, the load-shape references were removed from `Load_indexed.txt`, and the 8,087 hourly profiles were gathered in `profiles.npz`.
- `native/libklushim.so` contains KLU, AMD, BTF and COLAMD from SuiteSparse (T. A. Davis et al.); KLU and BTF are under the LGPL 2.1 or later, AMD and COLAMD under the BSD 3-clause licence.
