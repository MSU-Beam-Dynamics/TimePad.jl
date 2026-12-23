# Reference data

`impactt/` holds two runs of [IMPACT-T](https://github.com/impact-lbl/IMPACT-T), commit
`3e19b7f`, built with gfortran `-O3` and unmodified. The deck is `examples/Sample1` of IMPACT-T, reduced
to 1000 particles and 320 steps of 0.5 ps, with 70 emission steps.

| File | Content |
|:--|:--|
| `ImpactT.in`, `rfdata1–3` | deck of the run with charge |
| `initial.txt` | first six columns of `fort.40`, ordered by particle number |
| `final_q0.txt` | the same of `fort.50`, for the deck with the current set to 0 |
| `final_q1.txt` | the same of `fort.50`, for the deck as it is (1 nC, image charge on) |

To make them again, run `ImpactTexe` in a directory with the deck and the `rfdata` files, sort
the rows of `fort.40` and `fort.50` by column 9 and keep columns 1 to 6.

Agreement with charge is limited by two choices in which the codes differ on purpose; see
"Comparison with IMPACT-T" in the main README.
