# timestep_speed_limits: rebuild kit

Self-contained: everything needed to regenerate `timestep_speed_limits.pdf`
and, if wanted, the numbers behind it.

| File | Role |
|---|---|
| `timestep_speed_limits.pdf` | the document |
| `timestep_speed_limits.tex` | generated LaTeX (made by `make_latex.py`) |
| `template.tex` | LaTeX with `@@...@@` placeholders |
| `make_latex.py` | fills the template from `dt_ideas_results.json`, runs pdflatex twice |
| `dt_ideas_results.json` / `.txt` | output of the test (the figures' data) |
| `test_dt_ideas.py` | the test that produces the results (numpy re-implementation of BioFVM) |
| `max_dt.py` | the three dt limits (from an XML config) quoted in the document |
| `config/PhysiCell_settings.xml` | copy of the project config used by both scripts |

## Rebuild the PDF only

    cd exploration/latex/timestep_speed_limits
    python3 make_latex.py

Needs `pdflatex` (TeX Live with pgfplots, tcolorbox, tabularx) and numpy.

## Re-run the test, then rebuild

    python3 test_dt_ideas.py --config config/PhysiCell_settings.xml --out dt_ideas_results.json
    python3 make_latex.py

Default `--T` is 15 min. The random cell placement uses a fixed seed (seed=1 in the code), so reruns reproduce the same numbers.

## Check the dt limits

    python3 max_dt.py config/PhysiCell_settings.xml

The copies here may drift from the repo's `config/` and `exploration/` files;
the originals remain in `exploration/` and `exploration/latex/`.
