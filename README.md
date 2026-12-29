# Improvement of "AI as Shared Business Infrastructure: Firm Growth and the Distribution of Gains" (Barwick, Fang, Liu, Xu and Yuan)

NBER Working Paper 36003, November 2026.

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper
by the census project, for every step behind Table II, Panel A (the matched sample by propensity score, the stacked difference in differences
and its standard errors), with tests on made-up files. The code has never run on the authors' data. Everything is in `improved/`. It holds none
of the authors' materials and no input data.

## Where to get the original materials

- **The paper**: https://www.nber.org/papers/w36003 (DOI 10.3386/w36003). The authors published no code and no data for it. Section 2 of the
  report lists the places searched.
- **Firm characteristics, monthly transaction records, monthly operating records and AI-use records**: proprietary records of an e-commerce
  platform that the paper does not name, used by the authors under a data-use agreement. Not public; access would have to be arranged with the
  authors and the platform.

## Running

Python 3 with numpy, pandas and scipy. From `improved/`:

    python3 code/run_all.py <folder with the four files>   # set the column names in code/settings.json first
    python3 test/make_fake.py test/fake40k                 # made-up files of the same shape, about 50 MB
    python3 test/run_tests.py                              # the tests, on the made-up files
    python3 test/plant.py                                  # planted errors: each must fail a test
