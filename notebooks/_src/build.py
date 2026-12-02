"""Build and execute the five notebooks: each is a single code cell whose source
is [title comment] + [shared header] + [experiment body]. Run from notebooks/."""
import os
import sys
import nbformat
from nbformat.v4 import new_notebook, new_code_cell
from nbconvert.preprocessors import ExecutePreprocessor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)  # notebooks/

TITLES = {
    "01_data_prep": "01_data_prep.ipynb  —  load five public datasets, preprocess, summarize",
    "02_predictive_validity": "02_predictive_validity.ipynb  —  does IGSI-D track downstream test AUC?",
    "03_imbalance_robustness": "03_imbalance_robustness.ipynb  —  refit-inclusive stability under class imbalance",
    "04_monotone_invariance": "04_monotone_invariance.ipynb  —  invariance to per-coordinate monotone transforms",
    "05_overlap_vs_wasserstein": "05_overlap_vs_wasserstein.ipynb  —  isolated overlap vs Wasserstein comparison",
}
ORDER = ["01_data_prep", "02_predictive_validity", "03_imbalance_robustness",
         "04_monotone_invariance", "05_overlap_vs_wasserstein"]

with open(os.path.join(HERE, "_header.py")) as f:
    header = f.read()

SEL = sys.argv[1:] or ORDER
for stem in [s for s in ORDER if s in SEL]:
    body_file = {
        "01_data_prep": "nb01.py", "02_predictive_validity": "nb02.py",
        "03_imbalance_robustness": "nb03.py", "04_monotone_invariance": "nb04.py",
        "05_overlap_vs_wasserstein": "nb05.py",
    }[stem]
    with open(os.path.join(HERE, body_file)) as f:
        body = f.read()
    title = "# " + TITLES[stem] + "\n\n"
    source = title + header.rstrip() + "\n\n\n" + body.strip() + "\n"
    nb = new_notebook(cells=[new_code_cell(source)])
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python",
                                 "name": "python3"}
    path = os.path.join(OUT, stem + ".ipynb")
    ep = ExecutePreprocessor(timeout=1800, kernel_name="python3")
    ep.preprocess(nb, {"metadata": {"path": OUT}})
    with open(path, "w") as f:
        nbformat.write(nb, f)
    print("built:", stem)
