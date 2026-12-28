# ALT-F4 | Project 2 — Exoplanet Classification Pipeline

Project 2 uses the cleaned dataset from [Project 1](https://github.com/AshesReformed/altf4-exoplanet-ml-pipeline) to train and evaluate a scikit-learn model that classifies exoplanets by size.

**Dashboard:** Deploy this repository to Vercel.  
**Repository:** Add your Project 2 GitHub URL here.

## Classification rule

- `small_size`: radius below 2.0 Earth radii (`1`).
- `larger_size`: radius of 2.0 Earth radii or above (`0`).

These are size categories and do not confirm planetary composition. Radius is excluded from model inputs because it defines the target.

## Pipeline

1. Load transit planets from the Project 1 SQLite database.
2. Prepare features, labels and host-star groups.
3. Split data by host star.
4. Impute missing values and scale features in a scikit-learn pipeline.
5. Compare Logistic Regression and Random Forest with GridSearchCV.
6. Evaluate the selected model on the held-out test set.
7. Save the model, metrics, reports and plots.

## Project structure

```text
api/                 Vercel prediction API
data/                Project 1 SQLite database
models/              Trained model and metadata
outputs/             Metrics, reports and plots
public/              Project dashboard
src/                 Data, model, training and evaluation code
tests/               Automated tests
run_project.py       Training entry point
requirements.txt     Python dependencies
vercel.json          Vercel configuration
README.md
```

## Run locally

```bash
python -m venv .venv
```

**Windows**
```bash
.venv\\Scripts\\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
python run_project.py
python -m unittest discover -s tests -v
```

Run the dashboard locally with `python api/index.py`.

## Results

Test accuracy: **0.773** · Small-size F1: **0.690** · ROC-AUC: **0.857**.


## Data source

[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) — `pscomppars` table, prepared in Project 1.

**Team ALT-F4 | Programming for Artificial Intelligence (P4AI)**
