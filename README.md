# Dynamic Adaptive Regression (DAR)
### An Adaptive Regression System for Sales Forecasting

**Robotics Semester Project**

Dynamic Adaptive Regression (DAR) is a research-oriented sales forecasting system designed to learn continuously as new sales observations arrive. Instead of relying on one fixed regression model, DAR combines adaptive regression, pattern memory, GraphSAGE-based graph learning, and a Q-learning controller to decide how its predictions should be updated over time.

The project explores whether relationships between similar sales series and reinforcement-learning-driven adaptation can improve forecasting under changing demand patterns and concept drift.

> **Project scope:** The dataset is synthetic and contains 50 retail time series. The seven Jupyter notebooks serve as the experiment record, while reusable implementations are organized in `src/`.

---

## Project information

| Field | Details |
|---|---|
| Project title | Dynamic Adaptive Regression (DAR) |
| Project type | Robotics Semester Project |
| Domain | Machine Learning, Adaptive Systems, Sales Forecasting |
| Dataset | Synthetic multi-series retail sales dataset |
| Dataset size | 50,000 rows |
| Number of series | 50 (10 stores × 5 products) |
| Main technologies | Python, Jupyter Notebook, GraphSAGE, Q-learning, Regression |
| Project supervisor | Mr. Muzammil ur Rehman |
| Institution / Department | The Islamia University of Bahawalpur, Artificial Intelligence |
| Semester / Academic year | 7th, 2023-2027 |

### Project members

| No. | Student name | Registration / Roll number | Contribution |
|---:|---|---|---|
| 1 | Zohaib Sattar | f23barin1m01229 | Group leader; developed the complete DAR system. |
| 2 | Noor ul Ain | f23barin1m01xxx | Developed the Gradio dashboard. |
| 3 | Afifa Khan | f23barin1m01xxx | Dataset analysis and exploratory data analysis. |
| 4 | Rukhshan Shahid | f23barin1m01061 | Baseline model research and performance evaluation. |
| 5 | Abdul Hadi | f23barin1m01xxx | GraphSAGE research and graph component testing. |
| 6 | Muhammad Hanzla | f23barin1m01089 | Q-learning research, experiment analysis and documentation. |

---

## Project summary

Traditional regression models generally learn a fixed relationship between input features and a target variable. However, retail demand can change because of promotions, holidays, recurring weekly or annual patterns, sudden increases or decreases, and other shifts in sales behaviour.

DAR investigates an adaptive approach in which the forecasting system:

1. Maintains an online regression model for each sales series.
2. Uses pattern memory to obtain a starting point from historically similar series.
3. Builds a graph connecting similar sales series.
4. Uses GraphSAGE to learn an embedding for each series from its graph neighbourhood.
5. Uses a Q-learning controller to select an adaptation action.
6. Predicts incoming sales, observes the actual value, evaluates the error, and updates the model.

The intended feedback loop is:

```text
Historical Sales Data
        |
        v
Data Preprocessing & Feature Engineering
        |
        v
Series Graph Construction
        |
        v
GraphSAGE Embeddings ------> Pattern Memory
        |                         |
        +------------+------------+
                     |
                     v
             Adaptive Regression
                     |
                     v
              Sales Prediction
                     |
                     v
             Observe Actual Sales
                     |
                     v
              Calculate Error
                     |
                     v
             Q-Learning Controller
                     |
                     v
             Select Adaptation Action
                     |
                     +------> Update / Retain Model
```

The system is evaluated against traditional regression baselines and DAR ablation variants to understand which components contribute to forecasting performance.

## Objectives

- Develop an adaptive regression approach for multiple retail sales series.
- Explore online learning as new sales observations become available.
- Identify similarities between sales series through graph construction.
- Generate series representations using GraphSAGE.
- Use pattern memory to transfer useful information between similar series.
- Apply Q-learning to select model adaptation actions.
- Evaluate forecasting performance using regression metrics and ablation experiments.
- Study model behaviour when sales patterns change over time.

## System components

| Component | Purpose |
|---|---|
| Adaptive regression | Maintains and updates an online regression model for each series. |
| Pattern memory | Reuses information from series with similar historical patterns. |
| Graph construction | Connects similar sales series into a graph. |
| GraphSAGE | Learns a 32-dimensional embedding for each series using neighbouring nodes. |
| Concept drift | Supports the handling and analysis of changing sales behaviour. |
| Q-learning controller | Selects among seven actions to control model adaptation. |
| Evaluation | Measures forecasting performance and compares models. |
| Visualization and dashboard | Presents predictions, metrics, and experiment results. |

### Adaptation workflow

At each prediction step, DAR follows a prequential workflow:

1. Generate a prediction using the current model.
2. Receive the actual sales observation.
3. Calculate the prediction error.
4. Evaluate the current state and choose an action through the controller.
5. Retain or adapt the model according to the selected action.
6. Continue to the next observation.

The controller has 162 states and seven available actions. Its action set includes retaining the current model, updating, switching models, and delaying adaptation.

---

## Dataset overview

The project uses the checked-in synthetic dataset:

`data/adaptive_regression_sales_50000.csv`

| Dataset property | Value |
|---|---:|
| Total rows | 50,000 |
| Columns | 30 |
| Retail series | 50 |
| Stores | 10 |
| Products per store | 5 |
| Days per series | 1,000 |
| Date range | 1 January 2023 – 26 September 2025 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Target variable | `sales_units` |
| Mean sales | 123 |
| Median sales | 112 |
| Maximum sales | 616 |
| Pattern types | 14 |

The data represents multiple retail demand patterns, including holiday, promotion, recurring weekly/annual, sudden increase, sudden decrease, and drift-related behaviour.

The dataset is synthetic and is intended for research and software experimentation. It should not be interpreted as real-world retail sales data.

## Project structure

```text
DAR_Project/
├── app.py
├── data/
│   └── adaptive_regression_sales_50000.csv
├── notebooks/
│   ├── 01_dataset_analysis.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_gnn_module.ipynb
│   ├── 05_q_learning_controller.ipynb
│   ├── 06_adaptive_regression.ipynb
│   └── 07_complete_dar_experiments.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── graph_builder.py
│   ├── gnn_model.py
│   ├── concept_drift.py
│   ├── pattern_memory.py
│   ├── q_learning_controller.py
│   ├── adaptive_regression.py
│   ├── dashboard.py
│   ├── online_learning.py
│   ├── evaluation.py
│   └── visualization.py
├── models/
│   ├── gnn/
│   ├── reinforcement_learning/
│   └── regression/
├── artifacts/
│   ├── graphs/
│   ├── embeddings/
│   ├── pattern_memory/
│   ├── scalers/
│   └── encoders/
├── results/
│   ├── metrics/
│   ├── predictions/
│   ├── plots/
│   └── experiments/
├── configs/
├── tests/
├── requirements.txt
└── README.md
```

The graph checkpoint is stored in `models/gnn/`, the Q-table in `models/reinforcement_learning/`, and the preprocessing bundle in `artifacts/scalers/`. Saved summaries, predictions, plots, and experiment traces are grouped under `results/`.

Existing notebook paths such as `artifacts/03_predictions.npz` remain available as compatibility hard links to the organized files.

---

## Experimental setup

The dataset is split chronologically to preserve the time-series forecasting setting.

| Split | Rows | Percentage |
|---|---:|---:|
| Training | 35,000 | 70% |
| Validation | 7,500 | 15% |
| Testing | 7,500 | 15% |
| **Total** | **50,000** | **100%** |

The split is performed in time order per series. DAR uses prequential prediction on the test stream: it predicts an observation before using the newly observed actual value for subsequent adaptation.

### Evaluation metrics

The project reports regression metrics including:

- **RMSE (Root Mean Squared Error):** Measures the square root of average squared prediction errors. Lower is better.
- **MAE (Mean Absolute Error):** Measures the average absolute difference between predictions and actual values. Lower is better.
- **R² (Coefficient of Determination):** Measures how much variation is explained by the model. Higher is generally better.

---

## Results and performance

The following results are taken from the project's experiment presentation and saved experiment summary.

### Baseline model comparison

Gradient Boosting achieved the lowest test RMSE among the reported traditional and online baselines.

| Model | Test RMSE |
|---|---:|
| Gradient Boosting | **18.84** |
| Random Forest | 20.18 |
| XGBoost | 20.42 |
| Lasso | 21.69 |
| Ridge | 21.69 |
| Online Linear | 22.15 |
| Linear Regression | 22.24 |
| Polynomial Regression | 22.94 |

#### Baseline RMSE graph

Lower RMSE indicates better predictive performance.

```mermaid
xychart-beta
    title "Baseline model comparison — Test RMSE"
    x-axis ["GB", "RF", "XGB", "Lasso", "Ridge", "Online", "Linear", "Poly"]
    y-axis "RMSE" 0 --> 25
    bar [18.84, 20.18, 20.42, 21.69, 21.69, 22.15, 22.24, 22.94]
```

### DAR and ablation comparison

Ablation experiments compare the full system with versions in which selected components are removed.

| Model | Test RMSE |
|---|---:|
| Gradient Boosting | **18.84** |
| DAR without Q-learning | 19.05 |
| Random Forest | 20.18 |
| XGBoost | 20.42 |
| Online Linear | 22.15 |
| DAR without pattern memory | 22.40 |
| DAR without GNN | 27.04 |
| Full DAR | 33.32 |

#### DAR ablation RMSE graph

```mermaid
xychart-beta
    title "DAR component comparison — Test RMSE"
    x-axis ["GB", "No Q", "RF", "XGB", "Online", "No Pattern", "No GNN", "Full DAR"]
    y-axis "RMSE" 0 --> 35
    bar [18.84, 19.05, 20.18, 20.42, 22.15, 22.40, 27.04, 33.32]
```

The DAR version without Q-learning achieved an RMSE of 19.05, close to the Gradient Boosting baseline at 18.84. The full DAR configuration achieved an RMSE of 33.32, indicating that combining all components did not improve overall test performance in the current experiment.

### Graph learning results

| Graph property | Result |
|---|---:|
| Nodes | 50 |
| Directed edges | 850 |
| Average degree | 17 |
| Pattern classes | 14 |
| Input features per series | 99 |
| Embedding dimensions | 32 |
| Reported training-node classification accuracy | 100% |

Each node represents one sales series. Similar series are connected to neighbouring nodes, and GraphSAGE generates a 32-dimensional embedding for each series.

**Important:** The reported 100% accuracy applies to the 50 nodes used for training. It is not evidence of generalization to unseen series.

### Pattern-level findings

The presentation reports that DAR outperformed the online linear comparison on five of the fourteen pattern types, with error reductions of up to 32%. It performed worse on the other nine patterns, with the largest difficulties reported for sudden decrease and drift patterns.

For the five pattern categories shown in the presentation, the reported MAE values are:

| Pattern | DAR MAE | Online Linear MAE |
|---|---:|---:|
| Holiday | 8.35 | 12.11 |
| Promotion | 15.85 | 23.19 |
| Weekly / annual | 8.76 | 12.04 |
| Sudden increase | 8.68 | 10.26 |
| Rare | 8.83 | 9.14 |

```mermaid
xychart-beta
    title "Pattern-level MAE comparison"
    x-axis ["Holiday", "Promotion", "Weekly/annual", "Sudden increase", "Rare"]
    y-axis "MAE" 0 --> 25
    bar [8.35, 15.85, 8.76, 8.68, 8.83]
    bar [12.11, 23.19, 12.04, 10.26, 9.14]
```

The first bar series represents DAR and the second represents Online Linear. Lower MAE is better.

### Key findings

**What worked**

- DAR without Q-learning achieved an RMSE of 19.05, close to the best baseline's 18.84.
- DAR improved on the online linear comparison for five of the fourteen pattern types.
- Pattern memory and graph-based representations provide an experimental framework for sharing information between related series.

**What needs improvement**

- Full DAR achieved a higher error than the best baseline.
- The controller, pattern model, and GNN did not produce a beneficial combined result in the current configuration.
- Sudden decrease and drift patterns remain challenging.
- The controller was trained on test-period errors, which introduces test-data leakage and means the full DAR result should not be treated as an unbiased final test evaluation.

**Future improvements**

1. Train and tune the Q-learning controller using training and validation data, not test-period errors.
2. Review and redesign the controller reward function.
3. Add safeguards to prevent harmful model switching.
4. Evaluate GNN embeddings on genuinely unseen series or a suitable held-out setup.
5. Re-run the final test evaluation after all model and controller decisions are fixed.
6. Investigate why individual components and their combination behave differently across pattern types.

---

## Setup

Use Python 3.10 or newer. From the project root:

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate

python -m pip install -r requirements.txt
```

The checked-in CSV is the original 50,000-row dataset. It is not regenerated during setup.

## Gradio results dashboard

The dashboard compares saved traditional and online baseline predictions with the full DAR result and its ablations on the same test split.

It includes:

- RMSE leaderboard.
- Side-by-side metric tables.
- Interactive actual-versus-predicted charts.
- Per-series selection.
- Daily error trends.
- Light/dark display mode.

The dashboard reads saved files and does not train or modify models.

Start it from the project root:

```bash
python app.py
```

Open the local URL printed by Gradio.

## Run notebooks

Launch Jupyter from the project root so relative paths resolve correctly:

```bash
jupyter lab
```

Run notebooks in sequence because later experiments load outputs from earlier stages.

| Notebook | Description |
|---|---|
| `01_dataset_analysis.ipynb` | Dataset validation and summary. |
| `02_eda.ipynb` | Exploratory data analysis. |
| `03_baseline_models.ipynb` | Regression baselines and saved predictions. |
| `04_gnn_module.ipynb` | Series graph and GraphSAGE embeddings. |
| `05_q_learning_controller.ipynb` | Controller state, reward, and Q-table. |
| `06_adaptive_regression.ipynb` | Adaptive regression evaluation. |
| `07_complete_dar_experiments.ipynb` | Full DAR and ablation experiments. |

The notebooks import shared routines from `src/`. Each notebook detects whether it was launched from the project root or from `notebooks/`, adds the project root to `sys.path`, and resolves the dataset, artifacts, and results from that root.

Existing notebook explanations and outputs are retained. Running a notebook may refresh files it already writes.

## Import modules

Run Python from the project root to import the project package:

```python
from src.preprocessing import make_chrono_split, prepare_feature_matrices
from src.graph_builder import build_series_graph
from src.gnn_model import GraphSAGE
from src.q_learning_controller import QLearningController
from src.adaptive_regression import SeriesModel, run_dar_engine
from src.evaluation import compute_metrics
```

Precomputed lag and rolling columns are part of the checked-in CSV. `src.feature_engineering` identifies these columns and selects model inputs; it does not regenerate the dataset.

## Tests

Run the unit suite from the project root:

```bash
python -m pytest
```

Tests cover:

- Chronological splitting and temporal feature discovery.
- Graph construction.
- Q-learning action selection.
- Pattern priors.
- Adaptive prediction and update.
- GNN state save/load.

## Research protocol and saved results

The experiment split is chronological per series (70% train, 15% validation, 15% test). DAR uses prequential prediction on the test stream.

Saved summary files include the original experiment metrics and ablations. See:

- `results/metrics/`
- `results/predictions/`
- `results/plots/`
- `results/experiments/`

The presentation reports 7,500 test rows, Gradient Boosting RMSE of approximately 18.84, and full DAR RMSE of approximately 33.32.

For reproducibility, use the notebooks in sequence and retain the same chronological split when comparing model variants.

---

## Technologies

- **Python** — Core implementation and experiment execution.
- **Pandas / NumPy** — Dataset processing and numerical operations.
- **Scikit-learn** — Regression baselines, preprocessing, and evaluation.
- **GraphSAGE** — Learning representations from the graph of related sales series.
- **Q-learning** — Selecting model adaptation actions.
- **Jupyter Notebook** — Experiment development and documentation.
- **Gradio** — Interactive results dashboard.
- **Matplotlib / visualization tools** — Exploratory analysis and result visualization.

Refer to `requirements.txt` for the project's exact Python dependencies.

## Acknowledgement

This project was developed as a semester research project to explore adaptive learning, graph-based representation learning, and reinforcement learning for multi-series sales forecasting.

---

**Note:** Replace the bracketed project member, supervisor, institution, and semester fields with the confirmed academic details before submitting or publishing the repository.
