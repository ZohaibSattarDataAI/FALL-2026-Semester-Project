# Dynamic Adaptive Regression (DAR)
### An Adaptive Regression System for Sales Forecasting

<p align="center">
  <strong>Robotics Semester Project · Machine Learning · Graph Neural Networks · Reinforcement Learning</strong>
</p>

<p align="center">
  A research-oriented sales forecasting system that combines adaptive regression, pattern memory, GraphSAGE-based graph learning, and a Q-learning controller to study how forecasting models respond to changing retail demand.
</p>

---

## Table of Contents

- [Project Overview](#project-overview)
- [Project Information](#project-information)
- [Project Team](#project-team)
- [System Architecture](#system-architecture)
- [Project Visualizations](#project-visualizations)
- [Dataset](#dataset)
- [System Components](#system-components)
- [Experimental Setup](#experimental-setup)
- [Results and Performance](#results-and-performance)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running the Dashboard](#running-the-dashboard)
- [Running the Notebooks](#running-the-notebooks)
- [Using the Python Modules](#using-the-python-modules)
- [Testing](#testing)
- [Limitations and Future Work](#limitations-and-future-work)
- [Technologies](#technologies)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

**Dynamic Adaptive Regression (DAR)** is a research-oriented machine learning system designed to forecast sales across multiple retail time series while studying how models can adapt to changing demand behaviour.

Traditional regression models generally learn a fixed relationship between input features and a target variable. Retail demand, however, can change due to promotions, holidays, recurring seasonal behaviour, sudden increases or decreases, and concept drift.

DAR explores an adaptive approach in which the forecasting system:

1. Maintains an online regression model for each sales series.
2. Uses pattern memory to obtain useful information from historically similar series.
3. Builds a graph connecting similar sales series.
4. Uses GraphSAGE to learn an embedding for each series from its graph neighbourhood.
5. Uses a Q-learning controller to select a model adaptation action.
6. Predicts incoming sales, observes the actual value, evaluates the error, and updates or retains the model.

### Key Features

- **Adaptive Regression:** Maintains and updates an online regression model for each sales series.
- **Pattern Memory:** Reuses information from series with similar historical patterns.
- **Graph Neural Networks:** Uses GraphSAGE to learn representations of relationships between sales series.
- **Concept Drift Analysis:** Supports the analysis of changing demand behaviour.
- **Q-Learning Controller:** Selects among adaptation actions based on the current forecasting state.
- **Online Learning:** Follows a sequential predict-observe-update workflow.
- **Interactive Dashboard:** Presents saved predictions, metrics, and experimental comparisons.

---

## Project Information

| Field | Details |
|---|---|
| Project Title | Dynamic Adaptive Regression (DAR) |
| Project Type | Robotics Semester Project |
| Domain | Machine Learning, Adaptive Systems, Sales Forecasting |
| Dataset | Synthetic Multi-Series Retail Sales Dataset |
| Dataset Size | 50,000 rows |
| Number of Series | 50 (10 stores × 5 products) |
| Main Technologies | Python, Jupyter Notebook, GraphSAGE, Q-Learning, Regression |
| Supervisor | Mr. Muzammil ur Rehman |
| Institution | The Islamia University of Bahawalpur |
| Department | Artificial Intelligence |
| Semester / Academic Year | 7th, 2023–2027 |

---

## Project Team

This project was developed collaboratively by six students from the Department of Artificial Intelligence, The Islamia University of Bahawalpur.

| No. | Student Name | Registration / Roll Number | Contribution |
|---:|---|---|---|
| 1 | Zohaib Sattar | f23barin1m01229 | Group leader; developed the DAR system. |
| 2 | Noor ul Ain | f23barin1m01xxx | Developed the Gradio dashboard. |
| 3 | Afifa Khan | f23barin1m01xxx | Dataset analysis and exploratory data analysis. |
| 4 | Rukhshan Shahid | f23barin1m01061 | Baseline model research and performance evaluation. |
| 5 | Abdul Hadi | f23barin1m01xxx | GraphSAGE research and graph component testing. |
| 6 | Muhammad Hanzla | f23barin1m01089 | Q-learning research, experiment analysis, and documentation. |

> **Before publishing:** Replace the masked registration numbers (`xxx`) with the confirmed registration numbers.

---

## System Architecture

DAR combines graph representations, pattern memory, adaptive regression, and reinforcement learning in a feedback-based forecasting workflow.

```mermaid
flowchart TD
    A[Historical Sales Data] --> B[Preprocessing and Feature Engineering]
    B --> C[Series Graph Construction]
    C --> D[GraphSAGE]
    D --> E[Node Embeddings]
    E --> F[Pattern Memory]
    F --> G[Adaptive Regression]
    G --> H[Sales Prediction]
    H --> I[Observe Actual Sales]
    I --> J[Calculate Prediction Error]
    J --> K[Q-Learning Controller]
    K --> L[Select Adaptation Action]
    L --> M{Decision}
    M -->|Keep or Delay| G
    M -->|Update or Switch| G
```

### Adaptation Workflow

At each prediction step, DAR follows a prequential workflow:

1. Generate a prediction using the current model.
2. Receive the actual sales observation.
3. Calculate the prediction error.
4. Evaluate the current state and select an action through the controller.
5. Retain or adapt the model according to the selected action.
6. Continue to the next observation.

The controller has **162 states** and **seven available actions**.

---

## Project Visualizations

The following charts are generated from the project's experiments and illustrate the dataset, graph representations, sales behaviour, and adaptation decisions.

### 1. GraphSAGE Node Embeddings

PCA-based two-dimensional projection of the 50 sales-series embeddings, coloured according to their pattern types.

![GNN node embeddings coloured by pattern type](images/gnn_node_embeddings.webp)

### 2. Sales Units Distribution

Distribution of daily sales units across the synthetic retail dataset.

![Sales units distribution](images/sales_units_distribution.webp)

### 3. Sales Trends Over Time

Daily mean and total sales aggregated across all 50 retail series, together with their respective 30-day rolling averages.

![Daily mean and total sales trends](images/sales_trends_over_time.webp)

### 4. Q-Learning Controller Decisions

Distribution of actions selected by the Q-learning controller during the test experiment.

![Q-learning controller action distribution](images/q_learning_actions_distribution.webp)

### 5. Adaptive Regression Timeline

Actual sales compared with DAR predictions for a sample series labelled `S10_P05` with the `temp_demand_shock` pattern. The lower plot shows the adaptation actions executed over time.

![DAR prediction and adaptation action timeline](images/dar_adaptation_timeline.webp)

---

## Dataset

The project uses the checked-in synthetic dataset:

`data/adaptive_regression_sales_50000.csv`

| Dataset Property | Value |
|---|---:|
| Total Rows | 50,000 |
| Columns | 30 |
| Retail Series | 50 |
| Stores | 10 |
| Products per Store | 5 |
| Days per Series | 1,000 |
| Date Range | 1 January 2023 – 26 September 2025 |
| Missing Values | 0 |
| Duplicate Rows | 0 |
| Target Variable | `sales_units` |
| Mean Sales | 123 |
| Median Sales | 112 |
| Maximum Sales | 616 |
| Pattern Types | 14 |

The dataset represents multiple retail demand patterns, including holiday-driven, promotion-driven, recurring weekly and annual patterns, sudden increases and decreases, stable seasonal behaviour, and drift-related behaviour.

> **Dataset note:** The data is synthetic and intended for research and software experimentation. It should not be interpreted as real-world retail sales data.

---

## System Components

| Component | Purpose |
|---|---|
| Adaptive Regression | Maintains and updates an online regression model for each series. |
| Pattern Memory | Reuses information from historically similar sales series. |
| Graph Construction | Connects similar sales series into a graph. |
| GraphSAGE | Learns a 32-dimensional embedding for each series using neighbouring nodes. |
| Concept Drift | Supports the handling and analysis of changing sales behaviour. |
| Q-Learning Controller | Selects among seven actions to control model adaptation. |
| Evaluation | Measures forecasting performance and compares model variants. |
| Visualization and Dashboard | Presents predictions, metrics, and experiment results. |

### Q-Learning Actions

The controller's action set includes:

1. `keep_current`
2. `update_coefficients`
3. `adjust_slope_intercept`
4. `update_local_region`
5. `change_fitting_strategy`
6. `pattern_specific_model`
7. `delay_learning`

---

## Experimental Setup

The dataset is split chronologically to preserve the time-series forecasting setting.

### Data Split

| Split | Rows | Percentage |
|---|---:|---:|
| Training | 35,000 | 70% |
| Validation | 7,500 | 15% |
| Testing | 7,500 | 15% |
| **Total** | **50,000** | **100%** |

The split is performed in time order per series. DAR uses prequential prediction on the test stream: it predicts an observation before using the newly observed actual value for subsequent adaptation.

### Evaluation Metrics

- **RMSE (Root Mean Squared Error):** Measures the square root of average squared prediction errors. Lower is better.
- **MAE (Mean Absolute Error):** Measures the average absolute difference between predictions and actual values. Lower is better.
- **R² (Coefficient of Determination):** Measures how much variation is explained by the model. Higher is generally better.

---

## Results and Performance

The reported experiments compare traditional regression baselines, online learning, DAR, and DAR ablation variants.

### 1. Baseline Model Comparison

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

### 2. DAR and Ablation Comparison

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

The DAR version without Q-learning achieved an RMSE of 19.05, close to the Gradient Boosting baseline at 18.84. The full DAR configuration achieved an RMSE of 33.32, indicating that combining all components did not improve overall test performance in the current experiment.

### 3. Graph Learning Results

| Graph Property | Result |
|---|---:|
| Nodes | 50 |
| Directed Edges | 850 |
| Average Degree | 17 |
| Pattern Classes | 14 |
| Input Features per Series | 99 |
| Embedding Dimensions | 32 |
| Reported Training-Node Classification Accuracy | 100% |

Each node represents one sales series. Similar series are connected to neighbouring nodes, and GraphSAGE generates a 32-dimensional embedding for each series.

> **Important:** The reported 100% accuracy applies to the 50 nodes used for training. It is not evidence of generalization to unseen series.

### 4. Pattern-Level Findings

The experiments report that DAR outperformed the online linear comparison on five of the fourteen pattern types, with error reductions of up to 32%. It performed worse on the other nine patterns, with the largest difficulties reported for sudden decrease and drift patterns.

| Pattern | DAR MAE | Online Linear MAE |
|---|---:|---:|
| Holiday | 8.35 | 12.11 |
| Promotion | 15.85 | 23.19 |
| Weekly / Annual | 8.76 | 12.04 |
| Sudden Increase | 8.68 | 10.26 |
| Rare | 8.83 | 9.14 |

### Key Findings

**What worked**

- DAR without Q-learning achieved an RMSE of 19.05, close to the best baseline's 18.84.
- DAR improved on the online linear comparison for five of the fourteen pattern types.
- Pattern memory and graph-based representations provide an experimental framework for sharing information between related series.

**What needs improvement**

- Full DAR achieved a higher error than the best baseline.
- The controller, pattern model, and GNN did not produce a beneficial combined result in the current configuration.
- Sudden decrease and drift patterns remain challenging.
- The controller was trained on test-period errors, which introduces test-data leakage. The full DAR result should therefore not be treated as an unbiased final test evaluation.

---

## Project Structure

```text
DAR_Project/
├── app.py
├── README.md
├── requirements.txt
│
├── data/
│   └── adaptive_regression_sales_50000.csv
│
├── images/
│   ├── gnn_node_embeddings.webp
│   ├── sales_units_distribution.webp
│   ├── sales_trends_over_time.webp
│   ├── q_learning_actions_distribution.webp
│   └── dar_adaptation_timeline.webp
│
├── notebooks/
│   ├── 01_dataset_analysis.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_gnn_module.ipynb
│   ├── 05_q_learning_controller.ipynb
│   ├── 06_adaptive_regression.ipynb
│   └── 07_complete_dar_experiments.ipynb
│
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
│
├── models/
│   ├── gnn/
│   ├── reinforcement_learning/
│   └── regression/
│
├── artifacts/
│   ├── graphs/
│   ├── embeddings/
│   ├── pattern_memory/
│   ├── scalers/
│   └── encoders/
│
├── results/
│   ├── metrics/
│   ├── predictions/
│   ├── plots/
│   └── experiments/
│
├── configs/
└── tests/
```

The graph checkpoint is stored in `models/gnn/`, the Q-table in `models/reinforcement_learning/`, and the preprocessing bundle in `artifacts/scalers/`. Saved summaries, predictions, plots, and experiment traces are grouped under `results/`.

---

## Installation

### Prerequisites

- Python 3.10 or newer
- pip
- Git
- JupyterLab or Jupyter Notebook (optional, for running experiments)

### 1. Clone the Repository

```bash
git clone <repository-url>
cd DAR_Project
```

Replace `<repository-url>` with the URL of your Git repository.

### 2. Create a Virtual Environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The checked-in CSV is the original 50,000-row dataset and is not regenerated during setup.

---

## Running the Dashboard

The project includes a Gradio dashboard for exploring saved experimental results.

Dashboard features include:

- RMSE model leaderboard.
- Side-by-side evaluation metric tables.
- Interactive actual-versus-predicted charts.
- Per-series selection.
- Daily error trends.
- Light and dark display modes.

Start the dashboard from the project root:

```bash
python app.py
```

Open the local URL printed by Gradio in your browser.

> The dashboard reads saved files and does not train or modify models.

---

## Running the Notebooks

Launch JupyterLab from the project root so relative paths resolve correctly:

```bash
jupyter lab
```

Run the notebooks in sequence because later experiments load outputs from earlier stages.

| Notebook | Description |
|---|---|
| `01_dataset_analysis.ipynb` | Dataset validation and summary. |
| `02_eda.ipynb` | Exploratory data analysis. |
| `03_baseline_models.ipynb` | Regression baselines and saved predictions. |
| `04_gnn_module.ipynb` | Series graph and GraphSAGE embeddings. |
| `05_q_learning_controller.ipynb` | Controller state, reward, and Q-table. |
| `06_adaptive_regression.ipynb` | Adaptive regression evaluation. |
| `07_complete_dar_experiments.ipynb` | Full DAR and ablation experiments. |

The notebooks import shared routines from `src/`. Existing notebook explanations and outputs are retained; running a notebook may refresh files it already writes.

---

## Using the Python Modules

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

---

## Testing

Run the unit test suite from the project root:

```bash
python -m pytest
```

Tests cover:

- Chronological splitting and temporal feature discovery.
- Graph construction.
- Q-learning action selection.
- Pattern priors.
- Adaptive prediction and update.
- GNN state save and load.

---

## Limitations and Future Work

The current experiments highlight several areas for further research.

### Current Limitations

- Full DAR does not outperform the best reported traditional regression baseline.
- The controller, pattern model, and GNN require further optimization as a combined system.
- Sudden decrease and drift-related patterns remain challenging.
- The reported GNN training-node accuracy does not establish generalization to unseen series.
- The controller was trained using test-period errors, introducing test-data leakage and limiting the validity of the full DAR test result as an unbiased final evaluation.

### Future Improvements

1. Train and tune the Q-learning controller using training and validation data, not test-period errors.
2. Review and redesign the controller reward function.
3. Add safeguards to prevent harmful model switching.
4. Evaluate GNN embeddings on genuinely unseen series or a suitable held-out setup.
5. Re-run the final test evaluation after all model and controller decisions are fixed.
6. Investigate why individual components and their combination behave differently across pattern types.

---

## Technologies

- **Python** — Core implementation.
- **Pandas / NumPy** — Dataset processing and numerical operations.
- **Scikit-learn** — Regression baselines, preprocessing, and evaluation.
- **GraphSAGE** — Learning representations from the graph of related sales series.
- **Q-Learning** — Selecting model adaptation actions.
- **Jupyter Notebook** — Experiment development and documentation.
- **Gradio** — Interactive results dashboard.
- **Matplotlib** — Exploratory analysis and result visualization.
- **Pytest** — Unit testing.

Refer to `requirements.txt` for the project's exact Python dependencies.

---

## Acknowledgements

This project was developed as a semester research project to explore adaptive learning, graph-based representation learning, and reinforcement learning for multi-series sales forecasting.

We would like to acknowledge our project supervisor, **Mr. Muzammil ur Rehman**, for his guidance and support throughout the project.

---

<p align="center">
  <strong>Dynamic Adaptive Regression (DAR)</strong><br>
  Adaptive Learning for Changing Retail Demand
</p>
