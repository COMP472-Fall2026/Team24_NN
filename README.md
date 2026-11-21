# Team24_NN
- Elion Abdyli 40132982
- Constantinos Korres 40264869
- Angad Singh 40285566
# usage
```
uv run scripts/bronze.py
```
# architecture
## data pipeline
```mermaid
flowchart LR
    subgraph BRONZE["Bronze<br/>csv"]
        c1["image_train.csv"]
        c2["image_test.csv"]
        c5["sample_submission.csv"]
        c3["sentiment_train.csv"]
        c4["sentiment_test.csv"]
    end

    subgraph SILVER["Silver<br/>duckdb"]
        b1["img_train"]
        b2["img_test"]
        b5["sample_submission"]
        b3["txt_train"]
        b4["txt_test"]
    end

    subgraph ML["Machine Learning"]
        subgraph IMG["image task"]
            direction TB
            m1a["supervised"]
            m1b["unsupervised"]
            m1a ~~~ m1b
        end
        subgraph TXT["text task"]
            direction TB
            m2a["supervised"]
            m2b["unsupervised"]
            m2a ~~~ m2b
        end
    end

    subgraph GOLD["Gold<br/>results"]
        g2["img_y_test"]
        g2s["img_grid_search_results"]
        g2u["img_unsupervised_results"]
        g1["txt_y_test"]
        g1s["txt_grid_search_results"]
        g1u["txt_unsupervised_results"]
    end

    subgraph SUB["Submission<br/>duckdb"]
        o1["submission"]
    end

    subgraph EXP["Export<br/>csv"]
        o2["submission.csv"]
    end

    c1 --> b1
    c2 --> b2
    c5 --> b5
    c3 --> b3
    c4 --> b4

    b1 & b2 --> IMG
    b3 & b4 --> TXT

    IMG --> g2 & g2s & g2u
    TXT --> g1 & g1s & g1u

    g1 & g2 --> o1
    o1 --> o2
```



## ml pipeline
```mermaid
flowchart LR
    Data["X, y"] --> CV["StratifiedKFold<br/>n_splits=5, shuffle=True, random_state=seed()"]
    CV --> Fold["StratifiedKFold.split<br/>train / validation indices"]
    Fold --> Scale["Pipeline: StandardScaler<br/>fit on train fold only"]

    subgraph Baselines
        Mode["DummyClassifier<br/>most_frequent"]
        Rand["DummyClassifier<br/>uniform"]
        GS_LR["GridSearchCV"] --> LogReg["LogisticRegression"]
    end

    subgraph Reference["sklearn reference"]
        GS_SKNN["GridSearchCV"] --> SKLKNN
        GS_STree["GridSearchCV"] --> SKLTree
        GS_SForest["GridSearchCV"] --> SKLForest
        GS_SMLP["GridSearchCV"] --> SKLMLP
    end

    subgraph User["User implementations"]
        GS_UKNN["GridSearchCV"] --> UserKNN
        GS_UTree["GridSearchCV"] --> UserDecisionTree
        GS_UForest["GridSearchCV"] --> RandomForest
    end

    Scale --> Mode & Rand & GS_LR
    Scale --> GS_SKNN & GS_STree & GS_SForest & GS_SMLP
    Scale --> GS_UKNN & GS_UTree & GS_UForest

    Mode & Rand & LogReg --> Agg["Mean CV score per model"]
    SKLKNN & SKLTree & SKLForest & SKLMLP --> Agg
    UserKNN & UserDecisionTree & RandomForest --> Agg

    Agg --> Select["Select best model"]
```
## Repository Contents and File Purpose

| File / Directory | Purpose |
|---|---|
| `README.md` | Main project documentation, including setup, execution and usage instructions. |
| `report_instructions.md` | Contains the course requirements for the project report and documentation. |
| `pyproject.toml` | Defines the Python project, dependencies and required Python version. |
| `uv.lock` | Locks dependency versions to ensure a reproducible Python environment. |
| `main.sh` | Runs the complete pipeline: extracts datasets, trains models, generates predictions and submits to Kaggle. |
| `add-tools.sh` | Installs and configures development tools used by the project. |
| `diagram.mmd` | Contains a sample Mermaid diagram. |
| `diagram.sh` | Generates class diagrams from the Python code. |
| `.gitignore` | Specifies files and directories Git should ignore. |
| `.gitattributes` | Configures Git LFS tracking for datasets and other large files. |
| `data/image_train.csv` | Labeled image classification training dataset. |
| `data/image_test.csv` | Unlabeled image classification test dataset. |
| `data/sentiment_train.csv` | Labeled sentiment classification training dataset. |
| `data/sentiment_test.csv` | Unlabeled sentiment classification test dataset. |
| `data/sample_submission.csv` | Example of the required Kaggle submission format. |
| `data/comp-472-project-fall-2026-concordia.zip` | Archive containing the competition datasets. |
| `out/` | Stores generated outputs, including the database and prediction files. |
| `out/.gitignore` | Git ignore configuration for the output directory. |
| `scripts/__init__.py` | Marks the scripts directory as a Python package. |
| `scripts/bronze.py` | Main pipeline for importing data, training and evaluating classifiers, generating predictions and exporting results. |
| `scripts/models.py` | Defines classifier pipelines, available models and hyperparameter configurations. |
| `scripts/user_models.py` | Implements custom KNN, Decision Tree and Random Forest classifiers. |
| `scripts/send_kaggle.py` | Authenticates with Kaggle and submits the generated predictions. |
| `scripts/kaggle_test.py` | Tests Kaggle API authentication and connectivity. |
| `scripts/ok.py` | Performs a basic Python environment check. |
| `scripts/ok_test.py` | Contains basic pytest environment tests. |
| `.github/workflows/ok.yml` | GitHub Actions workflow for running the project pipeline and tests. |
| `.github/workflows/ok-ruff.yml` | GitHub Actions workflow for checking Python formatting and linting. |


# strategy
 - code
   - ci/cd
   - auto-submit
 - report
  - outline.md
  - latex
   - ci/cd
  - 

# todo
 - get team running the code
 - make todo list
 - report outline
 - presentation outline
 - bullet points
 - build out data pipeline architecture as per diagram
 - create the report
 - extract relevant data out of pipeline
 - create views and analysis on the training data
 - automate the creation of charts and tables for the report to import them
 - clustering
 - 

# report outline
