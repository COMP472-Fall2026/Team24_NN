# Team24_NN
- Elion Abdyli 40132982
- Constantinos Korres 40264869
- Angad Singh 40285566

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
