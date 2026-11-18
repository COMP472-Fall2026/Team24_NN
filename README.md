# Team24_NN
- Elion Abdyli 40132982
- Constantinos Korres 40264869
- Angad Singh 40285566

# architecture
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

# report outline
