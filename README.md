# Team24_NN
- Elion Abdyli 40132982
- Constantinos Korres 40264869


```mermaid
flowchart LR
    Data["Dataset X, y"] --> CV["CV split into k folds<br/>random_state=seed()"]
    CV --> Fold["Each fold:<br/>train / validation"]
    Fold --> Scale["StandardScaler<br/>fit on train fold only"]

    subgraph Baselines
        Mode
        Rand["Random"]
        GS_LR["GridSearchCV"] --> LogReg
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
