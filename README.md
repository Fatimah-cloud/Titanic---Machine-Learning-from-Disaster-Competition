# Titanic - Machine Learning from Disaster

A feature-engineering-focused solution to the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/overview), scoring **0.80382** on the public leaderboard.

## Overview

This project predicts passenger survival on the Titanic using classic tabular ML techniques. Rather than relying on model complexity, the biggest gains here came from careful feature engineering — particularly a family/group survival feature that captures how people traveling together tended to share the same fate.

**Final leaderboard score: 0.80382** (tuned XGBoost)

## Approach

1. **Feature engineering**
   - Title extraction from passenger names (Mr/Mrs/Miss/Master/Rare)
   - Family size and "traveling alone" flag
   - Cabin deck extraction (proxy for location on the ship)
   - Age and fare imputation grouped by title/class, then binned
   - Ticket group size (people sharing a ticket number)

2. **Group survival feature** 
   - Groups passengers by surname + fare + class to approximate family/travel units
   - Computes each passenger's group survival rate using **leave-one-out** — a person's own outcome is excluded when computing their feature, to avoid label leakage

3. **Modeling**
   - Final model: XGBoost, tuned via `GridSearchCV` over depth/learning rate/subsampling (108 parameter combinations)
   - Evaluated with `RepeatedStratifiedKFold` (5 splits × 3 repeats) for a more stable CV estimate
   - A soft-voting ensemble (Random Forest + Gradient Boosting + SVM + Logistic Regression) was tried earlier in development but did not outperform tuned XGBoost, so it was dropped from the final pipeline

