# TP9 — Regression and Hyperparameter Tuning

`tp9Reg.r` compares six regression models on Airfoil, Concrete and Energy Efficiency (ENB), using 5-fold cross-validation and inner 5-fold tuning. Performance is measured by mean squared error (MSE; lower is better).

![Benchmark results](ResultatHP.png)

Tuned k-NN performs best on Airfoil, while quantile regression forests lead on Concrete and ENB. Forest tuning brings only small changes compared with the default model.

![Effect of the number of trees](CourbeHPntree.png)

Increasing `ntree` slightly reduces validation error before it levels off: adding trees beyond a few hundred offers limited gains.

![Effect of minimum leaf size](CourbeHP.png)

Increasing `nodesize` raises both training and validation errors, suggesting underfitting with larger leaves. Small leaves give the lowest validation errors on all three datasets.
