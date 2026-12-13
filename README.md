# Tuning quantregForest with mlr3

**Tuning `mtry` and `nodesize` together gave the clearest improvement on Airfoil.** The tuned forest outperformed the default forest on all five outer test folds. Tuning only `ntree` or `nodesize` made little difference on this dataset.

[The benchmark](tp9Reg.r) compares seven regression models on Airfoil, Concrete and Energy Efficiency (ENB). It uses five inner folds to select hyperparameters and five outer folds to evaluate predictions of the conditional mean. Each point below shows one outer test fold. Lower mean squared error (MSE) is better.

![Test MSE for seven models across the five outer folds of each dataset](resultatmtry.png)

## How the forest settings affect error

`mtry` and `nodesize` regularize the forest in different ways. The curves show mean training and validation MSE from the inner folds, averaged across outer folds. Where shown, the black line marks the lowest mean validation MSE in that panel.

### mtry — how many variables compete at each split

At each split, the tree randomly samples `mtry` predictors and chooses the best split among them. A small value encourages more diverse trees but can exclude useful predictors. A larger value gives each tree more choice, which can make trees more similar.

On Airfoil, the regression default gives each split **one candidate out of five**. With `nodesize = 1`, tuning selected all five predictors in four outer folds and four predictors in the remaining fold. This helps explain why tuning `mtry` mattered so much here.

![Training and validation MSE versus mtry with nodesize fixed at 500 and 1000](U.png)

These panels explore unusually large leaves. On Airfoil and Concrete, validation error dips and then rises, but training error rises too. ENB mostly levels off. **We do not see the classic overfitting pattern** where training error keeps falling while validation error rises.

### nodesize — how finely trees can split

Larger `nodesize` values limit tree growth. Across all three datasets, training and validation errors rise together as leaves get larger, suggesting underfitting.

![Both errors increase as nodesize rises from 1 to 30](CourbeHP.png)

### ntree — how many trees contribute to the prediction

Increasing `ntree` stabilizes predictions by averaging more trees. It does not directly limit individual tree complexity. Validation error drops quickly, then changes little beyond a few hundred trees.

![Training and validation MSE level off as the number of trees increases](courbe_valid_nsize.png)
