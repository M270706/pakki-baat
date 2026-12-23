# Overfitting and Regularization

## Overfitting

Overfitting means the model has memorised noise in the training data. It shows up as low training error with much higher validation error.

Underfitting is the opposite problem. The model is too simple, so both training error and validation error are high.

Ways to reduce overfitting include collecting more data, using a simpler model, early stopping, dropout and regularization.

## Regularization

Ridge regression, also called L2 regularization, adds the sum of squared weights to the loss. It shrinks weights towards zero but rarely makes them exactly zero.

Lasso regression, also called L1 regularization, adds the sum of absolute weights to the loss. It can set some weights to exactly zero, so it also performs feature selection.

Elastic Net combines the L1 and L2 penalties. It is a good choice when many features are correlated with each other.

The strength of the penalty is controlled by a hyperparameter called lambda. A lambda that is too large causes underfitting, and a lambda of zero removes the penalty.

Early stopping ends training when validation loss stops improving for a set number of epochs, known as the patience.
