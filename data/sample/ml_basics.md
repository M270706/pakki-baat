# Machine Learning Basics

## Types of learning

Supervised learning trains a model on labelled examples, where each input comes with the correct output. Classification predicts a category and regression predicts a number.

Unsupervised learning works on data without labels. It looks for structure, for example by grouping similar customers with clustering.

Reinforcement learning trains an agent through rewards and penalties. The agent learns a policy that maximises its total reward over time.

## Splitting the data

A dataset is usually split into training, validation and test sets. The training set fits the model, the validation set is used to choose hyperparameters, and the test set is touched only once at the end to estimate real performance.

Data leakage happens when information from outside the training set influences training. A common example is scaling the whole dataset before splitting it. Leakage makes test results look better than real performance.

K-fold cross-validation splits the data into k equal parts. The model is trained k times, each time holding out a different part for validation, and the k scores are averaged. It is useful when the dataset is small.

## Bias and variance

Bias is error from assumptions that are too simple. Variance is error from being too sensitive to the training sample. Making a model more complex usually lowers bias and raises variance, and this is called the bias-variance tradeoff.
