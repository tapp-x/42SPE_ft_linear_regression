# ft_linear_regression

## Introduction

This project introduces the basic concepts of machine learning by implementing a simple linear regression algorithm. The goal is to predict the price of a car based on its mileage using a linear function trained with a gradient descent algorithm.

## Objective

The main objective is to understand and apply the fundamental principles of machine learning, specifically linear regression, to a real-world problem. This project allows you to work with a dataset and train a model that can be used for predictions.

## Theorical Subjects Covered
- **Linear Regression Equation** : $$ y = \theta_0 + \theta_1x $$

- **Gradient Descent** : Updates parameters to minimize the cost function.

- **Cost Function** : Often uses Mean Squared Error (MSE) or Mean Absolute Error (MAE).

- **MSE Calculation** : $$ \text{MSE} = \frac{1}{n} \sum_{i=0}^{n-1} (\text{actual}_i - \text{predicted}_i)^2 $$

- **MAE Calculation** : $$ \text{MAE} = \frac{1}{n} \sum_{i=0}^{n-1} |\text{actual}_i - \text{predicted}_i| $$

- **Data Visualization** : Plotting data points and the regression line for insight.

- **Model Evaluation** : Assessing model performance using metrics like MSE and MAE.

## Features

- **Price Prediction**: The program prompts for a mileage and returns an estimated price based on the trained model.
- **Model Training**: The program reads a dataset file, performs linear regression, and saves the model parameters (`theta0` and `theta1`) for future use.

## Usage

1. **Training the Model**:
   - Run the training program with your dataset file.
   - The `theta0` and `theta1` parameters will be saved for prediction.

2. **Predicting the Price**:
   - Run the prediction program.
   - Enter the car's mileage to get an estimated price.

## Bonus Features

- **Data Visualization**: Plots the data points and the regression line on a graph.
- **Precision Calculation**: Evaluates the accuracy of the algorithm.