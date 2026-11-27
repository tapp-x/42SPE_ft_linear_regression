import numpy as np
from train_prog import linear
from utils import linear_function, load_data
import matplotlib.pyplot as plt


def calculate_mae(y_real, y_predict):
	"""
		Formula to calculate the Mean Absolute Error
	"""
	return (np.mean(np.abs(y_real - y_predict)))


def calculate_mse(y_real, y_predict):
	"""
		Formula to calculate the Mean Squared Error
	"""
	return (np.mean((y_real - y_predict) ** 2))


def main():
	"""
		Main function to train the model, plot the result
		and calculate the precision of our algorithm

		We will use the Mean Absolute Error and the Mean Squared Error
		to calculate the precision of our algorithm
		A good algorithm should have a low MAE and MSE
		An algorithm with a MAE and MSE equal to 0 is a perfect algorithm
	"""
	l = linear()
	t0, t1 = 0, 0
	
	for i in range(l.loop):
		t0, t1 = l.calc_error()

	t1_final = t1 * (l.std_prices / l.std_km)
	t0_final = t0 * l.std_prices + l.mean_prices - t1_final * l.mean_km

	dataset = load_data("./data.csv")
	X = dataset[:, 0]
	Y = dataset[:, 1]

	x_range = np.linspace(min(X), max(X), len(X))
	y_line = t0_final + t1_final * x_range
	y_pred = t0_final + t1_final * X

	plt.figure(figsize=(12, 8))
	plt.scatter(X, Y, color='blue', alpha=0.6, label="Actual Data")
	plt.plot(x_range, y_line, color='red', linewidth=2, label="Regression line")
	
	plt.xlabel("Km")
	plt.ylabel("Price")
	plt.title("Corelation between km and price")
	plt.legend()
	plt.grid(True)

	print("Precision of our algorith:")
	print(f"MAE (Mean Absolute Error): {calculate_mae(Y, y_pred)}")
	print(f"MSE (Mean Squared Error): {calculate_mse(Y, y_pred)}")
	
	plt.show()


if __name__ == "__main__":
	main()