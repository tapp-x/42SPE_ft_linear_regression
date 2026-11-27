import numpy as np
import os
import sys
import pandas
from utils import linear_function, load_data


class linear:
	"""
		Linear regression class to predict the price of a car
		based on the number of kilometers
	"""

	def __init__(self, path="./data.csv"):
		self.learn_rate = 0.01
		self.loop = 1000
		self.theta0 = 0
		self.theta1 = 0
		self.total_loss = 0
		self.dataset = load_data(path)
		self.prices = self.dataset[:,1]
		self.prices = self.prices.astype(np.float32)
		self.km = self.dataset[:,0]
		self.km = self.km.astype(np.float32)
		self.m = len(self.prices)

		self.mean_km = sum(self.km) / self.m
		self.std_km = np.std(self.km)
		self.mean_prices = sum(self.prices) / self.m
		self.std_prices = np.std(self.prices)
		if self.std_km == 0:
			raise ValueError("Mileage must contain at least two distinct values")
		if self.std_prices == 0:
			raise ValueError("Price must contain at least two distinct values")
		
		self.x_norm = (self.km - self.mean_km) / self.std_km
		self.y_norm = (self.prices - self.mean_prices) / self.std_prices


	def calc_error(self):
		"""
			Calculate the error and update the theta0 and theta1
			Gradient Descent algorithm to minimize the error
		"""
		sum_t0_loss, sum_t1_loss = 0, 0
		self.glob_loss = 0
		self.loss = 0

		for x in range (self.m):
			prediction = linear_function(self.x_norm[x], self.theta1, self.theta0)
			error = prediction - self.y_norm[x]
			self.glob_loss += error ** 2

			sum_t0_loss += error
			sum_t1_loss += error * self.x_norm[x]

		self.loss = self.glob_loss / (2 * self.m)

		self.theta0 -= (self.learn_rate / self.m) * sum_t0_loss
		self.theta1 -= (self.learn_rate / self.m) * sum_t1_loss

		return (self.theta0, self.theta1)


def main():
	"""
		Main function to train the model and save the result
		in a file called 'thetas.txt'
	"""

	try:
		l = linear()
		t0, t1 = 0, 0
		
		for i in range(l.loop):
			t0, t1 = l.calc_error()

		t1_final = t1 * (l.std_prices / l.std_km)
		t0_final = t0 * l.std_prices + l.mean_prices - t1_final * l.mean_km

		with open("thetas.txt", 'w') as f:
			f.write(f"t0: {t0_final}\n")
			f.write(f"t1: {t1_final}\n")

	except FileNotFoundError as error:
		print(f"FileNotFoundError: {error}")
		sys.exit(1)

	except (TypeError, ValueError) as error:
		print(f"ValueError: {error}")
		sys.exit(1)


if __name__ == "__main__":
	main()
