import numpy as np
import os
import pandas
import matplotlib.pyplot as plt
from utils import linear_function, load_data


class linear:

	def __init__(self, path="./data.csv"):
		self.learn_rate = 0.1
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
		self.get_math_values()

	def get_math_values(self):
		sum_square_dev = sum((x - self.mean_km) ** 2 for x in self.km)
		variance = sum_square_dev / (self.m - 1)
		self.std_dev = variance ** 0.5

		self.km = [
			(i - self.mean_km) / self.std_dev for i in self.km]


	def calc_error(self):
		sum_t0_loss, sum_t1_loss = 0, 0
		self.glob_loss = 0
		self.loss = 0

		for x in range (self.m):
			prediction = linear_function(self.km[x], self.theta1, self.theta0)
			error = self.km[x] - prediction
			self.glob_loss += error ** 2

			sum_t0_loss += error
			sum_t1_loss += error * self.km[x]

		self.loss = self.glob_loss / (2 * self.m)
		# print(self.loss)

		self.theta0 -= (self.learn_rate / self.m) * sum_t0_loss
		self.theta1 -= (self.learn_rate / self.m) * sum_t1_loss

		print(f"Loss: {self.loss}")

		return (self.theta0, self.theta1)


def main():
	l = linear()
	print(f"km: {l.km}")
	print(f"prices: {l.prices}")
	print(f"m: {l.m}")
	print(f"mean: {l.mean_km}")
	t0, t1 = 0, 0
	for i in range(100):
		print(f"Loop {i}")
		t0, t1 = l.calc_error()
	print(f"t0: {t0} t1: {t1}")
	# old version
	dataset = load_data("./data.csv")
	X = dataset[:,1]
	Y = dataset[:,0]
	plt.scatter(Y, X, color='blue')
	plt.plot(X, [t0 + t1*x for x in X], color='red')
	plt.show()
	# theta0 = 0
	# theta1 = 0
	# my_theta = [theta0, theta1]
	# my_matrix = dataset[:,0:2]
	# my_target = dataset[:,2]
	# for i in range (0, 100)
	# 	ret = get_theta(my_matrix, my_theta)
	# 	mae = calc_error(ret, my_target)
	# 	theta0 = theta0 - (-0.5 * mae)

if __name__ == "__main__":
	main()