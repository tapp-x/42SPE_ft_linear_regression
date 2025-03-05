import numpy as np
import os
import pandas
import matplotlib.pyplot as plt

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

def load_data(path: str) -> np.ndarray:
	"""
	Load the data_set and create a good np array
	with the conventional shape (n, 2)
	with 2 colomn :
		the first with a matrix (1, X)
		the second with the target value Y
	"""
	try:
		if not os.path.exists(path):
			raise AssertionError("File not found:", path)
		if os.path.getsize(path) == 0:
			raise AssertionError("File is empty:", path)
		loaded = pandas.read_csv(path)
		array = loaded.to_numpy()
		return (array)

	except AssertionError as error:
		print(f"AssertionError: {error}")
		return ""

def linear_function(x, a, b):
	return (ax + b)

def calc_error(ret, target):
	target_array = np.array(target)
	ret_array = np.array(ret)
	m = target_array.size
	loss_tab = np.empty(m)
	for x in range (0, m):
		loss_tab[x] = abs(target_array[x] - ret_array[x])
	glob_loss = 0
	for y in range (0, m):
		glob_loss += loss_tab[y]
	glob_loss = glob_loss / m
	print(glob_loss)
	return glob_loss



def main():
	l = linear()
	print(f"km: {l.km}")
	print(f"prices: {l.prices}")
	print(f"m: {l.m}")
	print(f"mean: {l.mean_km}")
	# old version
	# dataset = load_data("./data.csv")
	# print(dataset.shape)
	# plt.plot(dataset[:,2], dataset[:,1], 'rx')
	# plt.show()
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