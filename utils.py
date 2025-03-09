import os
import pandas
import numpy as np

def linear_function(x, a, b):
	"""
		Linear function to predict the price of a car
	"""
	return ((a * x) + b)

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