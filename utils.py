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
	if not isinstance(path, (str, os.PathLike)):
		raise TypeError("path must be a string or a path-like object")

	if not os.path.exists(path):
		raise FileNotFoundError(f"Dataset not found: {path}")
	if os.path.getsize(path) == 0:
		raise ValueError(f"Dataset is empty: {path}")

	try:
		loaded = pandas.read_csv(path)
	except pandas.errors.EmptyDataError as error:
		raise ValueError(f"Dataset contains no data: {path}") from error
	except pandas.errors.ParserError as error:
		raise ValueError(f"Dataset is not a valid CSV: {path}") from error

	if loaded.shape[1] != 2:
		raise ValueError(
			f"Dataset must contain exactly 2 columns, found {loaded.shape[1]}"
		)
	if loaded.shape[0] == 0:
		raise ValueError("Dataset must contain at least one data row")

	try:
		array = loaded.to_numpy(dtype=np.float64)
	except (TypeError, ValueError) as error:
		raise ValueError("Dataset columns must contain only numeric values") from error

	if not np.isfinite(array).all():
		raise ValueError("Dataset must not contain NaN or infinite values")

	return array
