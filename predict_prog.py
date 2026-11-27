from utils import linear_function
import sys
import math


def load_thetas(path="thetas.txt"):
	try:
		with open(path, "r", encoding="utf-8") as file:
			lines = [line.strip() for line in file if line.strip()]
	except FileNotFoundError as error:
		raise FileNotFoundError(f"Theta file not found: {path}") from error

	if len(lines) != 2:
		raise ValueError("Theta file must contain exactly two non-empty lines")

	values = []
	for line, labels in zip(lines, (("theta0", "t0"), ("theta1", "t1"))):
		parts = line.split()
		label = labels[0]
		if len(parts) != 2 or not parts[0].endswith(":") or parts[0][:-1] not in labels:
			raise ValueError(f"Invalid {label} line in theta file")
		try:
			value = float(parts[1])
		except ValueError as error:
			raise ValueError(f"Invalid numeric value for {label}") from error
		if not math.isfinite(value):
			raise ValueError(f"{label} must be finite")
		values.append(value)

	return tuple(values)


def predict_price(mileage, theta_path="thetas.txt"):
	try:
		mileage = float(mileage)
	except (TypeError, ValueError) as error:
		raise ValueError("Mileage must be a number") from error
	if not math.isfinite(mileage):
		raise ValueError("Mileage must be finite")

	try:
		theta0, theta1 = load_thetas(theta_path)
	except FileNotFoundError:
		theta0, theta1 = 0.0, 0.0
	return linear_function(mileage, theta1, theta0)


def main():
	"""
		Main function to predict the price of a car
		based on the number of kilometers
	"""
	try:
		km = input("Please enter a km value to get a price prediction :")
		pred = predict_price(km)
		print(f"Estimated price: {pred}")

	except ValueError as error:
		print(f"ValueError: {error}")
		sys.exit(1)


if __name__ == "__main__":
	main()
