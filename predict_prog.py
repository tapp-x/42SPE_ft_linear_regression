from utils import linear_function
import sys


def main():
	"""
		Main function to predict the price of a car
		based on the number of kilometers
	"""
	try:
		km = input("Please enter a km value to get a price prediction :")
		nb = float(km)

		with open("thetas.txt", 'r') as file:
				line1 = file.readline()
				line2 = file.readline()

		theta0 = float(line1.split()[1])
		theta1 = float(line2.split()[1])

		pred = linear_function(nb, theta1, theta0)
		print(f"Estimated price: {pred}")

	except FileNotFoundError:
		print("FileNotFoundError: 'thetas.txt' not found please run train_prog.py")

	except ValueError:
		print("ValueError: argument is not an integer")
		sys.exit(1)


if __name__ == "__main__":
	main()