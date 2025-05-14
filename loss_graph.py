import matplotlib.pyplot as plt
import numpy as np

# Load the loss values from the file
loss_values = np.loadtxt('loss_log.txt')

# Number of points per iteration
points_per_iteration = 128

# Create the x-axis values based on the actual data indices
iterations = np.arange(len(loss_values))

# Create the line graph
plt.figure(figsize=(10, 6))
plt.plot(iterations, loss_values, label="L1 Loss")

# Add markers at the end of each iteration (every 128 points)
# iteration_end_points = np.arange(points_per_iteration, len(loss_values), points_per_iteration)
# plt.scatter(iteration_end_points, loss_values[iteration_end_points], color="red", zorder=5)

# # Add a red marker at the beginning of the first iteration (at index 0)
# plt.scatter(0, loss_values[0], color="red", zorder=5)

# Add title and axis labels
plt.title("L1 Loss During Training")
plt.xlabel("Iteration Step over Dataset")
plt.ylabel("Loss")

# Adjust the x-axis to show iteration markers every 128 points and remove extra space
plt.xticks(np.arange(0, len(loss_values), points_per_iteration), 
           np.arange(0, len(loss_values) // points_per_iteration + 1))

# Adjust the x-axis limits to remove space between 0 and y-axis
plt.subplots_adjust(left=0.1)

# Display the plot
plt.grid(True)
plt.show()
