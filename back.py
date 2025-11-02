import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))
def sigmoid_derivative(x):
    return x * (1 - x)

# Inputs (single sample)
X = np.array([[0.35, 0.7]])  # shape: (1,2)
y = np.array([[0.5]])          # Target/desired output; adjust as needed

# Weights from Input to Hidden
# [[x1 to h1, x1 to h2],
#  [x2 to h1, x2 to h2]]
w_input_hidden = np.array([[0.2, 0.3], 
                           [0.2, 0.3]])   # Shape: (2,2)
  # biases to hidden layer (assumed 0)
b_hidden = np.array([[0.0, 0.0]])  # biases to hidden layer (as floats)
b_output = np.array([[0.0]])       # bias to output (as float)

# Weights from Hidden to Output
# [[h1 to o3], [h2 to o3]]
w_hidden_output = np.array([[0.3], [0.9]])  # Shape: (2,1)  # bias to output (assumed 0)

learning_rate = 1
epochs = 50

for epoch in range(epochs):
    # -------- Forward Pass --------
    z_hidden = np.dot(X, w_input_hidden) + b_hidden  # (1,2)
    a_hidden = sigmoid(z_hidden)                     # (1,2)
    
    z_output = np.dot(a_hidden, w_hidden_output) + b_output  # (1,1)
    a_output = sigmoid(z_output)                             # (1,1)
    
    # -------- Loss (Mean Squared Error) --------
    loss = np.mean((y - a_output) ** 2)
    
    # -------- Backpropagation --------
    # Output layer error and delta
    output_error = y - a_output                  # (1,1)
    d_output = output_error * sigmoid_derivative(a_output)  # (1,1)
    
    # Hidden layer error and delta
    hidden_error = np.dot(d_output, w_hidden_output.T)      # (1,2)
    d_hidden = hidden_error * sigmoid_derivative(a_hidden)  # (1,2)
    
    # -------- Update Weights and Biases --------
    w_hidden_output += learning_rate * np.dot(a_hidden.T, d_output)    # (2,1)
    b_output += learning_rate * np.sum(d_output, axis=0, keepdims=True)# (1,1)
    
    w_input_hidden += learning_rate * np.dot(X.T, d_hidden)            # (2,2)
    b_hidden += learning_rate * np.sum(d_hidden, axis=0, keepdims=True)# (1,2)
    
    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.5f}")

print("\nFinal output after training:", a_output)
