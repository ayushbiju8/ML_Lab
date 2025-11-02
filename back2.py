import numpy as np

def sigmoid(x):
    return 1/(1+np.exp(-x))

X = np.array([[0.35,0.7]])
Y = np.array([[0.5]])

w_initial = np.array([[0.2,0.3],[0.2,0.3]])
w_final = np.array([[0.3],[0.9]])

b_initial = np.array([[0.0,0.0]])
b_final = np.array([[0.0]])

learning_rate = 1
epoch = 50

for i in range(epoch):
    # Forward Pass
    z_hidden = np.dot(X,w_initial) + b_initial
    y_hidden = sigmoid(z_hidden)

    z_final = np.dot(y_hidden,w_final) + b_final
    y_final = sigmoid(z_final)

    error = Y-y_final

    loss = np.mean(error**2)

    # Backward Pass

    d_final = y_final*(1-y_final)*error
    d_hidden = y_hidden*(1-y_hidden)*np.dot(d_final,w_final.T)

    w_final += learning_rate*np.dot(y_hidden.T,d_final)
    b_final += learning_rate*np.sum(d_final,axis=0,keepdims=True)

    w_initial += learning_rate*np.dot(X.T,d_hidden)
    b_initial += learning_rate*np.sum(d_hidden,axis=0,keepdims=True)

    print(f"Epoch : {i+1}",end="\t")
    print(f"Loss : {loss}",end="\t")
    print(f"Error : {error}")


    print("Shapes:")
    print(f"w_initial: {w_initial.shape}")
    print(f"w_final: {w_final.shape}")
    print(f"d_final: {d_final.shape}")
    print(f"d_hidden: {d_hidden.shape}")
    print(f"y_hidden: {y_hidden.shape}")
    print(f"y_final: {y_final.shape}")
    print(f"X: {X.shape}")
    print(f"error: {error.shape}")
    