import pandas as pd
import numpy as np 
import os as os
import dependencies 


data=pd.read_csv('../Dataset/mnist_train.csv')

data = np.array(data)
m, n = data.shape
np.random.shuffle(data) # shuffle before splitting into dev and training sets

data_dev = data[0:1000].T
Y_dev = data_dev[0]
X_dev = data_dev[1:n]
X_dev = X_dev / 255.

data_train = data[1000:m].T
Y_train = data_train[0]
X_train = data_train[1:n]
X_train = X_train / 255.
_,m_train = X_train.shape

W1, b1, W2, b2 = dependencies.gradient_descent(X_train, Y_train, 0.10, 700,X_dev,Y_dev,m)

W1_file = '../saved_params/W1.npy'
b1_file = '../saved_params/b1.npy'
W2_file = '../saved_params/W2.npy'
b2_file = '../saved_params/b2.npy'

def save_params(array, filename):
    if os.path.exists(filename):
        with open(filename, 'wb') as f:
            np.save(f, array)
    else:
        np.save(filename, array)

save_params(W1, W1_file)
save_params(b1, b1_file)
save_params(W2, W2_file)
save_params(b2, b2_file)


