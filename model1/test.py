import numpy as np
import pandas as pd
import dependencies as d

W1_file = '../saved_params/W1.npy'
b1_file = '../saved_params/b1.npy'
W2_file = '../saved_params/W2.npy'
b2_file = '../saved_params/b2.npy'

W1 = np.load(W1_file)
b1 = np.load(b1_file)  
W2 = np.load(W2_file)
b2 = np.load(b2_file)

data=pd.read_csv('../Dataset/mnist_test.csv')
data=np.array(data)
m,n=data.shape
data=data.T
data_y=data[0]
data_x=data[1:n]
data_x= data_x / 255.

_,_,_,outputs=d.forward_prop(W1,b1,W2,b2,data_x)
predictions=d.get_predictions(outputs)
print("Accuracy on test data : ",d.get_accuracy(predictions,data_y))

