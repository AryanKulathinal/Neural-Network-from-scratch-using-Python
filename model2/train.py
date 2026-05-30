import library as lib
import pandas as pd
import numpy as np
import os as os


data=pd.read_csv('../Dataset/mnist_train.csv')
data=np.array(data)
np.random.shuffle(data)
n,m=data.shape
data_y=data[:,0]
data_x=data[:,1:]
data_x=data_x/255.

valid_x=data_x[0:5000]
valid_y=data_y[0:5000]
train_x=data_x[5000:n]
train_y=data_y[5000:n]

layer1=lib.LayerDense(784,128,weight_regularizer_l2=5e-4,bias_regularizer_l2=5e-4)
layer2=lib.LayerDropout(0.4)
layer3=lib.LayerDense(128,128,weight_regularizer_l2=5e-4,bias_regularizer_l2=5e-4)
layer4=lib.LayerDropout(0.4)
layer5=lib.LayerOutput(128,10)


model=lib.Model()
model.add(layer1)
model.add(layer2)
model.add(layer3)
model.add(layer4)
model.add(layer5)


optimizer=lib.Optimizer.Adam(decay=1e-5)
model.build(optimizer)
model.train(train_x,train_y,10,1000,50)
model.save('../saved_models/model1.pkl')

print(train_y.shape)











  






