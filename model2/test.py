import numpy as np
import pandas as pd
import library as lib

data=pd.read_csv('../Dataset/mnist_test.csv')
data=np.array(data)
np.random.shuffle(data)
test_y=data[:,0]
test_x=data[:,1:]
test_x=test_x/255.

path='../saved_models/model1.pkl'
model=lib.Model.load(path)
pred=model.predict(test_x,training=False)


accuracy=lib.Metrics.getAccuracy(pred,test_y)
loss=lib.LossFunctions.categoricalCrossEntropy(pred,lib.one_hot(test_y,10))
print(f'Accuracy : {accuracy:.3f} , Loss : {loss:.3f}')