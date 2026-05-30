import pandas as pd
import numpy as np

data=pd.read_csv('Dataset/mnist_test.csv')
data=np.array(data.head())
print(data)

