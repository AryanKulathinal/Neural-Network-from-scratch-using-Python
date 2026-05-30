import numpy as np

W1_file = '../saved_params/model3/W1.npy'
b1_file = '../saved_params/model3/b1.npy'
W3_file = '../saved_params/model3/W3.npy'
b3_file = '../saved_params/model3/b3.npy'
W5_file = '../saved_params/model3/W5.npy'
b5_file = '../saved_params/model3/b5.npy'

W1 = np.load(W1_file)
b1 = np.load(b1_file)  
W3 = np.load(W3_file)
b3 = np.load(b3_file)
W5 = np.load(W5_file)
b5 = np.load(b5_file)

print(f"Total no:of parameters = {np.size(W1)+np.size(b1)+np.size(W3)+np.size(b3)+np.size(W5)+np.size(b5)}")