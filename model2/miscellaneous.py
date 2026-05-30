
# class Train:
#     def train(layers,train_x,train_y,optimizer:Optimizer.Adam,epochs):
#         layer1=layers[0]
#         layer2=layers[1]
#         layer3=layers[2]
#         layer4=layers[3]
#         layer5=layers[4]
#         y_true=one_hot(train_y,10)
#         print("\nTraining...")
#         for i in range(epochs):
#             output1=layer1.forward(train_x)
#             output2=layer2.forward(output1)
#             output3=layer3.forward(output2)
#             output4=layer4.forward(output3)
#             output5=layer5.forward(output4)

#             accuracy=Metrics.getAccuracy(output5,train_y)
#             data_loss=Metrics.get_loss(output5,y_true)
#             regularization_loss=LossFunctions.regularization_loss(layer1)+LossFunctions.regularization_loss(layer3)
#             loss=data_loss+regularization_loss
#             if not i % 50: 
#                 print(f'Epoch: {i:5}, ' +f'Acc: {accuracy:.3f}, ' + f'loss: {loss:.3f} ')

#             g1=Deriv.derivCCE_withsoftmax(output5,y_true)
#             g2=layer5.back_prop(g1)
#             g3=layer4.back_prop(g2)
#             g4=Deriv.deriv_relu(layer3.net)*g3
#             g5=layer3.back_prop(g4)
#             g6=layer2.back_prop(g5)
#             g7=Deriv.deriv_relu(layer1.net)*g6
#             g8=layer1.back_prop(g7)         

#             optimizer.pre_update_params()
#             optimizer.update_params(layer1)
#             optimizer.update_params(layer3)
#             optimizer.update_params(layer5)
#             optimizer.post_update_params()

#         print(f'Epoch: {epochs:5}, ' +f'Acc: {accuracy:.3f}, ' + f'loss: {loss:.3f} ')

#         return layer1.weights, layer1.biases, layer3.weights, layer3.biases, layer5.weights, layer5.biases







# layer1=lib.LayerDense(784,128,weight_regularizer_l2=5e-4,bias_regularizer_l2=5e-4)
# layer2=lib.LayerDropout(0.4)
# layer3=lib.LayerDense(128,128,weight_regularizer_l2=5e-4,bias_regularizer_l2=5e-4)
# layer4=lib.LayerDropout(0.4)
# layer5=lib.LayerOutput(128,10)

# layers=[layer1,layer2,layer3,layer4,layer5]
# optimizer=lib.Optimizer.Adam()
# W1,b1,W3,b3,W5,b5=lib.Train.train(layers,train_x,train_y,optimizer,1000)

# W1_file = '../saved_params/model3/W1.npy'
# b1_file = '../saved_params/model3/b1.npy'
# W3_file = '../saved_params/model3/W3.npy'
# b3_file = '../saved_params/model3/b3.npy'
# W5_file = '../saved_params/model3/W5.npy'
# b5_file = '../saved_params/model3/b5.npy'

# def save_params(array, filename):
#     if os.path.exists(filename):
#         with open(filename, 'wb') as f:
#             np.save(f, array)
#     else:
#         np.save(filename, array)

# save_params(W1, W1_file)
# save_params(b1, b1_file)
# save_params(W3, W3_file)
# save_params(b3, b3_file)
# save_params(W5, W5_file)
# save_params(b5, b5_file)



            


 # for i in range(self.n_layers):
        #     if i==0:
        #         self.layers[i].prev=self.input_layer
        #         self.layers[i].next=self.layers[i+1]
        #     elif i<self.n_layers-1:
        #         self.layers[i].prev=self.layers[i-1]
        #         self.layers[i].next=self.layers[i+1]
        #     else:
        #         self.layers[i].prev=self.layers[i-1]
        #         self.layers[i].next=None

# import numpy as np
# import pandas as pd
# import library as lib

# W1_file = '../saved_params/model3/W1.npy'
# b1_file = '../saved_params/model3/b1.npy'
# W3_file = '../saved_params/model3/W3.npy'
# b3_file = '../saved_params/model3/b3.npy'
# W5_file = '../saved_params/model3/W5.npy'
# b5_file = '../saved_params/model3/b5.npy'

# W1 = np.load(W1_file)
# b1 = np.load(b1_file)  
# W3 = np.load(W3_file)
# b3 = np.load(b3_file)
# W5 = np.load(W5_file)
# b5 = np.load(b5_file)

# data=pd.read_csv('../Dataset/mnist_test.csv')
# data=np.array(data)
# np.random.shuffle(data)
# test_y=data[:,0]
# test_x=data[:,1:]
# test_x=test_x/255.

# layer1=lib.LayerDense(784,128,weight_regularizer_l2=5e-4,bias_regularizer_l2=5e-4)
# layer2=lib.LayerDropout(0)
# layer3=lib.LayerDense(128,128,weight_regularizer_l2=5e-4,bias_regularizer_l2=5e-4)
# layer4=lib.LayerDropout(0)
# layer5=lib.LayerOutput(128,10)


# layer1.weights=W1
# layer1.biases=b1
# layer3.weights = W3
# layer3.biases = b3
# layer5.weights = W5
# layer5.biases = b5

# # output1=layer1.forward(test_x)
# # output2=layer2.forward(output1)
# # output3=layer3.forward(output2)
# # output4=layer4.forward(output3)
# # output5=layer5.forward(output4)

# model=lib.Model()
# model.add(layer1)
# model.add(layer2)
# model.add(layer3)
# model.add(layer4)
# model.add(layer5)
# model.build()
# output=model.predict(test_x)

# accuracy=lib.Metrics.getAccuracy(output,test_y)
# loss=lib.Metrics.get_loss(output,lib.one_hot(test_y,10))
# print(f"Accuracy : {accuracy:.3f} Loss : {loss : .3f}")


# root = tk.Tk()
# root.title("Handwritten Digit Recognition")
# window_width = 500
# window_height = 500
# root.geometry(f"{window_width}x{window_height}")  
# text_box_width = 0.5 * window_width
# text_box_height = 0.05 * window_height
# button_width = 0.5 * window_width
# button_height = 0.05 * window_height
# index_entry = tk.Entry(root)
# index_entry.place(relx=0.5, rely=0.3, anchor="center", width=text_box_width, height=text_box_height)
# predict_button = tk.Button(root, text="Predict", command=lambda: predict_class(int(index_entry.get())))
# predict_button.place(relx=0.5, rely=0.6, anchor="center", width=button_width, height=button_height)
# image_label = tk.Label(root)
# image_label.place(relx=0.5, rely=0.8, anchor="center", width=button_width+100, height=button_height+100)
# output_label = tk.Label(root, text="")
# output_label.place(relx=0.5, rely=0.9, anchor="center")  
# root.mainloop()