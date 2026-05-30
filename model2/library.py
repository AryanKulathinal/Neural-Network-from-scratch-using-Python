import numpy as np
import pickle
import copy


np.random.seed(10)

def one_hot(Y:np.ndarray,n_classes:int):
    Y = np.eye(n_classes)[Y] 
    return Y

class ActivationFunctions:
    def ReLU(X:np.ndarray):
        return np.maximum(X,0)
   
    def softmax(X:np.ndarray):
        exp=np.exp(X)
        norm=np.sum(exp,axis=1,keepdims=True)
        return exp/norm
    
class Deriv:
    def deriv_relu(Z):
        return Z>0
    
    def derivCCE_withsoftmax(y_pred,y_true):
        n=len(y_pred)
        deriv=y_pred-y_true
        deriv=deriv/n
        return deriv
    
class LossFunctions:
    def regularization_loss(layers):
        regularization_loss=0
        for layer in layers[:-1]:
            if layer.weight_regularizer_l1>0:
                regularization_loss+=layer.weight_regularizer_l1*np.sum(np.abs(layer.weights))
            if layer.weight_regularizer_l2>0:
                regularization_loss+=layer.weight_regularizer_l2*np.sum(layer.weights*layer.weights)
            if layer.bias_regularizer_l2>0:
                regularization_loss+=layer.bias_regularizer_l1*np.sum(np.abs(layer.biases))
            if layer.bias_regularizer_l2>0:
                regularization_loss+=layer.bias_regularizer_l2*np.sum(layer.biases*layer.biases)

        return regularization_loss

    def categoricalCrossEntropy(y_pred,y_true):
        n=len(y_pred)
        y_pred_clipped=np.clip(y_pred,1e-7,1-1e-7)
        correct_confidences= np.sum(y_pred_clipped*y_true,axis=1)
        neg_log_likelihood=-np.log(correct_confidences)
        return np.mean(neg_log_likelihood)
    
class LayerInput:
    def forward(self,inputs,training:bool):
        self.outputs=inputs
        return self.outputs


class LayerDense:
    def __init__(self, n_inputs :int,n_neurons:int,weight_regularizer_l1=0,weight_regularizer_l2=0,bias_regularizer_l1=0,bias_regularizer_l2=0):
        self.weights=0.10*np.random.randn(n_inputs,n_neurons)
        self.biases=np.zeros((1,n_neurons))
        self.weight_regularizer_l1 = weight_regularizer_l1 
        self.weight_regularizer_l2 = weight_regularizer_l2 
        self.bias_regularizer_l1 = bias_regularizer_l1 
        self.bias_regularizer_l2 = bias_regularizer_l2 
        self.relu=0
    def forward(self,inputs:np.ndarray,training:bool):
        self.inputs=inputs
        self.net=np.dot(inputs,self.weights)+self.biases
        self.output=ActivationFunctions.ReLU(self.net)
        return self.output
    
    def back_prop(self,dvalues):
        self.dweights=np.dot(self.inputs.T,dvalues)
        self.dbiases=np.sum(dvalues,axis=0,keepdims=True)
        if self.weight_regularizer_l1 > 0: 
            dL1 = np.ones_like(self.weights) 
            dL1[self.weights < 0] = -1 
            self.dweights += self.weight_regularizer_l1 * dL1 
        if self.weight_regularizer_l2 > 0: 
            self.dweights += 2 * self.weight_regularizer_l2 * self.weights 
      
        if self.bias_regularizer_l1 > 0: 
            dL1 = np.ones_like(self.biases) 
            dL1[self.biases < 0] = -1 
            self.dbiases += self.bias_regularizer_l1 * dL1 
      
        if self.bias_regularizer_l2 > 0: 
            self.dbiases += 2 * self.bias_regularizer_l2 * self.biases

        self.dinputs=np.dot(dvalues,self.weights.T)
        return self.dinputs
    def update_params(self,alpha):
        self.weights=self.weights-alpha*self.dweights
        self.biases=self.biases-alpha*self.dbiases

    def get_params(self):
        return self.weights,self.biases
    
    def load_params(self,weights,biases):
        self.weights=weights
        self.biases=biases



class LayerOutput:
    def __init__(self,n_inputs:int,n_neurons:int):
        self.weights=0.10*np.random.randn(n_inputs,n_neurons)
        self.biases=np.zeros((1,n_neurons))
    
    def forward(self,inputs:np.ndarray,training:bool):
        self.inputs=inputs
        self.net=np.dot(inputs,self.weights)+self.biases
        self.output=ActivationFunctions.softmax(self.net)
        return self.output
    def back_prop(self,dvalues):
        self.dweights=np.dot(self.inputs.T,dvalues)
        self.dbiases=np.sum(dvalues,axis=0,keepdims=True)
        self.dinputs=np.dot(dvalues,self.weights.T)
        return self.dinputs
    
    def update_params(self,alpha):
        self.weights=self.weights-alpha*self.dweights
        self.biases=self.biases-alpha*self.dbiases

    def get_params(self):
        return self.weights,self.biases
    
    def load_params(self,weights,biases):
        self.weights=weights
        self.biases=biases

class LayerDropout:
    def __init__(self,rate):
        self.rate=1-rate
    def forward(self,inputs,training:bool):
        if not training:
            self.output=inputs.copy()
            return self.output
        self.inputs=inputs
        self.binary_mask=np.random.binomial(1,self.rate,size=inputs.shape)/self.rate
        self.output=inputs*self.binary_mask
        return self.output
    def back_prop(self,dvalues):
        self.dinputs=dvalues*self.binary_mask
        return self.dinputs

class Optimizer:
    class Adam:
        def __init__(self,learning_rate=0.001,decay=0.,epsilon=1e-7,beta_1=0.9,beta_2=0.999):
            self.learning_rate=learning_rate
            self.current_lr=learning_rate
            self.decay=decay
            self.iterations=0
            self.epsilon=epsilon
            self.beta_1=beta_1
            self.beta_2=beta_2
        def pre_update_params(self):
            if self.decay:
                self.current_lr=self.learning_rate*(1./(1.+self.decay*self.iterations))
        def update_params(self,layer):
            if not hasattr(layer,'weight_cache'):
                layer.weight_momentums=np.zeros_like(layer.weights)
                layer.weight_cache=np.zeros_like(layer.weights)
                layer.bias_momentums=np.zeros_like(layer.biases)
                layer.bias_cache=np.zeros_like(layer.biases)
            
            layer.weight_momentums=self.beta_1*layer.weight_momentums+(1-self.beta_1)*layer.dweights
            layer.bias_momentums=self.beta_1*layer.bias_momentums+(1-self.beta_1)*layer.dbiases

            layer.weight_momentums = self.beta_1 * layer.weight_momentums +  (1 - self.beta_1) * layer.dweights 
            layer.bias_momentums = self.beta_1 * layer.bias_momentums + (1 - self.beta_1) * layer.dbiases 
      
            weight_momentums_corrected = layer.weight_momentums / (1 - self.beta_1 ** (self.iterations + 1)) 
            bias_momentums_corrected = layer.bias_momentums / (1 - self.beta_1 ** (self.iterations + 1)) 
            layer.weight_cache = self.beta_2 * layer.weight_cache + (1 - self.beta_2) * layer.dweights**2 
  

            layer.bias_cache = self.beta_2 * layer.bias_cache + (1 - self.beta_2) * layer.dbiases**2 
       
            weight_cache_corrected = layer.weight_cache / (1 - self.beta_2 ** (self.iterations + 1)) 
            bias_cache_corrected = layer.bias_cache / (1 - self.beta_2 ** (self.iterations + 1)) 
 
      
            layer.weights += -self.current_lr * weight_momentums_corrected /(np.sqrt(weight_cache_corrected) + self.epsilon) 
            layer.biases += -self.current_lr * bias_momentums_corrected / (np.sqrt(bias_cache_corrected) + self.epsilon) 

        def post_update_params(self):
            self.iterations+=1

class Metrics:
    def getAccuracy(y_pred,y_true):
        predictions=np.argmax(y_pred,axis=1)
        accuracy=np.mean(predictions==y_true)
        return accuracy
    
    def get_loss(y_pred,y_true):
        loss=LossFunctions.categoricalCrossEntropy(y_pred,y_true)
        return loss
    
class Model:
    def __init__(self):
        self.input_layer=LayerInput()
        self.layers=[self.input_layer]    

    def add(self,layer):
        self.layers.append(layer)

    def build(self,optimizer:Optimizer.Adam):
       
        self.optimizer=optimizer
        self.n_layers=len(self.layers)
        self.trainable_layers=[]
        for layer in self.layers:
            if hasattr(layer,'weights'):
                self.trainable_layers.append(layer)
       
    def predict(self,X,training:bool):
        curr_output=self.input_layer.forward(X,training)
        for layer in self.layers:
            curr_output=layer.forward(curr_output,training)
        return curr_output
    
    def set_params(self,parameters):
        for params,layer in zip(parameters,self.trainable_layers):
            layer.load_params(*params)

    def save_params(self,path):
        with open(path,'wb') as f:
            pickle.dump(self.get_params(),f)

    def load_params(self,path):
        with open(path,'rb') as f:
            self.set_params(pickle.load(f))

    def save(self,path):
        model=copy.deepcopy(self)
        model.input_layer.__dict__.pop('output',None)
        for layer in model.layers:
            for property in ['inputs','output','dinputs','dweights','dbiases']:
                layer.__dict__.pop(property,None)

        with open(path,'wb') as f:
            pickle.dump(model,f)

    @staticmethod
    def load(path):
        with open(path,'rb') as f:
            model=pickle.load(f)
        return model
    
    def back_prop(self,output,y_true):
        output_layer=self.layers[self.n_layers-1]
        curr_gradient=Deriv.derivCCE_withsoftmax(output,y_true)
        curr_gradient=output_layer.back_prop(curr_gradient)
        mod=self.layers[1:-1]
        for layer in reversed(mod):
            if hasattr(layer,'relu'):
                curr_gradient=Deriv.deriv_relu(layer.net)*curr_gradient
                curr_gradient=layer.back_prop(curr_gradient)
            else:
                curr_gradient=layer.back_prop(curr_gradient)
              

    def optimize(self):
        self.optimizer.pre_update_params()
        for layer in self.trainable_layers:
            self.optimizer.update_params(layer)
        self.optimizer.post_update_params()

    def get_params(self):
        params=[]
        for layer in self.trainable_layers:
            params.append(layer.get_params())
        return params
            
   
    def train(self,train_x:np.ndarray,train_y:np.ndarray,n_classes,epochs:int,show_iter:int,training=True):
        y_true=one_hot(train_y,n_classes)
        print("Training...")
        for epoch in range(epochs):
            output=self.predict(train_x,training)
            accuracy=Metrics.getAccuracy(output,train_y)
            data_loss=Metrics.get_loss(output,y_true)
            regularization_loss=LossFunctions.regularization_loss(self.trainable_layers)
            loss=data_loss+regularization_loss
            if not epoch % show_iter: 
                print(f'Epoch: {epoch:<5}  |  ' +f'Acc: {accuracy:.3f}  |  ' + f'loss: {loss:.3f}  |  ' + f'data_loss: {data_loss:.3f}  |  ' + f'reg_loss: {regularization_loss:.3f}  |  '+ f'lr: {self.optimizer.current_lr:.3f} ' )
            self.back_prop(output,y_true)
            self.optimize()
        output=self.predict(train_x,training)
        accuracy=Metrics.getAccuracy(output,train_y)
        data_loss=Metrics.get_loss(output,y_true)
        regularization_loss=LossFunctions.regularization_loss(self.trainable_layers)
        loss=data_loss+regularization_loss
        print(f'Epoch: {epochs:<5}  |  ' +f'Acc: {accuracy:.3f}  |  ' + f'loss: {loss:.3f}  |  ' + f'data_loss: {data_loss:.3f}  |  ' + f'reg_loss: {regularization_loss:.3f}  |  '+ f'lr: {self.optimizer.current_lr:.3f} ' )
          
   



    
    


