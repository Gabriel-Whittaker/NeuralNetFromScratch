import numpy as np
import keras
from keras.datasets import mnist

(train_data, train_labels), (test_data, test_labels) = mnist.load_data()
number = train_data.shape[0]
train_data = train_data.reshape(number, 28*28)


class nn:
    def __init__(self):
        
        self.layerSizes = [784,16,16,10]
        self.learningRate = 0.1
        self.numOfLayers = len(self.layerSizes)-1
        self.inputs = []
        self.weights = [np.random.uniform(low=-1,high=1,size=(self.layerSizes[i+1],self.layerSizes[i])) for i in range(self.numOfLayers)]
        self.biases = [np.random.uniform(low=-1,high=1,size=(self.layerSizes[i+1])) for i in range(self.numOfLayers)]
     
        self.actual = np.array([8,9])
        
        #self.layers[0] = self.inputs
        self.vectorizedSigmoid = np.vectorize(self.sigmoid)
        self.vectorizedCost = np.vectorize(self.cost)
        self.vectorizedSigmoidDeriv = np.vectorize(self.sigmoidDeriv)
        self.vectorizedCostDeriv = np.vectorize(self.costDeriv)

    def getInput(self, data):
        self.layers = [np.zeros((self.layerSizes[i])) for i in range(self.numOfLayers+1)]
        self.layersPreSig = [np.zeros((self.layerSizes[i])) for i in range(self.numOfLayers+1)]
        self.layers[0] = data
        self.layersPreSig[0] = data
       


    def forward(self,layer):
        self.layersPreSig[layer+1] = np.dot(self.weights[layer], self.layers[layer]) + self.biases[layer]
        self.layers[layer+1] = self.vectorizedSigmoid(self.layersPreSig[layer+1])
    
    def sigmoid(self,x):
        return 1/(1 + np.exp(-x))

    def cost(self,x,y):
        return (x-y)*(x-y)


    def forwardPass(self):
        for layer in range(self.numOfLayers):
            self.forward(layer)
    
    def calcCost(self,actual):
      
        actualValues = np.zeros(10)
        actualValues[actual] = 1
        self.cost = self.vectorizedCost(self.layers[self.numOfLayers], actualValues)
        self.calcCostDeriv(actual)
       
      

    def sigmoidDeriv(self, x):
        return self.sigmoid(x) * (1-self.sigmoid(x))
    
    def costDeriv(self,x, y):
        return 2 * (x - y)
    
    def calcCostDeriv(self, actual):
        actualValues = np.zeros(10)
        actualValues[actual] = 1
        self.costGrad = self.vectorizedCostDeriv(self.layers[self.numOfLayers], actualValues)
        

    def biasGradient(self, layer):
        if layer == self.numOfLayers:
            
            grads = np.multiply(self.vectorizedSigmoidDeriv(self.layersPreSig[layer]),self.costGrad)
       
            self.biasesGrad[layer-1] = self.biasesGrad[layer-1] + grads
        else:
            grads= np.multiply(self.vectorizedSigmoidDeriv(self.layersPreSig[layer]), self.inputsGrad[layer])
            self.biasesGrad[layer-1] = self.biasesGrad[layer-1] + grads
        
    
    def weightsGradient(self,layer):
        #for neuron i
        
       
        if layer == self.numOfLayers:
            constants = np.multiply(self.costGrad ,self.vectorizedSigmoidDeriv(self.layersPreSig[layer]))
            grads = np.outer(constants, self.layers[layer-1]) #each neuron in a layer will a constant depending on the derivtive respective to cost and sigmoid, the weights grad wil be this multipled by the activation energy of the where the weight connects to in the layer before 
            self.weightsGrad[layer-1] = self.weightsGrad[layer-1] + grads
        else:
            constants = np.multiply( self.inputsGrad[layer] ,self.vectorizedSigmoidDeriv(self.layersPreSig[layer]))
            grads = np.outer(constants, self.layers[layer-1]) 
            self.weightsGrad[layer-1] = self.weightsGrad[layer-1] + grads
    
    def inputsGradient(self,layer):
        #for each neuron i in layer:
        if layer == self.numOfLayers:
            sigDir = self.vectorizedSigmoidDeriv(self.layersPreSig[layer])
            
            for neuron in range(self.layerSizes[layer]):
                grad = self.weights[layer-1][neuron] *sigDir[neuron] * self.costGrad[neuron]
                self.inputsGrad[layer-1] = self.inputsGrad[layer-1] + grad
        else:
            sigDir = self.vectorizedSigmoidDeriv(self.layersPreSig[layer])
            
            for neuron in range(self.layerSizes[layer]):
                grad = self.weights[layer-1][neuron] *sigDir[neuron] * self.inputsGrad[layer][neuron]
                self.inputsGrad[layer-1] = self.inputsGrad[layer-1] + grad

    def backPropagation(self):
        for layer in range(self.numOfLayers, 0 , -1):
            self.biasGradient(layer)
            self.weightsGradient(layer)
            self.inputsGradient(layer)
    

    def learn(self):
       
        self.biases = [self.biases[i] + self.biasesGrad[i] * -1 * self.learningRate for i in range(len(self.biases))]
        self.weights = [self.weights[i] + self.weightsGrad[i] * -1 * self.learningRate for i in range(len(self.weights))]

    def trainBatch(self, batch_data, batch_labels):
        
        self.weightsGrad =  [np.zeros((self.layerSizes[i+1],self.layerSizes[i])) for i in range(self.numOfLayers)]
        self.biasesGrad = [np.zeros((self.layerSizes[i+1])) for i in range(self.numOfLayers)]
        self.inputsGrad = [np.zeros((self.layerSizes[i])) for i in range(self.numOfLayers+1)]
        for example in range(len(batch_data)):
            self.getInput(batch_data[example])
            self.forwardPass()
            self.calcCost(batch_labels[example])
            self.backPropagation()
        self.learn()
        print(np.average(self.cost))



net = nn()

for i in range(0,10000,10):
    net.trainBatch(train_data[i:i+10],train_labels[i:i+10])
    