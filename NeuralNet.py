import numpy as np
import keras
from keras.datasets import mnist
import matplotlib.pyplot as plt

np.random.seed(42) 

(train_data, train_labels), (test_data, test_labels) = mnist.load_data() #load mnist data
number = train_data.shape[0] #get number of pieces of training / test data
testNumber = test_data.shape[0]
train_data = train_data.reshape(number, 28*28) #reshape training and test data so can be used as input layer
test_data = test_data.reshape(testNumber, 28*28)

indicies = np.arange(number) #shuffle data
np.random.shuffle(indicies)

indicies = np.arange(testNumber)
np.random.shuffle(indicies)

shuffledTrainData = train_data[indicies]
shuffledTrainLabels = train_labels[indicies]

test_data = test_data[indicies]
test_labels = test_labels[indicies]

class nn:
    def __init__(self):
        
        self.layerSizes = [784,32,10] #intialise model params
        self.learningRate = 0.0008
        self.numOfLayers = len(self.layerSizes)-1
        
        self.weights = [np.random.randn(self.layerSizes[i+1],self.layerSizes[i]) * np.sqrt(2/(self.layerSizes[i])) for i in range(self.numOfLayers)] #decrease weights of layers with more inputs tp stop too large numbers - He intialaztion
 
        self.biases = [np.random.randn(self.layerSizes[i+1]) for i in range(self.numOfLayers)]
     

        

        self.vectorizedSigmoid = np.vectorize(self.sigmoid) #vectorize functions to use on arrays
        self.vectorizedCost = np.vectorize(self.cost)
        self.vectorizedSigmoidDeriv = np.vectorize(self.sigmoidDeriv)
        self.vectorizedCostDeriv = np.vectorize(self.costDeriv)
        self.vectorizedRelu = np.vectorize(self.relu)
        self.vectorizedReluDeriv = np.vectorize(self.reluDeriv)

    def getInput(self, data):
        self.layers = [np.zeros((self.layerSizes[i]), dtype=np.float64) for i in range(self.numOfLayers+1)] #reset activations
        self.layersPreSig = [np.zeros((self.layerSizes[i]), dtype=np.float64) for i in range(self.numOfLayers+1)]
        self.layers[0] = data/255.0 #normalize inputs to prevent large activations
        self.layersPreSig[0] = data
       


    def forward(self,layer):
  
        self.layersPreSig[layer+1] = np.dot(self.weights[layer], self.layers[layer]) + self.biases[layer] #forward pass
        if layer == self.numOfLayers-1:
            self.layers[layer+1] = self.vectorizedSigmoid(self.layersPreSig[layer+1]) #activation function relu on hidden layers, sigmoid on outer layer
        else:
            self.layers[layer+1] = self.vectorizedRelu(self.layersPreSig[layer+1])
        
    
    def sigmoid(self,x):
        if x > 10: #prevent overflow
            return 1
        if x < -10:
            return 0
        return 1/(1 + np.exp(-x))

    def cost(self,x,y):
        return (x-y)*(x-y) #MSE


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

    def relu(self, x):
        return max(0.1*x,x) #leaky relu
    
    def reluDeriv(self, x):
        if x < 0:
            return 0.01
        return 1
    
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
            
            grads= np.multiply(self.vectorizedReluDeriv(self.layersPreSig[layer]), self.inputsGrad[layer])
            self.biasesGrad[layer-1] = self.biasesGrad[layer-1] + grads
       
    
    def weightsGradient(self,layer):
    
        
       
        if layer == self.numOfLayers:
            constants = np.multiply(self.costGrad ,self.vectorizedSigmoidDeriv(self.layersPreSig[layer]))
            grads = np.outer(constants, self.layers[layer-1]) #each neuron in a layer will a constant depending on the derivtive respective to cost and sigmoid, the weights grad wil be this multipled by the activation energy of the where the weight connects to in the layer before 
            self.weightsGrad[layer-1] = self.weightsGrad[layer-1] + grads
        else:
            constants = np.multiply( self.inputsGrad[layer] ,self.vectorizedReluDeriv(self.layersPreSig[layer]))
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
            sigDir = self.vectorizedReluDeriv(self.layersPreSig[layer])
            
            for neuron in range(self.layerSizes[layer]):
                grad = self.weights[layer-1][neuron] *sigDir[neuron] * self.inputsGrad[layer][neuron]
                self.inputsGrad[layer-1] = self.inputsGrad[layer-1] + grad

    def backPropagation(self):
        for layer in range(self.numOfLayers, 0 , -1):
            #print(layer)
            self.inputsGradient(layer)
            self.biasGradient(layer)
            self.weightsGradient(layer)
            
    

    def learn(self):
        self.biases = [self.biases[i] + self.biasesGrad[i] * -1 * self.learningRate for i in range(len(self.biases))]
        self.weights = [self.weights[i] + self.weightsGrad[i] * -1 * self.learningRate for i in range(len(self.weights))]

    def trainBatch(self, batch_data, batch_labels, epoch):

        self.weightsGrad =  [np.zeros((self.layerSizes[i+1],self.layerSizes[i])) for i in range(self.numOfLayers)]
        self.biasesGrad = [np.zeros((self.layerSizes[i+1])) for i in range(self.numOfLayers)]
        self.inputsGrad = [np.zeros((self.layerSizes[i])) for i in range(self.numOfLayers+1)]
        for example in range(len(batch_data)):
            self.inputsGrad = [np.zeros((self.layerSizes[i])) for i in range(self.numOfLayers+1)]
            self.getInput(batch_data[example])
            self.forwardPass()
            
            self.calcCost(batch_labels[example])
            self.backPropagation()
       
            
         
          
          
            
        self.learn()

        #     print(sum(net.cost))
    def test(self):
        correct = 0
        for i in range(5000):
            self.getInput(test_data[i])
            self.forwardPass()
            output = np.argmax(self.layers[net.numOfLayers])
            if output == test_labels[i]:
                correct += 1
        return correct/5000
    
    def display(self):
        for i in range(5000,5020):
            net.getInput(test_data[i])
            net.forwardPass()
            image  = test_data[i].reshape(28,28)
            print(net.layers[net.numOfLayers])
            plt.imshow(image, cmap = 'gray')
            plt.title(f'Actual: {test_labels[i]}, predicted: {np.argmax(net.layers[net.numOfLayers])}')
            plt.show()
           

    
       

batchSize= 25

net = nn()

for h in range(10):
    print(h)
    for i in range(0,60000,batchSize):
        net.trainBatch(shuffledTrainData[i:i+batchSize],shuffledTrainLabels[i:i+batchSize], i)
    print(net.test())
      
        
        
 


# net.getInput(train_data[30005])
# net.forwardPass()
# print(net.layers[net.numOfLayers])
# print(train_labels[30005])



# net.getInput(train_data[40005])
# net.forwardPass()
# print(net.layers[net.numOfLayers])
# print(train_labels[40005])





# net.getInput(train_data[50005])
# net.forwardPass()
# print(net.layers)
# print(train_labels[50005])


#print(net.test())
net.display()




