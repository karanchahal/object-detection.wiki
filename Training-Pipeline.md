The training methodology for the project seeks to make training __easy__ and __fast__. 
Recently, techniques like __superconvergence__ and __cyclic learning rates__ have led to great improvements to the time for model convergence. 

This software seeks to use the state of the art training techniques.

## Learning Rate Finder

First introduced by Leslie N Smith(__link__)  of CLR (__link__) fame, the learning rate finder seeks to find the optimal learning rate to start the training for any dataset/architecture.

The technique is quite simple. 
For one epoch, 

1. Start with a __very small__ learning rate (around 1e-8) and _increase the learning rate linearly_.
2. __Plot the loss__ at each step of LR.
3. Stop the learning rate finder when loss __stops going down__ and starts increasing.

Some questions come to mind:

1. How do you increase the LR linearly?
2. When do you stop this process, if loss doesn't stop decreasing ?

__Ans 1__: The linear change policy of LR is given as follows. We have a init learning rate (~1e-8) and a final learning rate (8) (something large). Some sample code is given as follows: 

```python
num = 100 # the number of mini batches in an epoch
mult = (final_value / init_value) ** (1/num) # the lr multiplier
new_lr = old_lr*mult
```

__Ans 2__: This is a very rare scenario, if this does happened, then run the LR finder again, with the final_value a factor bigger. Generally a good final learning rate would be around 8.

The learning rate finder is great for finding an optimal learning rate to start with and also gives more __insight__ on how the model converges with the dataset.

We use the information from this learning rate finder to implement our 1 cycle policy that is described in the next session.

The code for the learning rate finder is given as follows:

```python
def findLR(model, optimizer, criterion, trainloader, final_value=10, init_value=1e-8):
    '''
      findLR plots the graph for the optimum learning rates for the model with the 
      corresponding dataset.
      The technique is quite simple. For one epoch,

      1. Start with a very small learning rate (around 1e-8) and increase the learning rate linearly.
      2. Plot the loss at each step of LR.
      3. Stop the learning rate finder when loss stops going down and starts increasing.
      
      A graph is created with the x axis having learning rates and the y axis
      having the losses.
      
      Arguments:
      1. model -  (torch.nn.Module) The deep learning pytorch network.
      2. optimizer: (torch.optim) The optimiser for the model eg: SGD,CrossEntropy etc
      3. criterion: (torch.nn) The loss function that is used for the model.
      4. trainloader: (torch.utils.data.DataLoader) The data loader that loads data in batches for input into model 
      5. final_value: (float) Final value of learning rate
      6. init_value: (float) Starting learning rate.
      
      Returns:
       Nothing
       
      Plots a matplotlib graph
      
    '''
    model.train()
    
    num = len(trainloader) - 1 # total number of batches
    mult = (final_value / init_value) ** (1/num)
    
    losses = []
    lrs = []
    
    avg_loss = 0.
    beta = 0.98
    
    optimizer.param_groups[0]['lr'] = init_value
    
    for batch_num, (inputs, targets) in enumerate(trainloader):
        
        batch_num += 1 # for non zero value
        inputs, targets = inputs.to(device), targets.to(device) # convert to cuda for GPU usage
        optimizer.zero_grad() # clear gradients
        outputs = model(inputs) # forward pass
        loss = criterion(outputs, targets) # compute loss
       
        
        #Compute the smoothed loss to create a clean graph
        avg_loss = beta * avg_loss + (1-beta) *loss.item()
        smoothed_loss = avg_loss / (1 - beta**batch_num)
        
        #Record the best loss
        if smoothed_loss < best_loss or batch_num==1:
            best_loss = smoothed_loss
        
        # append loss and learning rates for plotting
        lrs.append(math.log10(lr))
        losses.append(smoothed_loss)
        
        # Stop if the loss is exploding
        if batch_num > 1 and smoothed_loss > 4 * best_loss:
            break
        
        # backprop for next step
        loss.backward()
        optimizer.step()
        
        # update learning rate
        lr = mult*lr
        
    plt.xlabel('Learning Rates')
    plt.ylabel('Losses')
    plt.plot(lrs,losses)
    plt.show()
```

## One cycle Policy

The one cycle policy states the one can converge a model in far lesser time than the norm, hence achieving something called __superconvergence__. An example of __superconvergence__ is in training the cifar10 dataset.
Using the _1 Cycle Policy_, the network is converged to a 93% accuracy in as less as 20 epochs with a batch size of 150.

This is vastly better than the 500 epochs using the manual learning rate steps of __0.1 for 1-150 epochs__, __0.01 to 150-300 epochs__ to __0.001 to 300-500 epochs__ with a batch size of 150.

All results have been tested on the Colab notebook with a single GPU (Nvidia Tesla K80) of ~11 GB.


# Learning Rates

# Optimiser

# Differential learning Rates

# Batch Sizes

# Visualisation

# Test Loss vs Train Loss

