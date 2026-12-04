
def train(epochs, model, xs, ys, learning_rate):
    for epoch in range(epochs):

        #forward pass 
        loss = 0.0
        ypred = [] 
        for x in xs: 
            ypred.append(model(x))
        
        for ytrue, yout in zip(ys, ypred):  #ytrue, ys - values that we want to get;  yout, ypred - values that ml gives 
            loss += (yout - ytrue)**2
       

        #backward
        for p in model.parameters():
            p.grad = 0.0
        loss.backward()

        #update
        for p in model.parameters():
            p.data += (-learning_rate) * p.grad

        print(epoch, loss.data)

    return f"loss: {loss.data}, \nys = {ypred}"



        

        




    

    
        
       



