function [dW1, db1, dW2, db2] = back_prop(X, Y, Z1, H, Y_hat, W2)
    % Number of samples in mini-batch
    m = size(X, 2);
    
    % Gradient of Cross-Entropy Loss with respect to Output layer scores
    dO = Y_hat - Y; 
    
    % Gradients for W2 and b2 
    dW2 = (1/m) * dO * H';
    db2 = (1/m) * sum(dO, 2);
    
    % Gradient for Hidden layer with ReLU derivative 
    dH = (W2' * dO) .* (Z1 > 0); 
    
    % Gradients for W1 and b1 
    dW1 = (1/m) * dH * X';
    db1 = (1/m) * sum(dH, 2);
end