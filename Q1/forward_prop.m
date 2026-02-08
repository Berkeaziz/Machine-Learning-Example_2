function [Z1, H, O, Y_hat] = forward_prop(X, W1, b1, W2, b2)
    % Z1 = W1*x + b1: Linear transformation for hidden layer
    Z1 = W1 * X + b1;
    
    % H = sigma(Z1): ReLU activation function 
    H = max(0, Z1); 
    
    % O = W2*h + b2: Linear transformation for output layer 
    O = W2 * H + b2;
    
    % Y_hat = softmax(O): Probability conversion 
    shiftO = O - max(O); % Stability shift for softmax
    Y_hat = exp(shiftO) ./ sum(exp(shiftO)); 
end