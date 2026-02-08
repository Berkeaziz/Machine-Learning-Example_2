function [Z1, H, O, Yh, mask] = forward_prop_q2(X, W1, b1, W2, b2, pDrop, isTraining)
    % X: d x m
    % Returns: Z1(hxm), H(hxm), O(kxm), Yh(kxm), mask(hxm)

    % Hidden layer
    Z1 = W1 * X + b1;      
    H  = max(0, Z1);       

    mask = ones(size(H), 'like', H);
    if isTraining && pDrop > 0
        keepProb = 1 - pDrop;
        mask = (rand(size(H), 'like', H) < keepProb) / keepProb; 
        H = H .* mask;
    end

    O = W2 * H + b2;       
    O = O - max(O, [], 1); 
    ex = exp(O);
    Yh = ex ./ sum(ex, 1);
end
