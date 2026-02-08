function [dW1, db1, dW2, db2] = back_prop_q2(X, Y, Z1, H, Yh, W2, mask, pDrop)

    m = size(X, 2);
    dO  = (Yh - Y) / m;       
    dW2 = dO * H';             
    db2 = sum(dO, 2);         
    dH = W2' * dO;             

    if pDrop > 0
        dH = dH .* mask;
    end
    
    dZ1 = dH .* (Z1 > 0);     
    dW1 = dZ1 * X';            
    db1 = sum(dZ1, 2);         
end
