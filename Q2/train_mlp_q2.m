function [W1, b1, W2, b2, tLoss, vLoss] = train_mlp_q2(X_tr, Y_tr, X_vl, Y_vl, hSize, lr, pDrop, epochs)
    % X_*: d x N, Y_*: k x N

    [d, Ntr] = size(X_tr);
    k = size(Y_tr, 1);
    batchSize = 32;

    
    W1 = randn(hSize, d, 'like', X_tr) * sqrt(2/d);
    b1 = zeros(hSize, 1, 'like', X_tr);
    W2 = randn(k, hSize, 'like', X_tr) * sqrt(2/hSize);
    b2 = zeros(k, 1, 'like', X_tr);

    tLoss = zeros(epochs, 1);
    vLoss = zeros(epochs, 1);

    for ep = 1:epochs
        perm = randperm(Ntr);

        for i = 1:batchSize:Ntr
            j = min(i + batchSize - 1, Ntr);
            idx = perm(i:j);

            Xb = X_tr(:, idx);
            Yb = Y_tr(:, idx);

            % Forward (dropout ON)
            [Z1, H, ~, Yh, mask] = forward_prop_q2(Xb, W1, b1, W2, b2, pDrop, true);

            % Backward (your fixed scaling is in back_prop_q2.m)
            [dW1, db1, dW2, db2] = back_prop_q2(Xb, Yb, Z1, H, Yh, W2, mask, pDrop);

            % Update
            W1 = W1 - lr * dW1;
            b1 = b1 - lr * db1;
            W2 = W2 - lr * dW2;
            b2 = b2 - lr * db2;
        end

        % Loss tracking (dropout OFF)
        [~, ~, ~, Yh_tr] = forward_prop_q2(X_tr, W1, b1, W2, b2, 0, false);
        [~, ~, ~, Yh_vl] = forward_prop_q2(X_vl, W1, b1, W2, b2, 0, false);

        eps_ = 1e-10;
        tLoss(ep) = gather(-mean(sum(Y_tr .* log(Yh_tr + eps_), 1)));
        vLoss(ep) = gather(-mean(sum(Y_vl .* log(Yh_vl + eps_), 1)));
    end
end
