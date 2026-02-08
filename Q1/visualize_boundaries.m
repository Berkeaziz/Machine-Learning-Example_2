fprintf('PCA analysis and Boundary Visualization starting...\n');

% 1. Dimensionality Reduction with PCA
% We use the normalized data from your main script
[coeff, score, ~] = pca(gather(X_all)); 
X_pca = score(:, 1:2); % Take first 2 principal components for 2D plot

% Normalize PCA scores for stable training
X_pca = (X_pca - mean(X_pca)) ./ (std(X_pca) + 1e-6);

% 2. Setup Data for Visualization
% Using a subset for faster plotting
trainIdx_v = trainIdx(1:min(1000, length(trainIdx))); 
X_v = X_pca(trainIdx_v, :);
Y_v = Y_all_num(trainIdx_v);
Y_v_onehot = dummyvar(Y_v + 1)';

% 3. Train a 2D-Input MLP for Visualization
% Architecture: 2 Inputs (PCs) -> 10 Hidden -> 10 Outputs
inputSize_v = 2; hiddenSize = 10; outputSize = 10;
W1_v = randn(hiddenSize, inputSize_v) * sqrt(2/inputSize_v);
b1_v = zeros(hiddenSize, 1);
W2_v = randn(outputSize, hiddenSize) * sqrt(2/hiddenSize);
b2_v = zeros(outputSize, 1);

fprintf('Training 2D-Boundary model (50 epochs)...\n');
for ep = 1:50
    % Full batch training for visualization simplicity
    [Z1, H, O, Yh] = forward_prop(X_v', W1_v, b1_v, W2_v, b2_v);
    [dW1, db1, dW2, db2] = back_prop(X_v', Y_v_onehot, Z1, H, Yh, W2_v);
    
    W1_v = W1_v - 0.1 * dW1; b1_v = b1_v - 0.1 * db1;
    W2_v = W2_v - 0.1 * dW2; b2_v = b2_v - 0.1 * db2;
end

% 4. Create Grid for Decision Surface
xRange = linspace(min(X_pca(:,1))-1, max(X_pca(:,1))+1, 150);
yRange = linspace(min(X_pca(:,2))-1, max(X_pca(:,2))+1, 150);
[xx, yy] = meshgrid(xRange, yRange);
gridData = [xx(:), yy(:)];

% Predict on grid
[~, ~, ~, gridScores] = forward_prop(gridData', W1_v, b1_v, W2_v, b2_v);
[~, gridLabels] = max(gridScores);
gridLabels = reshape(gridLabels, size(xx));

% 5. Plotting
figure('Name', 'Decision Boundaries (PCA Plane)', 'Position', [100, 100, 800, 600]);

[~, hContour] = contourf(xx, yy, gridLabels, 'LineStyle', 'none');
hContour.FaceAlpha = 0.3; 

hold on;
gscatter(X_v(:,1), X_v(:,2), Y_v, 'kcyrmgbwkcy', '.', 8);
title('Figure 1.7: Custom MLP Decision Boundaries in 2D PCA Space');
xlabel('Principal Component 1'); ylabel('Principal Component 2');
legend('Regions', '0','1','2','3','4','5','6','7','8','9', 'Location', 'eastoutside');
grid on;

fprintf('Visualization completed! You can now add this to Section 1.6.\n');