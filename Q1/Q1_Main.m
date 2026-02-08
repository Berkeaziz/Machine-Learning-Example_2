%% Machine Learning for Electrical and Electronics Engineering


clear; clc; close all;


scriptPath = fileparts(mfilename('fullpath'));
outputFolder = fullfile(scriptPath, 'Q1_Results');

% Create directory if it does not exist
if ~exist(outputFolder, 'dir'), mkdir(outputFolder); end
modelFile = fullfile(outputFolder, 'trained_models_q1.mat');

%% 1. Data Preparation
fprintf('Loading and Normalizing Digit dataset...\n');
[XTrainImg, YTrain, ~] = digitTrain4DArrayData; 
[XTestImg, YTest, ~] = digitTest4DArrayData;

% Flatten 28x28 images into 784-dimensional vectors
X_all = [reshape(XTrainImg, [], size(XTrainImg, 4))'; reshape(XTestImg, [], size(XTestImg, 4))'];
Y_all = [YTrain; YTest];

% Normalization: Zero mean and unit variance 
X_all = (double(X_all) - mean(double(X_all))) ./ (std(double(X_all)) + 1e-6);
Y_all_num = double(Y_all) - 1; 
Y_all_onehot = dummyvar(Y_all_num + 1)';

% Data Splitting: 70% Training, 15% Validation, 15% Test 
nSamples = size(X_all, 1);
rng(42); 
idx = randperm(nSamples);
trainIdx = idx(1:round(0.7*nSamples));
valIdx = idx(round(0.7*nSamples)+1:round(0.85*nSamples));
testIdx = idx(round(0.85*nSamples)+1:end);

% GPU Preparation
X_train = gpuArray(X_all(trainIdx, :)'); Y_train = gpuArray(Y_all_onehot(:, trainIdx));
X_val = gpuArray(X_all(valIdx, :)');     Y_val = gpuArray(Y_all_onehot(:, valIdx));
X_test = gpuArray(X_all(testIdx, :)');   Y_test_labels = Y_all_num(testIdx);

%% 2. Training Logic
if exist(modelFile, 'file')
    fprintf('Trained models found! Loading results...\n');
    load(modelFile);
else
    fprintf('Starting Custom MLP training (100 epochs, LR=0.01)...\n');
    inputSize = 784; hiddenSize = 10; outputSize = 10; 
    learningRate = 0.01; epochs = 100; batchSize = 32;
    
    W1 = gpuArray(randn(hiddenSize, inputSize) * sqrt(2/inputSize));
    b1 = gpuArray(zeros(hiddenSize, 1));
    W2 = gpuArray(randn(outputSize, hiddenSize) * sqrt(2/hiddenSize));
    b2 = gpuArray(zeros(outputSize, 1));
    trainLoss = zeros(epochs, 1); valLoss = zeros(epochs, 1);
    
    figLive = figure('Name', 'Custom MLP Training Progress');
    hTrain = animatedline('Color', 'r', 'LineWidth', 2, 'DisplayName', 'Training Loss');
    hVal = animatedline('Color', 'b', 'LineStyle', '--', 'LineWidth', 1.5, 'DisplayName', 'Validation Loss');
    xlabel('Epoch'); ylabel('Cross-Entropy Loss'); grid on; legend;
    
    for ep = 1:epochs
        p = randperm(size(X_train, 2));
        for i = 1:batchSize:size(X_train, 2)
            batchIdx = p(i:min(i+batchSize-1, end));
            [Z1, H, O, Y_hat] = forward_prop(X_train(:, batchIdx), W1, b1, W2, b2); 
            [dW1, db1, dW2, db2] = back_prop(X_train(:, batchIdx), Y_train(:, batchIdx), Z1, H, Y_hat, W2);
            W1 = W1 - learningRate * dW1; b1 = b1 - learningRate * db1; 
            W2 = W2 - learningRate * dW2; b2 = b2 - learningRate * db2;
        end
        [~,~,~,Yh_tr] = forward_prop(X_train, W1, b1, W2, b2);
        [~,~,~,Yh_v] = forward_prop(X_val, W1, b1, W2, b2);
        trainLoss(ep) = gather(-sum(sum(Y_train .* log(Yh_tr + 1e-10))) / size(X_train, 2));
        valLoss(ep) = gather(-sum(sum(Y_val .* log(Yh_v + 1e-10))) / size(X_val, 2));
        addpoints(hTrain, ep, trainLoss(ep));
        addpoints(hVal, ep, valLoss(ep));
        drawnow;
    end
    saveas(figLive, fullfile(outputFolder, 'Figure1_2_Custom_Loss.png'));
    
    fprintf('Training MATLAB trainnet...\n');
    layers = [featureInputLayer(784), fullyConnectedLayer(10), reluLayer, fullyConnectedLayer(10), softmaxLayer];
    options = trainingOptions('sgdm', 'InitialLearnRate', 0.01, 'MaxEpochs', 100, ...
        'MiniBatchSize', 32, 'ValidationData', {gather(X_val'), categorical(Y_all_num(valIdx))}, ...
        'ExecutionEnvironment', 'gpu', 'Plots', 'training-progress', 'Verbose', false);
    [net, info] = trainnet(gather(X_train'), categorical(Y_all_num(trainIdx)), layers, "crossentropy", options);
    save(modelFile, 'W1', 'b1', 'W2', 'b2', 'trainLoss', 'valLoss', 'net', 'info');
end

%% 3. Performance Evaluation & Visualization
fprintf('Generating final evaluation metrics...\n');

% Figure: MATLAB trainnet Loss Curves
fig2 = figure('Name', 'MATLAB trainnet Loss');
history = info.TrainingHistory;
lossVar = 'Loss'; if ~ismember(lossVar, history.Properties.VariableNames), lossVar = 'TrainingLoss'; end
plot(history.Iteration, history.(lossVar), 'b', 'DisplayName', 'Training Loss'); hold on;
if ismember('ValidationLoss', history.Properties.VariableNames)
    plot(history.Iteration, history.ValidationLoss, 'r--', 'DisplayName', 'Validation Loss');
end
title('Figure 1.3: MATLAB trainnet Loss Evolution'); xlabel('Iteration'); ylabel('Loss'); legend; grid on;
saveas(fig2, fullfile(outputFolder, 'Figure1_3_Trainnet_Loss.png'));

% --- Predictions ---
[~,~,~,Yh_custom_scores] = forward_prop(X_test, W1, b1, W2, b2);
[~, Yp_custom] = max(Yh_custom_scores); Yp_custom = gather(Yp_custom' - 1);
Yp_net_scores = predict(net, gather(X_test'));
[~, Yp_net] = max(Yp_net_scores, [], 2); Yp_net = Yp_net - 1;

% Figure: Confusion Matrix Comparison
figCM = figure('Name', 'Confusion Matrix Comparison', 'Position', [100, 100, 1200, 500]);
subplot(1,2,1); confusionchart(Y_test_labels, Yp_custom, 'Title', 'Custom MLP Confusion Matrix');
subplot(1,2,2); confusionchart(Y_test_labels, Yp_net, 'Title', 'MATLAB trainnet Confusion Matrix');
saveas(figCM, fullfile(outputFolder, 'Figure1_4_Combined_Confusion.png'));

% --- Detailed Metrics Calculation ---
fprintf('Calculating Metrics for both models...\n');
metrics_Custom = compute_metrics(Y_test_labels, Yp_custom);
metrics_Net = compute_metrics(Y_test_labels, Yp_net);

% Save metric tables
writetable(metrics_Custom, fullfile(outputFolder, 'Metrics_Table_CustomMLP.csv'));
writetable(metrics_Net, fullfile(outputFolder, 'Metrics_Table_MATLAB_trainnet.csv'));

% --- Final Comparison Summary ---
acc_custom = (sum(Yp_custom == Y_test_labels)/length(Y_test_labels))*100;
acc_net = (sum(Yp_net == Y_test_labels)/length(Y_test_labels))*100;
avg_f1_custom = mean(metrics_Custom.F1_Score);
avg_f1_net = mean(metrics_Net.F1_Score);

Summary = table(["Custom MLP"; "MATLAB trainnet"], ...
                [acc_custom; acc_net], ...
                [avg_f1_custom; avg_f1_net], ...
                'VariableNames', ["Model", "Accuracy_Percent", "Mean_F1_Score"]);

writetable(Summary, fullfile(outputFolder, 'Accuracy_F1_Comparison_Summary.csv'));
disp('--- Final Performance Summary ---');
disp(Summary);
fprintf('All files successfully saved in: %s\n', outputFolder);