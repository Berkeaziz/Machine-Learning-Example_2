%% ML Homework II - Q2: Impact of Hyperparameters and Regularization in MLP
clear; clc; close all;

scriptPath = fileparts(mfilename('fullpath'));
outDir = fullfile(scriptPath, 'Q2_Results');
if ~exist(outDir, 'dir'), mkdir(outDir); end

%% 1) Data Preparation
fprintf('Loading and normalizing Digits dataset...\n');
[XTrainImg, YTrain, ~] = digitTrain4DArrayData;
[XTestImg,  YTest,  ~] = digitTest4DArrayData;

% X_all: N x d (rows = samples)
X_all = [reshape(XTrainImg, [], size(XTrainImg,4))'; ...
         reshape(XTestImg,  [], size(XTestImg,4))'];
Y_all = [YTrain; YTest];  

% Normalize: zero mean / unit variance (per feature)
X_all = double(X_all);
X_all = (X_all - mean(X_all, 1)) ./ (std(X_all, 0, 1) + 1e-6);

% One-hot: 10 x N
Y_onehot = dummyvar(double(Y_all))';

% Mandatory split: divideblock 70/15/15
[trInd, vlInd, tsInd] = divideblock(size(X_all, 1), 0.7, 0.15, 0.15);

% Manual MLP expects d x N 
X_tr = gpuArray(X_all(trInd, :)');  Y_tr = gpuArray(Y_onehot(:, trInd));
X_vl = gpuArray(X_all(vlInd, :)');  Y_vl = gpuArray(Y_onehot(:, vlInd));
X_ts = gpuArray(X_all(tsInd, :)');  Y_ts = gpuArray(Y_onehot(:, tsInd)); % for robust acc

%% 2) Manual MLP Scenarios
% {Name, Hidden, LR, Dropout, Figure#}
scen = {
    'Baseline', 10, 0.01,  0,   1;
    'Variant1', 10, 0.001, 0,   2;
    'Variant2', 20, 0.01,  0,   3;
    'Variant3', 10, 0.01,  0.2, 4
};

summary = table();

for s = 1:size(scen, 1)
    name = scen{s,1};
    h    = scen{s,2};
    lr   = scen{s,3};
    p    = scen{s,4};
    fNum = scen{s,5};

    fprintf('Training %s (Figure %d)...\n', name, fNum);

    % Train manual MLP (mini-batch=32 inside, epochs=100)
    [W1, b1, W2, b2, tL, vL] = train_mlp_q2(X_tr, Y_tr, X_vl, Y_vl, h, lr, p, 100);

    % Test accuracy (one-hot compare)
    [~, ~, ~, Yh_ts] = forward_prop_q2(X_ts, W1, b1, W2, b2, 0, false);
    predIdx = vec2ind(gather(Yh_ts));  % 1..10
    trueIdx = vec2ind(gather(Y_ts));   % 1..10
    acc = mean(predIdx(:) == trueIdx(:)) * 100;

    % Figure 1-4
    fig = figure('Visible','off');
    plot(tL, 'LineWidth', 1.5); hold on;
    plot(vL, '--', 'LineWidth', 1.5);
    title(sprintf('Figure %d: %s Loss Curves (Acc: %.2f%%)', fNum, name, acc));
    xlabel('Epochs'); ylabel('Cross-Entropy Loss');
    legend('Train Loss','Val Loss'); grid on;
    saveas(fig, fullfile(outDir, sprintf('Figure_%d.png', fNum)));
    close(fig);

    summary = [summary; table({name}, acc, 'VariableNames', {'Model','Test_Accuracy'})];
end

%% 3) Task 5: MATLAB built-in MLP with TRUE dropout p=0.2 (trainNetwork)
fprintf('Training MATLAB built-in MLP (trainNetwork) + Dropout p=0.2 (Figure 5)...\n');

% Exact same split as divideblock
Xtr_dl = X_all(trInd, :);   Ytr_dl = Y_all(trInd);
Xvl_dl = X_all(vlInd, :);   Yvl_dl = Y_all(vlInd);
Xts_dl = X_all(tsInd, :);   Yts_dl = Y_all(tsInd);

d = size(X_all, 2);

layers = [
    featureInputLayer(d, "Name","in")
    fullyConnectedLayer(10, "Name","fc1")
    reluLayer("Name","relu")
    dropoutLayer(0.2, "Name","drop")
    fullyConnectedLayer(10, "Name","fc2")
    softmaxLayer("Name","sm")
    classificationLayer("Name","ce")
];

opts = trainingOptions("sgdm", ...
    "InitialLearnRate", 0.01, ...
    "MaxEpochs", 100, ...
    "MiniBatchSize", 32, ...
    "Shuffle", "never", ...
    "ValidationData", {Xvl_dl, Yvl_dl}, ...
    "ValidationFrequency", 50, ...   
    "Verbose", false, ...
    "Plots", "none");

[netDL, infoDL] = trainNetwork(Xtr_dl, Ytr_dl, layers, opts);

% Test accuracy
YP = classify(netDL, Xts_dl);
acc_net = mean(YP == Yts_dl) * 100;

% --- Figure 5: plot train loss (per-iteration) and val loss (non-NaN points) ---
trLoss = infoDL.TrainingLoss;
valLoss = infoDL.ValidationLoss;

fig5 = figure('Visible','off');
it = 1:numel(trLoss);
plot(it, trLoss, 'LineWidth', 1.0); hold on;

valIt = find(~isnan(valLoss));
plot(valIt, valLoss(valIt), '--', 'LineWidth', 2.0);

title(sprintf('Figure 5: MATLAB Built-in Loss Curves (Acc: %.2f%%)', acc_net));
xlabel('Iterations'); ylabel('Cross-Entropy Loss');
legend('Train Loss','Val Loss'); grid on;
saveas(fig5, fullfile(outDir, 'Figure_5.png'));
close(fig5);

summary = [summary; table({'MATLAB_net'}, acc_net, 'VariableNames', {'Model','Test_Accuracy'})];

%% 4) Save results
writetable(summary, fullfile(outDir, 'Q2_Accuracy_Results.csv'));
disp(summary);
