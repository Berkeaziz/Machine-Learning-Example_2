%% Q3_Main.m  (figures + results auto-save)
clear; clc; close all;
rng(42);

%% Paths 
rootDir = fileparts(mfilename('fullpath'));
dataDir = fullfile(rootDir, "Data");

runTag = datestr(now,'yyyymmdd_HHMMSS');
outDir = fullfile(rootDir, "Q3_outputs_" + string(runTag));
if ~exist(outDir), mkdir(outDir); end

%% Dataset
file = fullfile(dataDir, "processed.cleveland.data");
varNames = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach", ...
            "exang","oldpeak","slope","ca","thal","target"];
assert(isfile(file), "File not found: %s", file);

T = readUCIHeart(file, varNames);
T = rmmissing(T);

X = T{:,1:end-1};
y = double(T{:,end} > 0);

%% Split 70/15/15
N = size(X,1);
idx = randperm(N);
nTr = round(0.70*N);
nVa = round(0.15*N);

trIdx = idx(1:nTr);
vaIdx = idx(nTr+1:nTr+nVa);
teIdx = idx(nTr+nVa+1:end);

Xtr0 = X(trIdx,:); ytr = y(trIdx);
Xva0 = X(vaIdx,:); yva = y(vaIdx);
Xte0 = X(teIdx,:); yte = y(teIdx);

%% Normalize (train stats)
[Xtr, Xva, Xte] = zscoreTrainOnly(Xtr0, Xva0, Xte0);

d = size(Xtr,2);
m_sqrt = max(1, floor(sqrt(d)));
m_half = max(1, floor(d/2));

%% Helper to save figures
saveFig = @(h, name) saveFigureBoth(h, outDir, name);

%% Baseline: 100 trees, m=sqrt(d), minLeaf=1
M_base = trainRF(Xtr, ytr, 100, m_sqrt, 1, varNames(1:end-1), true);

accTr_base = accuracyCurveTreeBagger(M_base, Xtr, ytr);
accVa_base = accuracyCurveTreeBagger(M_base, Xva, yva);
accTe_base = mean(predictLabel(M_base, Xte) == yte);

h = figure;
plot(1:100, accTr_base, 'LineWidth', 1.5); hold on;
plot(1:100, accVa_base, 'LineWidth', 1.5);
grid on; xlabel("Number of Trees"); ylabel("Accuracy");
title("Baseline (100 trees, m=\surd d, minLeaf=1)");
legend("Train","Validation","Location","best");
saveFig(h, "baseline_acc_curve");

%% Variant 1: 50 trees, m=sqrt(d), minLeaf=1
M_v1 = trainRF(Xtr, ytr, 50, m_sqrt, 1, varNames(1:end-1), false);
accTr_v1 = accuracyCurveTreeBagger(M_v1, Xtr, ytr);
accVa_v1 = accuracyCurveTreeBagger(M_v1, Xva, yva);
accTe_v1 = mean(predictLabel(M_v1, Xte) == yte);

h = figure;
plot(1:50, accTr_v1, 'LineWidth', 1.5); hold on;
plot(1:50, accVa_v1, 'LineWidth', 1.5);
grid on; xlabel("Number of Trees"); ylabel("Accuracy");
title("Variant 1 (50 trees, m=\surd d, minLeaf=1)");
legend("Train","Validation","Location","best");
saveFig(h, "variant1_acc_curve");

%% Variant 2: 100 trees, m=d/2, minLeaf=1
M_v2 = trainRF(Xtr, ytr, 100, m_half, 1, varNames(1:end-1), false);
accTr_v2 = accuracyCurveTreeBagger(M_v2, Xtr, ytr);
accVa_v2 = accuracyCurveTreeBagger(M_v2, Xva, yva);
accTe_v2 = mean(predictLabel(M_v2, Xte) == yte);

h = figure;
plot(1:100, accTr_v2, 'LineWidth', 1.5); hold on;
plot(1:100, accVa_v2, 'LineWidth', 1.5);
grid on; xlabel("Number of Trees"); ylabel("Accuracy");
title("Variant 2 (100 trees, m=d/2, minLeaf=1)");
legend("Train","Validation","Location","best");
saveFig(h, "variant2_acc_curve");

%% Variant 3: 100 trees, m=sqrt(d), minLeaf=5
M_v3 = trainRF(Xtr, ytr, 100, m_sqrt, 5, varNames(1:end-1), false);
accTr_v3 = accuracyCurveTreeBagger(M_v3, Xtr, ytr);
accVa_v3 = accuracyCurveTreeBagger(M_v3, Xva, yva);
accTe_v3 = mean(predictLabel(M_v3, Xte) == yte);

h = figure;
plot(1:100, accTr_v3, 'LineWidth', 1.5); hold on;
plot(1:100, accVa_v3, 'LineWidth', 1.5);
grid on; xlabel("Number of Trees"); ylabel("Accuracy");
title("Variant 3 (100 trees, m=\surd d, minLeaf=5)");
legend("Train","Validation","Location","best");
saveFig(h, "variant3_acc_curve");

%% Feature Importance (baseline)
imp = M_base.OOBPermutedPredictorDeltaError;
[impSorted, ord] = sort(imp, "descend");
featNames = varNames(1:end-1);

h = figure;
bar(impSorted);
grid on;
xticks(1:numel(ord));
xticklabels(featNames(ord));
xtickangle(45);
ylabel("OOB Permuted \DeltaError");
title("Feature Importance (Baseline)");
saveFig(h, "baseline_feature_importance");

topK = min(8, numel(ord));
topTable = table(featNames(ord(1:topK))', impSorted(1:topK)', ...
    'VariableNames', {'Feature','Importance'});

%% Save numeric results + models
results = struct();
results.runTag = runTag;
results.outDir = outDir;
results.N = N;
results.split = struct('train', nTr, 'val', nVa, 'test', N - nTr - nVa);
results.m = struct('sqrt_d', m_sqrt, 'd_over_2', m_half);

results.testAcc = struct( ...
    'baseline', accTe_base, ...
    'variant1', accTe_v1, ...
    'variant2', accTe_v2, ...
    'variant3', accTe_v3);

results.curves = struct( ...
    'baseline_train', accTr_base, 'baseline_val', accVa_base, ...
    'v1_train', accTr_v1, 'v1_val', accVa_v1, ...
    'v2_train', accTr_v2, 'v2_val', accVa_v2, ...
    'v3_train', accTr_v3, 'v3_val', accVa_v3);

results.featureImportance = struct( ...
    'allFeatures', featNames, ...
    'scores', imp, ...
    'sortedFeatures', featNames(ord), ...
    'sortedScores', impSorted, ...
    'topTable', topTable);

save(fullfile(outDir, "results.mat"), "results");
writetable(topTable, fullfile(outDir, "top_features.csv"));


save(fullfile(outDir, "models.mat"), "M_base", "M_v1", "M_v2", "M_v3", "-v7.3");


fprintf("\nSaved outputs to:\n%s\n", outDir);
fprintf("\n=== TEST ACCURACIES ===\n");
fprintf("Baseline : %.4f\n", accTe_base);
fprintf("Variant 1: %.4f\n", accTe_v1);
fprintf("Variant 2: %.4f\n", accTe_v2);
fprintf("Variant 3: %.4f\n", accTe_v3);


