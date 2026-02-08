% trainRF.m
function M = trainRF(Xtr, ytr, numTrees, mtry, minLeaf, predictorNames, useOOBImportance)
% Wrapper to train TreeBagger for classification 

if nargin < 7
    useOOBImportance = false;
end

% boolean -> 'on'/'off'
if islogical(useOOBImportance) || isnumeric(useOOBImportance)
    if useOOBImportance
        impFlag = 'on';
    else
        impFlag = 'off';
    end
elseif isstring(useOOBImportance) || ischar(useOOBImportance)
    impFlag = char(useOOBImportance);
else
    impFlag = 'off';
end

M = TreeBagger( ...
    numTrees, Xtr, ytr, ...
    'Method', 'classification', ...
    'NumPredictorsToSample', mtry, ...
    'MinLeafSize', minLeaf, ...
    'OOBPrediction', 'on', ...
    'PredictorNames', cellstr(predictorNames), ...
    'OOBPredictorImportance', impFlag ...
);
end
