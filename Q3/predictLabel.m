% predictLabel.m
function yhat = predictLabel(M, X, numTrees)
if nargin < 3
    lab = predict(M, X);
else
    lab = predict(M, X, 'Trees', 1:numTrees);
end

if iscell(lab)
    yhat = str2double(lab);
else
    yhat = double(lab);
end
end
