% accuracyCurveTreeBagger.m
function acc = accuracyCurveTreeBagger(M, X, y)
T = M.NumTrees;
acc = zeros(T,1);

for k = 1:T
    yhat = predictLabel(M, X, k);
    acc(k) = mean(yhat == y);
end
end
