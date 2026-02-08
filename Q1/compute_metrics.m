function T = compute_metrics(actual, predicted)
    classes = unique(actual);
    numClasses = length(classes);
    precision = zeros(numClasses, 1);
    recall = zeros(numClasses, 1);
    f1Score = zeros(numClasses, 1);
    
    for i = 1:numClasses
        c = classes(i);
        tp = sum((actual == c) & (predicted == c));
        fp = sum((actual ~= c) & (predicted == c));
        fn = sum((actual == c) & (predicted ~= c));
        precision(i) = tp / (tp + fp + 1e-10);
        recall(i) = tp / (tp + fn + 1e-10);
        f1Score(i) = 2 * (precision(i) * recall(i)) / (precision(i) + recall(i) + 1e-10);
    end
    T = table(classes, precision, recall, f1Score, 'VariableNames', {'Class', 'Precision', 'Recall', 'F1_Score'});
end