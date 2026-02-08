% zscoreTrainOnly.m
function [Xtr, Xva, Xte] = zscoreTrainOnly(Xtr0, Xva0, Xte0)
mu = mean(Xtr0, 1);
sg = std(Xtr0, 0, 1);
sg(sg == 0) = 1;

Xtr = (Xtr0 - mu) ./ sg;
Xva = (Xva0 - mu) ./ sg;
Xte = (Xte0 - mu) ./ sg;
end
