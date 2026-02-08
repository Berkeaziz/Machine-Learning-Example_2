% readUCIHeart.m
function T = readUCIHeart(filename, varNames)
raw = readlines(filename);
raw = raw(strlength(raw) > 0);

n = numel(raw);
p = numel(varNames);
M = nan(n, p);

for i = 1:n
    parts = split(strtrim(raw(i)), ",");
    if numel(parts) ~= p
        continue;
    end
    for j = 1:p
        s = strtrim(parts(j));
        if s == "?"
            M(i,j) = NaN;
        else
            M(i,j) = str2double(s);
        end
    end
end

T = array2table(M, 'VariableNames', cellstr(varNames));
end
