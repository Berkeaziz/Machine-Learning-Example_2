% saveFigureBoth.m
function saveFigureBoth(hFig, outDir, baseName)

if nargin < 1 || isempty(hFig), hFig = gcf; end
if nargin < 3, baseName = "figure"; end

pngPath = fullfile(outDir, baseName + ".png");
figPath = fullfile(outDir, baseName + ".fig");


set(hFig, 'Color', 'w');
exportgraphics(hFig, pngPath, 'Resolution', 300);
savefig(hFig, figPath);
end
