projectDir = fileparts(mfilename('fullpath'));
dataDir = fullfile(projectDir, 'dataset');
result = load(fullfile(dataDir, 'result.mat'));
cm = result.confusionMatrix;
categories = cellstr(result.categories);

figure;
confusionchart(cm, categories, 'RowSummary', 'off', 'ColumnSummary', 'off');
title(sprintf('Detection Confusion Matrix (IoU >= %.1f)', result.iouThreshold));

cmNorm = cm ./ sum(cm, 2);
cmNorm(isnan(cmNorm)) = 0;

figure;
imagesc(cmNorm);
colormap('parula');
colorbar;
axis equal;
axis tight;
xticks(1:numel(categories));
yticks(1:numel(categories));
xticklabels(categories);
yticklabels(categories);
xlabel('Predicted Labels');
ylabel('True Labels');
title('Normalized Detection Confusion Matrix');

for row = 1:size(cmNorm, 1)
    for column = 1:size(cmNorm, 2)
        text(column, row, sprintf('%.2f', cmNorm(row, column)), ...
            'HorizontalAlignment', 'center', ...
            'Color', 'black', ...
            'FontWeight', 'bold');
    end
end

saveas(gcf, fullfile(dataDir, 'confusion_matrix_normalized.png'));
