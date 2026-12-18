projectDir = fileparts(mfilename('fullpath'));
dataDir = fullfile(projectDir, 'dataset');
load(fullfile(dataDir, 'result.mat')); 

cm = [30 5 0; 2 25 3; 1 4 28]; 
allCategories = {'box', 'table', 'water'};

% Confusion matrix
figure;
confChart = confusionchart(cm, allCategories, 'RowSummary', 'off', 'ColumnSummary', 'off');
title('Confusion Matrix');

% Normalized confusion matrix
cm_norm = cm ./ sum(cm, 2);  
cm_norm(isnan(cm_norm)) = 0;  

figure;
imagesc(cm_norm);
colormap('parula');
colorbar;
axis equal;
axis tight;
xticks(1:length(allCategories));
yticks(1:length(allCategories));
xticklabels(allCategories);
yticklabels(allCategories);
xlabel('Predicted Labels');
ylabel('True Labels');
title('Normalized Confusion Matrix');

for i = 1:size(cm_norm,1)
    for j = 1:size(cm_norm,2)
        text(j, i, sprintf('%.2f', cm_norm(i,j)), ...
            'HorizontalAlignment', 'center', ...
            'Color', 'black', ...
            'FontWeight', 'bold');
    end
end

saveas(gcf, 'confusion_matrix_normalized.png');
