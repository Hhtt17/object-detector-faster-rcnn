projectDir = fileparts(mfilename('fullpath'));
dataDir = fullfile(projectDir, 'dataset');
detectorData = load(fullfile(dataDir, 'trainedDetector.mat'));
detector = detectorData.detector;

testData = load(fullfile(dataDir, 'test', 'test_label.mat'));
gTruthTest = rebaseGroundTruth(testData.gTruth, fullfile(dataDir, 'test'));
testingData = objectDetectorTrainingData(gTruthTest);

classNames = string(testingData.Properties.VariableNames(2:end));
backgroundName = "Background";
categories = [classNames, backgroundName];
confusionMatrix = zeros(numel(categories));
iouThreshold = 0.5;

for imageIndex = 1:height(testingData)
    image = imread(testingData.imageFilename{imageIndex});
    [predictedBoxes, scores, predictedLabels] = detect(detector, image);
    predictedLabels = string(predictedLabels(:));

    trueBoxes = zeros(0, 4);
    trueLabels = strings(0, 1);
    for classIndex = 1:numel(classNames)
        boxes = testingData{imageIndex, classIndex + 1};
        if ~isempty(boxes)
            trueBoxes = [trueBoxes; boxes]; %#ok<AGROW>
            trueLabels = [trueLabels; repmat(classNames(classIndex), size(boxes, 1), 1)]; %#ok<AGROW>
        end
    end

    if isempty(predictedBoxes)
        detectedImage = image;
    else
        detectedImage = insertObjectAnnotation(image, 'Rectangle', predictedBoxes, cellstr(predictedLabels));
    end
    figure; imshow(detectedImage);
    title(sprintf('Image %d: Detection Result', imageIndex));

    usedTrueBoxes = false(numel(trueLabels), 1);
    usedPredictions = false(numel(predictedLabels), 1);
    if ~isempty(trueBoxes) && ~isempty(predictedBoxes)
        overlaps = bboxOverlapRatio(predictedBoxes, trueBoxes);
        [~, predictionOrder] = sort(scores, 'descend');
        for predictionIndex = predictionOrder(:)'
            availableOverlaps = overlaps(predictionIndex, :);
            availableOverlaps(usedTrueBoxes) = 0;
            [bestOverlap, trueIndex] = max(availableOverlaps);
            if bestOverlap < iouThreshold
                continue;
            end

            trueClassIndex = find(classNames == trueLabels(trueIndex), 1);
            predictedClassIndex = find(classNames == predictedLabels(predictionIndex), 1);
            if isempty(trueClassIndex) || isempty(predictedClassIndex)
                error('A label is not listed in the ground-truth class columns.');
            end
            confusionMatrix(trueClassIndex, predictedClassIndex) = ...
                confusionMatrix(trueClassIndex, predictedClassIndex) + 1;
            usedTrueBoxes(trueIndex) = true;
            usedPredictions(predictionIndex) = true;
        end
    end

    backgroundIndex = numel(categories);
    for predictionIndex = find(~usedPredictions)'
        predictedClassIndex = find(classNames == predictedLabels(predictionIndex), 1);
        confusionMatrix(backgroundIndex, predictedClassIndex) = ...
            confusionMatrix(backgroundIndex, predictedClassIndex) + 1;
    end
    for trueIndex = find(~usedTrueBoxes)'
        trueClassIndex = find(classNames == trueLabels(trueIndex), 1);
        confusionMatrix(trueClassIndex, backgroundIndex) = ...
            confusionMatrix(trueClassIndex, backgroundIndex) + 1;
    end
end

save(fullfile(dataDir, 'result.mat'), 'confusionMatrix', 'categories', 'iouThreshold');

function gTruth = rebaseGroundTruth(gTruth, imageDir)
% Rebuild the exported data source from image filenames for this checkout.
sourcePaths = gTruth.DataSource.Source;
if isstring(sourcePaths)
    sourcePaths = cellstr(sourcePaths);
end
newSourcePaths = cell(size(sourcePaths));
for k = 1:numel(sourcePaths)
    [~, fileName, extension] = fileparts(sourcePaths{k});
    newSourcePaths{k} = fullfile(imageDir, [fileName extension]);
    if exist(newSourcePaths{k}, 'file') ~= 2
        error('Missing test image: %s', newSourcePaths{k});
    end
end
dataSource = groundTruthDataSource(newSourcePaths);
gTruth = groundTruth(dataSource, gTruth.LabelDefinitions, gTruth.LabelData);
end
