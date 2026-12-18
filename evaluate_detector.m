projectDir = fileparts(mfilename('fullpath'));
dataDir = fullfile(projectDir, 'dataset');
detectorData = load(fullfile(dataDir, 'trainedDetector.mat'));
detector = detectorData.detector;

test_data = load(fullfile(dataDir, 'test', 'test_label.mat'));
gTruthTest = test_data.gTruth;
gTruthTest = rebaseGroundTruth(gTruthTest, fullfile(dataDir, 'test'));
testingData = objectDetectorTrainingData(gTruthTest);

predictedLabels = {};
trueLabels = {};

for i = 1:height(testingData)
    I = imread(testingData.imageFilename{i});
    [bboxes, scores, labels] = detect(detector, I);

    I_detected = insertObjectAnnotation(I, 'Rectangle', bboxes, cellstr(labels));
    figure; imshow(I_detected);
    title(sprintf('Image %d: Detection Result', i));

    if ~isempty(labels)
        predictedLabels = [predictedLabels; cellstr(labels(:))];
        trueLabelPerImage = testingData{i,3};  
        trueLabels = [trueLabels; repmat(trueLabelPerImage, numel(labels), 1)];
    end
end

save(fullfile(dataDir, 'result.mat'), 'predictedLabels', 'trueLabels');


function gTruth = rebaseGroundTruth(gTruth, imageDir)
% The exported groundTruth object stores original absolute image paths.
% Rebuild its data source from filenames so the repository works anywhere.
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
