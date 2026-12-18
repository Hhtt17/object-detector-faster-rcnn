projectDir = fileparts(mfilename('fullpath'));
dataDir = fullfile(projectDir, 'dataset');
train_data = load(fullfile(dataDir, 'train', 'train_label.mat'));
gTruthTrain = train_data.gTruth;
gTruthTrain = rebaseGroundTruth(gTruthTrain, fullfile(dataDir, 'train'));
trainingData = objectDetectorTrainingData(gTruthTrain);

options = trainingOptions('adam', ...
    'MaxEpochs', 20, ...
    'MiniBatchSize', 8, ...
    'InitialLearnRate', 1e-4, ...
    'Shuffle', 'every-epoch', ...
    'VerboseFrequency', 5, ...
    'Plots', 'training-progress');

detector = trainFasterRCNNObjectDetector(trainingData, 'resnet18', options);

save(fullfile(dataDir, 'trainedDetector.mat'), 'detector');

lgraph = layerGraph(detector.Network);
net = dlnetwork(lgraph);
save(fullfile(dataDir, 'net.mat'), 'net');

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
        error('Missing training image: %s', newSourcePaths{k});
    end
end
dataSource = groundTruthDataSource(newSourcePaths);
gTruth = groundTruth(dataSource, gTruth.LabelDefinitions, gTruth.LabelData);
end
