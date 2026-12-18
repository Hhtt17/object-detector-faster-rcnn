if exist('mobj', 'var')
    clear mobj
end

mobj = mobiledev;

projectDir = fileparts(mfilename('fullpath'));
dataDir = fullfile(projectDir, 'dataset');
detector = load(fullfile(dataDir, 'trainedDetector.mat')).detector;

c = camera(mobj, 'back');
img = snapshot(c, 'manual'); 

[bboxes, scores, labels] = detect(detector, img);

I_detected = insertObjectAnnotation(img, 'Rectangle', bboxes, cellstr(labels));

imshow(I_detected);
title('Object Detection Result');
