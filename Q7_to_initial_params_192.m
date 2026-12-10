function result = Q7_to_initial_params_192(q7Path, outputPath)
%Q7_TO_INITIAL_PARAMS_192
% Q7.csv -> 任意分段数hinge初始参数矩阵。
%
% 全局变量 HINGE_NUM_SEGMENTS 决定输出分段数。
% 输出列格式：
%   [b, s1...sS, k1...k(S-1)]
clc;clear;close all;

global HINGE_NUM_SEGMENTS
HINGE_NUM_SEGMENTS = 10;   % 修改此处即可固定新的分段数，要求 >= 4

if nargin < 1 || isempty(q7Path)
    q7Path = fullfile(fileparts(mfilename('fullpath')), 'Q7.csv');
end

numSegments = HINGE_NUM_SEGMENTS;
if numSegments < 4 || numSegments ~= fix(numSegments)
    error('HINGE_NUM_SEGMENTS必须是>=4的整数。');
end

if nargin < 2 || isempty(outputPath)
    outputPath = fullfile( ...
        fileparts(mfilename('fullpath')), ...
        sprintf('initial_params_192x%d.csv', 2 * numSegments));
end
outputDir = fileparts(outputPath);
if ~isempty(outputDir) && ~exist(outputDir, 'dir')
    mkdir(outputDir);
end
if ~isfile(q7Path)
    error('找不到Q7.csv：%s', q7Path);
end

numChannels = 192;
adcMax = 4095;
raw = read_numeric_csv(q7Path, 1);
if size(raw, 1) ~= numChannels
    error('Q7.csv应有192行数据，实际为%d行。', size(raw, 1));
end
if size(raw, 2) < 17
    error('Q7.csv至少需要17列，实际为%d列。', size(raw, 2));
end

params4 = zeros(numChannels, 8);
for ch = 1:numChannels
    row = raw(ch, :);
    s1 = row(7);
    s2 = row(10);
    s3 = row(13);
    s4 = row(16);

    k1 = inverse_knot(row(8), row(11), s1, s2);
    k2 = inverse_knot(row(11), row(14), s2, s3);
    k3 = inverse_knot(row(14), row(17), s3, s4);
    kCsv = row(2:4);
    if any(kCsv > 0)
        k1 = kCsv(1);
        k2 = kCsv(2);
        k3 = kCsv(3);
    end

    k1 = min(max(k1, 0.0), adcMax);
    k2 = min(max(k2, 0.0), adcMax);
    k3 = min(max(k3, 0.0), adcMax);
    slopes = max([s1, s2, s3, s4], 1e-6);
    params4(ch, :) = [0.0, slopes, k1, k2, k3];
end

if any(~isfinite(params4(:)))
    error('Q7转换后的4段参数中存在NaN/Inf。');
end
if any(diff(params4(:, 6:8), 1, 2) <= 0, 'all')
    error('Q7的k1、k2、k3必须严格递增。');
end

paramsTarget = expand_4seg(params4, numSegments, adcMax);
if any(diff(paramsTarget(:, (2 + numSegments):end), 1, 2) <= 0, 'all')
    error('展开后出现了非递增拐点。');
end

verifyError = verify_expansion( ...
    params4, paramsTarget, 4, numSegments, adcMax);
if verifyError > 1e-8
    error('4->%d段展开验证失败，最大误差%.12g N。', ...
        numSegments, verifyError);
end

columns = [ ...
    {'b'}, ...
    arrayfun(@(i) sprintf('s%d', i), 1:numSegments, ...
        'UniformOutput', false), ...
    arrayfun(@(i) sprintf('k%d', i), 1:(numSegments - 1), ...
        'UniformOutput', false) ...
];
writetable(array2table(paramsTarget, 'VariableNames', columns), ...
    outputPath, 'Encoding', 'UTF-8');

fprintf('分段数：%d\n', numSegments);
fprintf('初始参数：%s\n', outputPath);
fprintf('参数形状：%d x %d\n', ...
    size(paramsTarget, 1), size(paramsTarget, 2));
fprintf('展开验证最大误差：%.12g N\n', verifyError);

result = struct();
result.numSegments = numSegments;
result.q7Path = q7Path;
result.outputPath = outputPath;
result.params4 = params4;
result.params = paramsTarget;
result.verifyError = verifyError;
end


function data = read_numeric_csv(path, numHeaderLines)
try
    data = readmatrix(path, 'NumHeaderLines', numHeaderLines);
catch firstError
    try
        tableData = readtable(path, 'VariableNamingRule', 'preserve');
        data = table2array(tableData);
    catch secondError
        error('CSV读取失败：%s\n%s\n%s', ...
            path, firstError.message, secondError.message);
    end
end
if ~isnumeric(data)
    error('文件%s未能读取为数值矩阵。', path);
end
while ~isempty(data) && all(isnan(data(end, :)))
    data(end, :) = [];
end
while ~isempty(data) && all(isnan(data(:, end)))
    data(:, end) = [];
end
end


function knot = inverse_knot(intercept1, intercept2, slope1, slope2)
if abs(slope1 - slope2) > 1e-10
    knot = (intercept2 - intercept1) / (slope1 - slope2);
else
    knot = 0.0;
end
end


function output = expand_4seg(params4, numSegments, adcMax)
numChannels = size(params4, 1);
output = zeros(numChannels, 2 * numSegments);
output(:, 1) = params4(:, 1);

for ch = 1:numChannels
    edges = [ ...
        0.0, ...
        params4(ch, 6), ...
        params4(ch, 7), ...
        params4(ch, 8), ...
        adcMax ...
    ];

    subdivisions = ones(1, 4);
    for extra = 1:(numSegments - 4)
        currentLengths = diff(edges) ./ subdivisions;
        [~, index] = max(currentLengths);
        subdivisions(index) = subdivisions(index) + 1;
    end

    slopes = zeros(1, numSegments);
    knots = zeros(1, numSegments - 1);
    slopeIndex = 1;
    knotIndex = 1;

    for segment = 1:4
        count = subdivisions(segment);
        for sub = 1:count
            slopes(slopeIndex) = params4(ch, segment + 1);
            slopeIndex = slopeIndex + 1;
            if sub < count
                low = edges(segment);
                high = edges(segment + 1);
                knots(knotIndex) = ...
                    low + (high - low) * sub / count;
                knotIndex = knotIndex + 1;
            end
        end
        if segment < 4
            knots(knotIndex) = edges(segment + 1);
            knotIndex = knotIndex + 1;
        end
    end

    output(ch, 2:(1 + numSegments)) = slopes;
    output(ch, (2 + numSegments):end) = knots;
end
end


function maxError = verify_expansion( ...
    paramsA, paramsB, segmentsA, segmentsB, adcMax)
grid = linspace(0.0, adcMax, 513);
x = repmat(grid(:), 1, size(paramsA, 1));
predA = hinge_eval(x, paramsA, segmentsA);
predB = hinge_eval(x, paramsB, segmentsB);
maxError = max(abs(predA(:) - predB(:)));
end


function output = hinge_eval(x, params, numSegments)
slopes = params(:, 2:(1 + numSegments));
knots = params(:, (2 + numSegments):(2 * numSegments));
xp = max(x, 0);
output = params(:, 1)' + bsxfun(@times, xp, slopes(:, 1)');
for segment = 2:numSegments
    deltaSlope = slopes(:, segment) - slopes(:, segment - 1);
    output = output + bsxfun( ...
        @times, ...
        max(bsxfun(@minus, xp, knots(:, segment - 1)'), 0), ...
        deltaSlope');
end
output = max(output, 0);
end
