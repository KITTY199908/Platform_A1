
function result = D_Q7_to_initial_params_192x16(q7Path, outputPath)

%D_Q7_TO_INITIAL_PARAMS_192X16
% 读取 Q7.csv 的4段hinge参数，无损展开为8段，并写出：
%   initial_params_192x16.csv
%
% 输出列：
%   [b, s1...s8, k1...k7]
%
% 用法：
%   D_Q7_to_initial_params_192x16
%   D_Q7_to_initial_params_192x16(q7Path, outputPath)

if nargin < 1 || isempty(q7Path)
    q7Path = fullfile(fileparts(mfilename('fullpath')), 'Q7.csv');
end
if nargin < 2 || isempty(outputPath)
    outputDir = fullfile( ...
        fileparts(mfilename('fullpath')), 'D_First_model_debug');
    outputPath = fullfile(outputDir, 'initial_params_192x16.csv');
else
    outputDir = fileparts(outputPath);
end

if ~isfile(q7Path)
    error('找不到Q7.csv：%s', q7Path);
end
if ~isempty(outputDir) && ~exist(outputDir, 'dir')
    mkdir(outputDir);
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

    % Q7第2/3/4列存在正值时优先使用直接拐点。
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
    error('Q7的k1、k2、k3必须严格递增，当前数据无法无损展开为8段。');
end

params8 = expand_4seg_to_8seg(params4, adcMax);
if any(diff(params8(:, 10:16), 1, 2) <= 0, 'all')
    error('8段展开后出现了非递增拐点。');
end

verifyError = verify_expansion(params4, params8, adcMax);
if verifyError > 1e-8
    error('4段到8段展开验证失败，最大误差为%.12g N。', verifyError);
end

paramColumns = [ ...
    {'b'}, ...
    arrayfun(@(i) sprintf('s%d', i), 1:8, 'UniformOutput', false), ...
    arrayfun(@(i) sprintf('k%d', i), 1:7, 'UniformOutput', false) ...
];
paramTable = array2table(params8, 'VariableNames', paramColumns);
writetable(paramTable, outputPath, 'Encoding', 'UTF-8');

fprintf('Q7文件：%s\n', q7Path);
fprintf('初始8段参数：%s\n', outputPath);
fprintf('参数形状：%d x %d\n', size(params8, 1), size(params8, 2));
fprintf('4->8段验证最大误差：%.12g N\n', verifyError);
fprintf('最小拐点间距：%.6f ADC\n', min(diff(params8(:, 10:16), 1, 2), [], 'all'));

result = struct();
result.q7Path = q7Path;
result.outputPath = outputPath;
result.params4 = params4;
result.params8 = params8;
result.verifyError = verifyError;
end


function data = read_numeric_csv(path, numHeaderLines)
try
    data = readmatrix(path, 'NumHeaderLines', numHeaderLines);
catch firstError
    try
        tableData = readtable(path, ...
            'VariableNamingRule', 'preserve');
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


function params8 = expand_4seg_to_8seg(params4, adcMax)
numChannels = size(params4, 1);
params8 = zeros(numChannels, 16);
params8(:, 1) = params4(:, 1);

for ch = 1:numChannels
    edges = [ ...
        0.0, ...
        params4(ch, 6), ...
        params4(ch, 7), ...
        params4(ch, 8), ...
        adcMax ...
    ];

    % 将4个新增拐点依次放入当前最长的原分段，避免在狭窄区域
    % 生成无意义的小间隔，同时保持原函数完全不变。
    subdivisions = ones(1, 4);
    for extra = 1:4
        currentLengths = diff(edges) ./ subdivisions;
        [~, index] = max(currentLengths);
        subdivisions(index) = subdivisions(index) + 1;
    end

    slopes = zeros(1, 8);
    knots = zeros(1, 7);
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

    params8(ch, 2:9) = slopes;
    params8(ch, 10:16) = knots;
end
end


function maxError = verify_expansion(params4, params8, adcMax)
grid = linspace(0.0, adcMax, 257);
x = repmat(grid(:), 1, size(params4, 1));
pred4 = hinge_eval(x, params4, 4);
pred8 = hinge_eval(x, params8, 8);
maxError = max(abs(pred4(:) - pred8(:)));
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
