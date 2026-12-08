function result = optimize_calibration_matlab()
%OPTIMIZE_CALIBRATION_MATLAB
% 192通道柔性压阻触觉传感器分段线性标定优化（MATLAB版）
%
% 逻辑对应 optimize_calibration.py：
%   1) 读取 Q7.csv，提取 [b,s1,s2,s3,s4,k1,k2,k3]
%   2) 读取 training_data.csv（第1列总力，后192列ADC）
%   3) Softplus / Sigmoid 参数化，构建四段 hinge 函数
%   4) 固定随机种子划分训练集和验证集，构造50-bin逆频率权重
%   5) 多起点优化：Q7原始起点 + 随机扰动起点
%   6) AdamW：前30%冻结拐点，之后解冻；学习率warmup和平台调度
%   7) 验证集早停，恢复验证集最优参数
%   8) L-BFGS（有限记忆 + Strong-Wolfe线搜索）精调
%   9) 多起点按验证集MSE选择最优结果并保存CSV/指标
%
% MATLAB实现说明：
%   - 不依赖 Deep Learning Toolbox。对 hinge、Softplus、Sigmoid 和损失
%     函数使用解析梯度，AdamW / L-BFGS 更新由本文件实现。
%   - 不依赖 Optimization Toolbox。
%   - 算法流程和损失定义对应Python版；由于 MATLAB 与 NumPy 的随机数
%     发生器不同，相同seed不保证产生完全相同的随机划分和扰动值。
%
% 使用方法：
%   1) 修改下面“用户配置”中的三个路径。
%   2) 将本文件与 Q7.csv、training_data.csv 放在同一目录，或填写绝对路径。
%   3) MATLAB命令行运行：result = optimize_calibration_matlab();
%
% 数据格式：
%   Q7.csv：首行为表头，之后192行；至少17列。
%           Python原程序的0基列索引6/9/12/15对应MATLAB第7/10/13/16列（斜率）；
%           0基列索引1/2/3对应MATLAB第2/3/4列（优先拐点）。
%   training_data.csv：首行为表头；第1列force，后192列ADC。
%
% 注意：本版保留Python脚本目前的行为，包括：
%   - Q7非正斜率在逆Softplus前被clip到1e-6；
%   - reg_loss以每次LearnableHingeModel收到的起点参数为参照；起点1是Q7，
%     其余起点则是各自扰动后的参数；
%   - forward输出经过max(raw,0)，因此neg_penalty当前恒为0；
%   - 总体指标在全部有效数据（训练+验证）上计算，不是独立测试集指标。
%   - loss/validation均按样本一一对应计算，不使用张量广播。
%   - ADC(F)饱和对应反向标定F(ADC)的斜率不递减，即
%     s1 <= s2 <= s3 <= s4；该规律通过相对软约束实现。

clc;clear;close all;

%% ====================== 用户配置 ======================
cfg.q7Path       = fullfile(pwd, 'Q7.csv');
cfg.trainingPath = fullfile(pwd, 'training_data.csv');
cfg.outputDir    = fullfile(pwd, 'optimization_debug_matlab');

cfg.numChannels = 192;
cfg.adcMax      = 4095.0;

% 与 optimize_calibration.py 保持一致的默认值
cfg.epochs       = 5000;
cfg.learningRate = 0.03;
cfg.regularization = 1e-6;
cfg.nStarts      = 10;

% 训练策略
cfg.minKGap       = 25.0;
cfg.slopeOrderWeight = 2.0;
cfg.warmupRatio   = 0.10;
cfg.freezeKRatio  = 0.30;
cfg.evalEvery     = 100;
cfg.lbfgsSteps    = 60;
cfg.valRatio      = 0.20;
cfg.patience      = 10;
cfg.randomSeed    = 42;

% 默认按完整连续加载片段进行分层训练/验证划分。
% 可选：'group' 或 'random'。
cfg.splitMode = 'group';
cfg.groupLowForceThreshold = 0.15;
cfg.groupMinRestSamples = 3;

% AdamW设置（PyTorch AdamW默认betas/epsilon；weight_decay=0）
cfg.adamBeta1 = 0.9;
cfg.adamBeta2 = 0.999;
cfg.adamEps   = 1e-8;
cfg.gradClipNorm = 1.0;

% ReduceLROnPlateau设置
cfg.schedulerFactor   = 0.5;
cfg.schedulerPatience = 20;
cfg.schedulerThreshold = 1e-4;
cfg.schedulerMinLR    = 1e-6;

% L-BFGS设置：对应PyTorch LBFGS默认history_size=100、Strong-Wolfe
cfg.lbfgsHistorySize = 100;
cfg.lbfgsMaxLineSearch = 25;
cfg.lbfgsMaxEvalFactor = 1.25;
cfg.lbfgsToleranceGrad = 1e-7;
cfg.lbfgsToleranceChange = 1e-9;
cfg.lbfgsC1 = 1e-4;
cfg.lbfgsC2 = 0.9;
cfg.lbfgsInitialStep = 0.1;

%% ============================== 主流程 ==============================
if ~isfile(cfg.q7Path)
    error('找不到Q7.csv：%s', cfg.q7Path);
end
if ~isfile(cfg.trainingPath)
    error('找不到training_data.csv：%s', cfg.trainingPath);
end
if cfg.epochs <= 0 || cfg.learningRate <= 0 || cfg.regularization < 0 || cfg.nStarts <= 0
    error('epochs、learningRate、nStarts必须大于0，regularization不能小于0。');
end

rng(cfg.randomSeed, 'twister');

fprintf('\n%s\n', repmat('=', 1, 76));
fprintf('192通道分段线性标定模型 - MATLAB参数优化\n');
fprintf('%s\n', repmat('=', 1, 76));
fprintf('Q7初始参数：%s\n', cfg.q7Path);
fprintf('训练数据：  %s\n', cfg.trainingPath);
fprintf('迭代次数：  %d\n', cfg.epochs);
fprintf('学习率：    %.6g\n', cfg.learningRate);
fprintf('正则系数：  %.8g\n', cfg.regularization);
fprintf('多起点数：  %d\n', cfg.nStarts);
fprintf('输出目录：  %s\n', cfg.outputDir);

startTime = tic;

initParams = load_q7_initial_params(cfg.q7Path, cfg);
[X, y] = load_training_data(cfg.trainingPath, cfg);

if size(X, 2) ~= size(initParams, 1)
    error('通道数量不匹配：训练数据有%d通道，Q7参数有%d通道。', ...
        size(X, 2), size(initParams, 1));
end

worker = struct();
worker.X = X;
worker.y = y;
worker.initParams = initParams;
worker.cfg = cfg;

result = run_multistart(worker);
save_results(result, cfg.outputDir, cfg);

fprintf('\n总耗时：%.2f 秒\n', toc(startTime));
fprintf('MATLAB优化程序运行结束。\n');
end


%% ========================================================================
%  Q7.csv初始参数读取
%  ========================================================================
function params = load_q7_initial_params(path, cfg)
fprintf('\n%s\n', repmat('=', 1, 76));
fprintf('[步骤1] 加载初始参数模型 Q7.csv\n');
fprintf('%s\n', repmat('=', 1, 76));
fprintf('文件路径：%s\n', path);

raw = read_numeric_csv(path, 1);
if size(raw, 1) ~= cfg.numChannels
    error('Q7.csv通道数应为%d，实际读取到%d行。', cfg.numChannels, size(raw, 1));
end
if size(raw, 2) < 17
    error('Q7.csv至少需要17列，实际只有%d列。', size(raw, 2));
end

params = zeros(cfg.numChannels, 8);
epsDenom = 1e-10;
for ch = 1:cfg.numChannels
    row = raw(ch, :);

    % Python iloc[6,9,12,15] -> MATLAB列[7,10,13,16]
    s1 = row(7);
    s2 = row(10);
    s3 = row(13);
    s4 = row(16);

    % 根据相邻线段斜率和纵轴截距（连续分段直线的截距）反算拐点。
    % Python: (row[10]-row[7])/(s1-s2)，换成MATLAB列索引为(11-8)/(s1-s2)。
    if abs(s1 - s2) > epsDenom
        k1 = (row(11) - row(8)) / (s1 - s2);
    else
        k1 = 0.0;
    end
    if abs(s2 - s3) > epsDenom
        k2 = (row(14) - row(11)) / (s2 - s3);
    else
        k2 = 0.0;
    end
    if abs(s3 - s4) > epsDenom
        k3 = (row(17) - row(14)) / (s3 - s4);
    else
        k3 = 0.0;
    end

    %在两种拐点获取方式之间进行选择，优先使用 Q7.csv 中直接提供的拐点；如果没有可用的直接拐点数据，则使用斜率和截距反算拐点。
    % 压强直推各点初始坐标
    kCsv = row(2:4);
    if any(kCsv > 0)
        k1 = kCsv(1);
        k2 = kCsv(2);
        k3 = kCsv(3);
    end

    k1 = min(max(k1, 0.0), cfg.adcMax);
    k2 = min(max(k2, 0.0), cfg.adcMax);
    k3 = min(max(k3, 0.0), cfg.adcMax);

    % b固定为0，不参与优化
    params(ch, :) = [0.0, s1, s2, s3, s4, k1, k2, k3];
end

if any(isnan(params(:)) | isinf(params(:)))
    bad = find(isnan(params) | isinf(params));
    error('Q7.csv参数中存在NaN/Inf，线性索引示例：%s', mat2str(bad(1:min(10,end))'));
end

fprintf('初始参数矩阵形状：%d × %d\n', size(params,1), size(params,2));
fprintf('参数列：[b,s1,s2,s3,s4,k1,k2,k3]\n');
slopeValues = params(:,2:5);
knotValues = params(:,6:8);
fprintf('斜率范围：%.8g ~ %.8g\n', min(slopeValues(:)), max(slopeValues(:)));
fprintf('拐点范围：%.3f ~ %.3f\n', min(knotValues(:)), max(knotValues(:)));
gaps = diff(params(:,6:8), 1, 2);
fprintf('拐点间隔最小值：%.3f ADC\n', min(gaps(:)));
invalidSlopeCount = nnz(params(:,2:5) <= 0);
if invalidSlopeCount > 0
    fprintf('[提示] Q7中有%d个非正斜率；当前模型会在逆Softplus初始化时将其clip到1e-6。\n', invalidSlopeCount);
end
end


%% ========================================================================
%  training_data.csv读取
%  ========================================================================
function [X, y] = load_training_data(path, cfg)
fprintf('\n%s\n', repmat('=', 1, 76));
fprintf('[步骤2] 加载训练数据 training_data.csv\n');
fprintf('%s\n', repmat('=', 1, 76));
fprintf('文件路径：%s\n', path);

raw = read_numeric_csv(path, 1);
expectedCols = cfg.numChannels + 1;
if size(raw, 2) < expectedCols
    error('训练数据列数不足：至少需要%d列（1列force + %d列ADC），实际%d列。', ...
        expectedCols, cfg.numChannels, size(raw, 2));
end

yAll = raw(:, 1);
XAll = raw(:, 2:(1 + cfg.numChannels));
validMask = ~(isnan(yAll) | isinf(yAll)) & all(~(isnan(XAll) | isinf(XAll)), 2);
invalidCount = sum(~validMask);
y = single(yAll(validMask));
X = single(XAll(validMask, :));

if numel(y) < 10
    error('有效训练样本只有%d条，至少需要10条。', numel(y));
end
if any(y < 0)
    fprintf('[警告] 训练数据中存在负力值，请检查压力机基线或数据格式。\n');
end
if any(abs(double(y) + 1.0) < 1e-8)
    fprintf('[警告] 存在约-1 N的样本；force_weight=1/(Y+1)可能产生极大权重。\n');
end

fprintf('原始数据行数：%d\n', size(raw,1));
fprintf('剔除无效行数：%d\n', invalidCount);
fprintf('有效样本数：%d\n', numel(y));
fprintf('X形状：%d × %d\n', size(X,1), size(X,2));
fprintf('y形状：%d × 1\n', numel(y));
fprintf('力值范围：%.6f ~ %.6f N\n', min(y), max(y));
xValues = double(X(:));
fprintf('ADC范围：%.3f ~ %.3f\n', min(xValues), max(xValues));
end


%% ========================================================================
%  通用CSV数值读取
%  ========================================================================
function data = read_numeric_csv(path, numHeaderLines)
% readmatrix会跳过首行表头，并将后续数据读为数值矩阵。
try
    data = readmatrix(path, 'NumHeaderLines', numHeaderLines);
catch firstError
    try
        T = readtable(path, 'VariableNamingRule', 'preserve');
        data = table2array(T);
    catch secondError
        error('CSV读取失败：%s\nreadmatrix错误：%s\nreadtable错误：%s', ...
            path, firstError.message, secondError.message);
    end
end
if ~isnumeric(data)
    error('文件%s未能读取为纯数值矩阵，请检查CSV是否混入非数值数据列。', path);
end
% 移除完全为空的尾行/尾列，保留中间含NaN的样本供上游过滤。
while ~isempty(data) && all(isnan(data(end,:)))
    data(end,:) = [];
end
while ~isempty(data) && all(isnan(data(:,end)))
    data(:,end) = [];
end
end


%% ========================================================================
%  参数变换：物理参数 <-> 无约束参数
%  theta为192×7：[z_s1,z_s2,z_s3,z_s4,z_k1,z_k2,z_k3]
%  ========================================================================
function theta = encode_params(initParams, cfg)
% 与Python版LearnableHingeModel.__init__一致。
% 斜率：先clip到eps，再做Softplus逆变换；
% 拐点：先归一化并clip到(eps,1-eps)，再做Sigmoid逆变换。
epsValue = 1e-6;
numCh = size(initParams, 1);
theta = zeros(numCh, 7);

for j = 1:4
    v = max(initParams(:, j+1), epsValue);
    % log(exp(v)-1)的稳定形式：v + log(1-exp(-v))
    theta(:, j) = v + log(-expm1(-v));
end
for j = 1:3
    p = initParams(:, j+5) ./ cfg.adcMax;
    p = min(max(p, epsValue), 1.0 - epsValue);
    theta(:, j+4) = log(p ./ (1.0 - p));
end
end

function params = decode_params(theta, cfg)
% Softplus正变换：斜率严格为正；Sigmoid正变换：拐点位于(0,4095)。
sp = stable_softplus(theta(:,1:4)) + 1e-6;
sigK = stable_sigmoid(theta(:,5:7));
k = cfg.adcMax .* sigK;
params = [zeros(size(theta,1),1), sp, k];
end

function y = stable_softplus(x)
y = max(x, 0) + log1p(exp(-abs(x)));
end

function y = stable_sigmoid(x)
y = zeros(size(x));
pos = (x >= 0);
y(pos) = 1 ./ (1 + exp(-x(pos)));
ex = exp(x(~pos));
y(~pos) = ex ./ (1 + ex);
end


%% ========================================================================
%  Hinge模型前向传播
%  ========================================================================
function [channelForce, totalForce, raw] = hinge_forward(X, params)
% X: B×192；params: 192×8；输出channelForce: B×192。
Xp = max(double(X), 0);
s1 = params(:,2)';
s2 = params(:,3)';
s3 = params(:,4)';
s4 = params(:,5)';
k1 = params(:,6)';
k2 = params(:,7)';
k3 = params(:,8)';

r1 = max(bsxfun(@minus, Xp, k1), 0);
r2 = max(bsxfun(@minus, Xp, k2), 0);
r3 = max(bsxfun(@minus, Xp, k3), 0);

raw = bsxfun(@times, Xp, s1) ...
    + bsxfun(@times, r1, (s2 - s1)) ...
    + bsxfun(@times, r2, (s3 - s2)) ...
    + bsxfun(@times, r3, (s4 - s3));

% 对应PyTorch forward末尾：torch.clamp(raw, min=0.0)
channelForce = max(raw, 0);
totalForce = sum(channelForce, 2);
end


%% ========================================================================
%  损失函数及对无约束参数theta的解析梯度
%  ========================================================================
function [loss, parts, gradTheta] = loss_and_grad( ...
    theta, X, Y, sampleWeights, initParams, regValue, cfg, freezeKnots)
% 损失与Python版OptimWorker._loss保持一致：
%   mse = mean((pred-Y).^2 .* (1./(Y+1)) .* sampleWeights)
%   neg_penalty = mean(relu(-channelForce))
%   order_loss = 5*mean(relu(gap-(k2-k1))+relu(gap-(k3-k2)))
%   slope_order_loss = weight*mean(relu((s1-s2)/(s1+s2))+...)
%   reg_loss = regValue*sum_j mean((current_j-init_j).^2), b不参与
%
% 由于forward先做max(raw,0)，neg_penalty在当前实现下恒为0。
% 这里仍保留该损失项，确保损失定义与Python脚本一致。

numSamples = size(X,1);
numCh = size(X,2);
params = decode_params(theta, cfg);

Xp = max(double(X), 0);
s1 = params(:,2)'; s2 = params(:,3)';
s3 = params(:,4)'; s4 = params(:,5)';
k1 = params(:,6)'; k2 = params(:,7)'; k3 = params(:,8)';

r1 = max(bsxfun(@minus, Xp, k1), 0);
r2 = max(bsxfun(@minus, Xp, k2), 0);
r3 = max(bsxfun(@minus, Xp, k3), 0);
raw = bsxfun(@times, Xp, s1) ...
    + bsxfun(@times, r1, (s2 - s1)) ...
    + bsxfun(@times, r2, (s3 - s2)) ...
    + bsxfun(@times, r3, (s4 - s3));
channelForce = max(raw, 0);
pred = sum(channelForce, 2);

Y = double(Y(:));
sampleWeights = double(sampleWeights(:));
forceWeight = 1.0 ./ (Y + 1.0);  % 提高低力值的权重
residual = pred - Y;
combinedWeight = forceWeight .* sampleWeights;
mse = mean((residual .^ 2) .* combinedWeight);
negPenalty = mean(max(-channelForce(:), 0));  %  负力值惩罚项

k = params(:,6:8);
gap12 = k(:,2) - k(:,1);
gap23 = k(:,3) - k(:,2);
orderPenalty12 = max(cfg.minKGap - gap12, 0);
orderPenalty23 = max(cfg.minKGap - gap23, 0);
orderLoss = 5.0 * mean(orderPenalty12 + orderPenalty23);

% ADC(F)饱和：ADC随力先快后慢，等价于F(ADC)的反向斜率不递减。
slopeParams = params(:,2:5);
slopeDen12 = slopeParams(:,1) + slopeParams(:,2) + 1e-8;
slopeDen23 = slopeParams(:,2) + slopeParams(:,3) + 1e-8;
slopeDen34 = slopeParams(:,3) + slopeParams(:,4) + 1e-8;
slopePenalty12 = max((slopeParams(:,1) - slopeParams(:,2)) ./ slopeDen12, 0);
slopePenalty23 = max((slopeParams(:,2) - slopeParams(:,3)) ./ slopeDen23, 0);
slopePenalty34 = max((slopeParams(:,3) - slopeParams(:,4)) ./ slopeDen34, 0);
slopeOrderLoss = cfg.slopeOrderWeight * ...
    mean(slopePenalty12 + slopePenalty23 + slopePenalty34);

regDiff = params(:,2:8) - double(initParams(:,2:8));
regLoss = regValue * sum(mean(regDiff .^ 2, 1));

loss = mse + 2.0 * negPenalty + orderLoss + slopeOrderLoss + regLoss;
parts = struct('mse', mse, 'negPenalty', negPenalty, ...
    'orderLoss', orderLoss, 'slopeOrderLoss', slopeOrderLoss, ...
    'regLoss', regLoss, 'pred', pred);

if nargout < 3
    return;
end

% ---------------- MSE对每个通道输出的梯度 ----------------
% 逐样本对齐：dL/dPred_i=2/B*residual_i*forceWeight_i*sampleWeight_i。
gPred = (2.0 / numSamples) .* residual .* combinedWeight;
% PyTorch clamp(raw,min=0)在raw>0时梯度为1；raw<=0处梯度取0。
activeRaw = double(raw > 0);
gChannel = bsxfun(@times, activeRaw, gPred);

% ---------------- Hinge输出对物理斜率的偏导 ----------------
% f=s1*x+(s2-s1)r1+(s3-s2)r2+(s4-s3)r3
% df/ds1=x-r1; df/ds2=r1-r2; df/ds3=r2-r3; df/ds4=r3。
gS = zeros(numCh, 4);
gS(:,1) = sum(gChannel .* (Xp - r1), 1)';
gS(:,2) = sum(gChannel .* (r1 - r2), 1)';
gS(:,3) = sum(gChannel .* (r2 - r3), 1)';
gS(:,4) = sum(gChannel .* r3, 1)';

% ---------------- Hinge输出对物理拐点的偏导 ----------------
% d f / d k1 = -(s2-s1)*I(x>k1)，其余拐点同理。
ind1 = double(bsxfun(@gt, Xp, k1));
ind2 = double(bsxfun(@gt, Xp, k2));
ind3 = double(bsxfun(@gt, Xp, k3));
gK = zeros(numCh, 3);
gK(:,1) = -sum(gChannel .* bsxfun(@times, ind1, (s2-s1)), 1)';
gK(:,2) = -sum(gChannel .* bsxfun(@times, ind2, (s3-s2)), 1)';
gK(:,3) = -sum(gChannel .* bsxfun(@times, ind3, (s4-s3)), 1)';

% ---------------- order_loss对拐点的梯度 ----------------
bad12 = double(gap12 < cfg.minKGap);
bad23 = double(gap23 < cfg.minKGap);
gK(:,1) = gK(:,1) + (5.0 / numCh) .* bad12;
gK(:,2) = gK(:,2) - (5.0 / numCh) .* bad12 + (5.0 / numCh) .* bad23;
gK(:,3) = gK(:,3) - (5.0 / numCh) .* bad23;

% ---------------- slope_order_loss对物理斜率的梯度 ----------------
active12 = double(slopeParams(:,1) > slopeParams(:,2));
active23 = double(slopeParams(:,2) > slopeParams(:,3));
active34 = double(slopeParams(:,3) > slopeParams(:,4));
slopeGradScale = cfg.slopeOrderWeight / numCh;
gS(:,1) = gS(:,1) + slopeGradScale .* active12 .* ...
    (2.0 * slopeParams(:,2) ./ (slopeDen12 .^ 2));
gS(:,2) = gS(:,2) + slopeGradScale .* active12 .* ...
    (-2.0 * slopeParams(:,1) ./ (slopeDen12 .^ 2));
gS(:,2) = gS(:,2) + slopeGradScale .* active23 .* ...
    (2.0 * slopeParams(:,3) ./ (slopeDen23 .^ 2));
gS(:,3) = gS(:,3) + slopeGradScale .* active23 .* ...
    (-2.0 * slopeParams(:,2) ./ (slopeDen23 .^ 2));
gS(:,3) = gS(:,3) + slopeGradScale .* active34 .* ...
    (2.0 * slopeParams(:,4) ./ (slopeDen34 .^ 2));
gS(:,4) = gS(:,4) + slopeGradScale .* active34 .* ...
    (-2.0 * slopeParams(:,3) ./ (slopeDen34 .^ 2));

% ---------------- reg_loss对物理参数的梯度 ----------------
gS = gS + (2.0 * regValue / numCh) .* (params(:,2:5) - double(initParams(:,2:5)));
gK = gK + (2.0 * regValue / numCh) .* (params(:,6:8) - double(initParams(:,6:8)));

% ---------------- 链式法则：物理参数梯度 -> 无约束theta梯度 ----------------
% dSoftplus(z)/dz = sigmoid(z)
sigS = stable_sigmoid(theta(:,1:4));
sigK = stable_sigmoid(theta(:,5:7));
gThetaS = gS .* sigS;
gThetaK = gK .* (cfg.adcMax .* sigK .* (1.0 - sigK));
if freezeKnots
    gThetaK(:) = 0;
end
gradTheta = [gThetaS, gThetaK];
end


%% ========================================================================
%  多起点调度：数据划分、样本权重、起点扰动和最优解选择
%  ========================================================================

function globalBest = run_multistart(worker)
X = double(worker.X);
y = double(worker.y(:));
initParams = double(worker.initParams);
cfg = worker.cfg;

% 默认按完整连续加载片段划分，避免同一加载过程同时进入训练集和验证集。
[trainIdx, valIdx, splitInfo] = split_train_validation(y, cfg);

XTrain = X(trainIdx, :); yTrain = y(trainIdx);
XVal = X(valIdx, :); yVal = y(valIdx);

fprintf('\n%s\n', repmat('=', 1, 76));
fprintf('[步骤3] 数据集划分\n');
fprintf('%s\n', repmat('=', 1, 76));
fprintf('训练集：%d条\n', numel(trainIdx));
fprintf('验证集：%d条\n', numel(valIdx));
if strcmpi(splitInfo.mode, 'group')
    fprintf('分组划分：%d个连续加载片段，其中%d个完整片段用于验证\n', ...
        splitInfo.nGroups, splitInfo.nValGroups);
else
    fprintf('分组划分：随机逐样本划分\n');
end

% 按训练集力值分布构建50-bin逆频率权重。
[histY, edgesY] = histcounts(yTrain, 50);  %等间距直方图划分
[~, ~, binIdx] = histcounts(yTrain, edgesY);
binIdx = max(1, min(50, binIdx));
binCounts = histY(binIdx);
binCounts = binCounts(:);
wY = 1.0 ./ (binCounts + 1.0);
wY = wY .* numel(wY) ./ sum(wY);

fprintf('训练集力值分布：min=%.6f，max=%.6f\n', min(yTrain), max(yTrain));
fprintf('50-bin中空bin数量：%d\n', sum(histY == 0));
if sum(histY == 0) > 10
    fprintf('[警告] 训练数据力值分布稀疏，可能影响参数辨识。\n');
end

fprintf('\n%s\n', repmat('=', 1, 76));
fprintf('[步骤4] 开始多起点优化：%d个起点\n', cfg.nStarts);
fprintf('%s\n', repmat('=', 1, 76));

globalBest = [];
for startIdx = 1:cfg.nStarts
    init = initParams;
    if startIdx > 1
        % 对应Python版：拐点±300 ADC，斜率乘以0.7~1.3。
        init(:,6:8) = init(:,6:8) + (-300 + 600 .* rand(cfg.numChannels, 3));
        init(:,2:5) = init(:,2:5) .* (0.7 + 0.6 .* rand(cfg.numChannels, 4));
        init(:,6:8) = min(max(init(:,6:8), 0), cfg.adcMax); %将所有小于 0 的拐点设置为 0,将所有大于 4095 的拐点设置为 4095

        % 逐电极排序，并顺次尝试维持至少25 ADC间距；最后再clip到ADC范围。
        for ch = 1:cfg.numChannels
            kk = sort(init(ch,6:8));
            if kk(2) - kk(1) < cfg.minKGap
                kk(2) = kk(1) + cfg.minKGap;
            end
            if kk(3) - kk(2) < cfg.minKGap
                kk(3) = kk(2) + cfg.minKGap;
            end
            init(ch,6:8) = min(max(kk, 0), cfg.adcMax);
        end
    end
    init(:,1) = 0.0;

    fprintf('\n%s\n', repmat('-', 1, 76));
    slopeInitValues = init(:,2:5);
    knotInitValues = init(:,6:8);
    fprintf('[多起点] 起点%d/%d | 初始斜率范围=%.6g~%.6g | 初始拐点范围=%.2f~%.2f\n', ...
        startIdx, cfg.nStarts, min(slopeInitValues(:)), max(slopeInitValues(:)), ...
        min(knotInitValues(:)), max(knotInitValues(:)));

    % Python版LearnableHingeModel把传入的当前起点init_params保存为self.init，
    % 因此reg_loss锚定的是“本次起点”，而非始终锚定原始Q7。
    oneResult = train_one(XTrain, yTrain, XVal, yVal, init, ...
        init, wY, cfg, startIdx, X, y);

    if isempty(globalBest) || oneResult.valLoss < globalBest.valLoss
        globalBest = oneResult;
        globalBest.startIdx = startIdx;
        fprintf('[多起点] 起点%d刷新全局最优 | val_loss=%.8e | R2=%.6f\n', ...
            startIdx, oneResult.valLoss, oneResult.evaluation.R2);
    end
end

if isempty(globalBest)
    error('所有起点均未产生有效结果。');
end

fprintf('\n%s\n', repmat('=', 1, 76));
fprintf('[步骤5] 多起点优化完成\n');
fprintf('%s\n', repmat('=', 1, 76));
fprintf('最终采用起点：%d\n', globalBest.startIdx);
fprintf('最佳验证损失：%.10e\n', globalBest.valLoss);
end


%% ========================================================================
%  数据划分：连续加载片段分组 + 力值覆盖分层
%  ========================================================================
function [trainIdx, valIdx, info] = split_train_validation(y, cfg)
y = double(y(:));
nSamples = numel(y);
if nSamples < 3
    error('有效样本少于3条，无法划分训练集和验证集。');
end

if strcmpi(cfg.splitMode, 'random')
    indices = randperm(nSamples);
    nVal = max(2, floor(cfg.valRatio * nSamples));
    nVal = min(nVal, nSamples - 1);
    valIdx = indices(1:nVal);
    trainIdx = indices((nVal+1):end);
    info = struct('mode', 'random', 'nGroups', 0, 'nValGroups', 0);
    return;
end

if ~strcmpi(cfg.splitMode, 'group')
    error('未知数据划分模式：%s', cfg.splitMode);
end

groups = build_loading_groups( ...
    y, cfg.groupLowForceThreshold, cfg.groupMinRestSamples);
nGroups = numel(groups);
if nGroups < 2
    error('只识别到1个连续加载片段，无法进行分组验证。');
end

% 1: <=1 N, 2: (1,5] N, 3: (5,15] N, 4: >15 N
forceBins = 1 + (y > 1.0) + (y > 5.0) + (y > 15.0);
totalBinCounts = zeros(1, 4);
for i = 1:nGroups
    totalBinCounts = totalBinCounts + ...
        accumarray(forceBins(groups{i}), 1, [4, 1])';
end

groupBinCounts = zeros(nGroups, 4);
groupSizes = zeros(nGroups, 1);
for i = 1:nGroups
    groupBinCounts(i, :) = ...
        accumarray(forceBins(groups{i}), 1, [4, 1])';
    groupSizes(i) = numel(groups{i});
end

targetBinCounts = cfg.valRatio .* totalBinCounts;
targetSize = cfg.valRatio .* nSamples;
targetGroupCount = max(1, round(cfg.valRatio * nGroups));
minGroups = max(1, targetGroupCount - 2);
maxGroups = min(nGroups - 1, targetGroupCount + 3);

% 随机搜索完整片段子集，同时匹配样本比例和四个力值区间。
trialsPerSize = max(300, min(1500, 40 * nGroups));
bestScore = inf;
bestIndices = [];
for groupCount = minGroups:maxGroups
    for trial = 1:trialsPerSize
        candidate = randperm(nGroups, groupCount);
        candidateCounts = sum(groupBinCounts(candidate, :), 1);
        candidateSize = sum(groupSizes(candidate));
        binError = sum(abs(candidateCounts - targetBinCounts) ./ ...
            max(targetBinCounts, 1.0));
        sizeError = abs(candidateSize - targetSize) / max(targetSize, 1.0);
        rareBinMiss = sum(targetBinCounts >= 5.0 & candidateCounts == 0);
        score = binError + sizeError + 2.0 * rareBinMiss;
        if score < bestScore
            bestScore = score;
            bestIndices = candidate;
        end
    end
end

if isempty(bestIndices)
    error('未能构造有效的分组验证集。');
end

selected = false(nGroups, 1);
selected(bestIndices) = true;

selectedGroups = groups(selected);
valIdx = sort(cell2mat(selectedGroups));
trainMask = true(nSamples, 1);
trainMask(valIdx) = false;
trainIdx = find(trainMask);

if isempty(trainIdx) || isempty(valIdx)
    error('分组划分产生了空训练集或空验证集。');
end

info = struct('mode', 'group', ...
    'nGroups', nGroups, 'nValGroups', sum(selected));
end


function groups = build_loading_groups(y, lowForceThreshold, minRestSamples)
y = double(y(:));
lowForce = y <= lowForceThreshold;
transitions = diff([0; lowForce; 0]);
runStarts = find(transitions == 1);
runEnds = find(transitions == -1) - 1;
runLengths = runEnds - runStarts + 1;

boundaries = [1; runStarts(runLengths >= minRestSamples); numel(y) + 1];
boundaries = unique(boundaries, 'stable');
groups = cell(numel(boundaries) - 1, 1);
for i = 1:numel(groups)
    groups{i} = (boundaries(i):(boundaries(i + 1) - 1))';
end
end


%% ========================================================================
%  单个起点：AdamW + 早停 + L-BFGS
%  ========================================================================
function oneResult = train_one(XTrain, yTrain, XVal, yVal, init, ...
    initParamsForReg, sampleWeights, cfg, startIdx, XAll, yAll)

numCh = size(init, 1);
theta = encode_params(init, cfg);

% AdamW状态：每个物理参数列对应一个Parameter向量。
% 冻结拐点期间，k参数不更新，step计数也不递增；解冻后从step=1开始。
m = zeros(size(theta));
v = zeros(size(theta));
stepCount = zeros(1, 7);
currentLR = cfg.learningRate;
baseLR = cfg.learningRate;

freezeUntil = floor(cfg.freezeKRatio * cfg.epochs);
warmupUntil = max(1, floor(cfg.warmupRatio * cfg.epochs));
knotsFrozen = true;

bestValLoss = inf;
bestTheta = theta;
noImprove = 0;

% ReduceLROnPlateau内部状态
schedulerBest = inf;
schedulerBadEpochs = 0;

fprintf('\n[起点%d] 开始训练\n', startIdx);
fprintf('[起点%d] 前%d轮冻结拐点，仅优化斜率\n', startIdx, freezeUntil);

for epoch = 1:cfg.epochs
    % ---------------- 学习率warmup ----------------
    % Python epoch从0开始：epoch=0时学习率为baseLR/warmupUntil。
    if epoch <= warmupUntil
        currentLR = baseLR * epoch / warmupUntil;
    end

    % ---------------- 到达阶段边界时解冻拐点 ----------------
    % Python在epoch==freezeUntil时解冻；MATLAB循环索引对应epoch=freezeUntil+1。
    if (epoch - 1) == freezeUntil
        knotsFrozen = false;
        currentLR = baseLR * 0.3;
        fprintf('[起点%d] epoch=%d：解冻k1/k2/k3\n', startIdx, epoch-1);
    end

    % ---------------- reg系数按训练进度衰减 ----------------
    ratio = (epoch - 1) / cfg.epochs;
    regValue = cfg.regularization;
    if ratio > 0.3
        decay = 1.0 - 0.9 * min(1.0, max(0.0, (ratio - 0.3) * 1.43));
        regValue = cfg.regularization * decay;
    end

    [loss, parts, grad] = loss_and_grad(theta, XTrain, yTrain, ...
        sampleWeights, initParamsForReg, regValue, cfg, knotsFrozen);

    % ---------------- 全局梯度范数裁剪 ----------------
    activeCols = 1:4;
    if ~knotsFrozen
        activeCols = 1:7;
    end
    gradNorm = norm(grad(:,activeCols), 'fro');
    if gradNorm > cfg.gradClipNorm
        grad(:,activeCols) = grad(:,activeCols) .* (cfg.gradClipNorm / gradNorm);
    end
    if knotsFrozen
        grad(:,5:7) = 0;
    end

    % ---------------- AdamW参数更新（weight_decay=0） ----------------
    for col = activeCols
        stepCount(col) = stepCount(col) + 1;
        m(:,col) = cfg.adamBeta1 .* m(:,col) + (1-cfg.adamBeta1) .* grad(:,col);
        v(:,col) = cfg.adamBeta2 .* v(:,col) + (1-cfg.adamBeta2) .* (grad(:,col).^2);
        mHat = m(:,col) ./ (1 - cfg.adamBeta1^stepCount(col));
        vHat = v(:,col) ./ (1 - cfg.adamBeta2^stepCount(col));
        theta(:,col) = theta(:,col) - currentLR .* mHat ./ (sqrt(vHat) + cfg.adamEps);
    end

    % ---------------- ReduceLROnPlateau：监控训练总Loss ----------------
    if loss < schedulerBest * (1.0 - cfg.schedulerThreshold)
        schedulerBest = loss;
        schedulerBadEpochs = 0;
    else
        schedulerBadEpochs = schedulerBadEpochs + 1;
    end
    if schedulerBadEpochs > cfg.schedulerPatience
        currentLR = max(currentLR * cfg.schedulerFactor, cfg.schedulerMinLR);
        schedulerBadEpochs = 0;
    end

    % ---------------- 验证集评估与早停 ----------------
    if mod(epoch-1, cfg.evalEvery) == 0 || epoch == cfg.epochs
        paramsNow = decode_params(theta, cfg);
        [~, valPred] = hinge_forward(XVal, paramsNow);
        valLoss = mean((valPred - yVal).^2);

        if valLoss < bestValLoss
            bestValLoss = valLoss;
            bestTheta = theta;
            noImprove = 0;
            improved = '*';
        else
            noImprove = noImprove + 1;
            improved = '';
        end

        fprintf(['[起点%d] epoch=%5d/%d | loss=%.8e | mse=%.8e | ' ...
            'slope_order=%.8e | val_mse=%.8e | best=%.8e | lr=%.3e %s\n'], ...
            startIdx, epoch-1, cfg.epochs, loss, parts.mse, ...
            parts.slopeOrderLoss, valLoss, bestValLoss, currentLR, improved);

        if noImprove >= cfg.patience
            fprintf('[起点%d] 验证集连续%d次未改善，提前停止。\n', startIdx, cfg.patience);
            break;
        end
    end
end

% ---------------- 恢复AdamW阶段验证集最优参数 ----------------
theta = bestTheta;
fprintf('[起点%d] AdamW结束，进入L-BFGS精调\n', startIdx);

% Python版只优化requires_grad仍为true的参数；若训练提前停止在解冻前，LBFGS也只优化斜率。
try
    [thetaCandidate, lbfgsInfo] = lbfgs_refine(theta, XTrain, yTrain, ...
        sampleWeights, initParamsForReg, cfg.regularization, cfg, knotsFrozen);
    paramsCandidate = decode_params(thetaCandidate, cfg);
    [~, valPred] = hinge_forward(XVal, paramsCandidate);
    valLossCandidate = mean((valPred - yVal).^2);
    fprintf('[起点%d] L-BFGS完成：iterations=%d，evaluations=%d，验证损失=%.8e\n', ...
        startIdx, lbfgsInfo.iterations, lbfgsInfo.evaluations, valLossCandidate);

    if valLossCandidate < bestValLoss
        bestValLoss = valLossCandidate;
        bestTheta = thetaCandidate;
    end
catch ME
    fprintf('[起点%d] L-BFGS精调失败，保留AdamW结果：%s\n', startIdx, ME.message);
end

bestParams = decode_params(bestTheta, cfg);
% 与Python evaluate_model(self.X,self.y)一致：在所有有效数据（训练+验证）上评价。
evaluation = evaluate_model(bestParams, XAll, yAll);

fprintf('[起点%d] 完成 | val_loss=%.8e | R2=%.6f | MAE=%.6f N | RMSE=%.6f N\n', ...
    startIdx, bestValLoss, evaluation.R2, evaluation.MAE, evaluation.RMSE);

oneResult = struct();
oneResult.params = bestParams;
oneResult.theta = bestTheta;
oneResult.valLoss = bestValLoss;
oneResult.evaluation = evaluation;
oneResult.knotsFrozenAtEnd = knotsFrozen;
end


%% ========================================================================
%  L-BFGS：有限记忆BFGS + Strong-Wolfe线搜索
%  ========================================================================
function [thetaOut, info] = lbfgs_refine(thetaStart, X, Y, weights, initParams, regValue, cfg, freezeKnots)
% 对应torch.optim.LBFGS(lr=0.1,max_iter=60,line_search_fn='strong_wolfe')。
% 本实现采用L-BFGS两层循环递归、最多100组(s,y)历史，以及Strong-Wolfe线搜索。

if freezeKnots
    freeCols = 1:4;
else
    freeCols = 1:7;
end
numCh = size(thetaStart,1);
thetaBase = thetaStart;
x = reshape(thetaBase(:,freeCols), [], 1);

objective = @(z) lbfgs_objective(z, thetaBase, freeCols, ...
    X, Y, weights, initParams, regValue, cfg, freezeKnots);
out = objective(x);
f = out.f;
g = out.g;
evalCount = 1;

S = {};
Yhist = {};
Rho = [];
maxEval = ceil(cfg.lbfgsMaxEvalFactor * cfg.lbfgsSteps);
iter = 0;

while iter < cfg.lbfgsSteps && evalCount < maxEval
    if norm(g, inf) <= cfg.lbfgsToleranceGrad
        break;
    end

    % L-BFGS two-loop recursion
    q = g;
    histN = numel(S);
    alphaHist = zeros(histN,1);
    for h = histN:-1:1
        alphaHist(h) = Rho(h) * (S{h}' * q);
        q = q - alphaHist(h) .* Yhist{h};
    end
    if histN > 0
        sy = S{histN}' * Yhist{histN};
        yy = Yhist{histN}' * Yhist{histN};
        if yy > 0
            h0 = sy / yy;
        else
            h0 = 1.0;
        end
    else
        h0 = 1.0;
    end
    r = h0 .* q;
    for h = 1:histN
        beta = Rho(h) * (Yhist{h}' * r);
        r = r + S{h} .* (alphaHist(h) - beta);
    end
    direction = -r;

    % 防止数值误差导致非下降方向
    if g' * direction >= 0
        direction = -g;
        S = {}; Yhist = {}; Rho = [];
    end

    if iter == 0
        alpha0 = min(1.0, 1.0 / max(norm(g,1), eps)) * cfg.lbfgsInitialStep;
    else
        alpha0 = cfg.lbfgsInitialStep;
    end

    availableEval = maxEval - evalCount;
    [step, outNew, lsEvals] = strong_wolfe_search( ...
        objective, x, f, g, direction, alpha0, cfg, availableEval);
    evalCount = evalCount + lsEvals;

    if step <= 0 || isempty(outNew)
        break;
    end

    xNew = x + step .* direction;
    sVec = xNew - x;
    yVec = outNew.g - g;
    sy = sVec' * yVec;

    if sy > 1e-10 * norm(sVec) * max(norm(yVec), eps)
        S{end+1} = sVec; %#ok<AGROW>
        Yhist{end+1} = yVec; %#ok<AGROW>
        Rho(end+1,1) = 1.0 / sy; %#ok<AGROW>
        if numel(S) > cfg.lbfgsHistorySize
            S(1) = []; Yhist(1) = []; Rho(1) = [];
        end
    end

    fOld = f;
    x = xNew;
    f = outNew.f;
    g = outNew.g;
    iter = iter + 1;

    if norm(sVec, inf) <= cfg.lbfgsToleranceChange || abs(fOld - f) <= cfg.lbfgsToleranceChange
        break;
    end
end

thetaOut = thetaBase;
thetaOut(:,freeCols) = reshape(x, numCh, numel(freeCols));
info = struct('iterations', iter, 'evaluations', evalCount, 'finalLoss', f);
end

function out = lbfgs_objective(x, thetaBase, freeCols, X, Y, weights, initParams, regValue, cfg, freezeKnots)
theta = thetaBase;
theta(:,freeCols) = reshape(x, size(thetaBase,1), numel(freeCols));
[loss, ~, grad] = loss_and_grad(theta, X, Y, weights, initParams, regValue, cfg, freezeKnots);
out = struct('f', loss, 'g', reshape(grad(:,freeCols), [], 1));
end

function [step, outBest, evals] = strong_wolfe_search(fun, x, f0, g0, d, alpha0, cfg, maxCalls)
% Strong-Wolfe条件：Armijo + 曲率条件。通过bracketing/zoom（二分）求步长。
c1 = cfg.lbfgsC1;
c2 = cfg.lbfgsC2;
der0 = g0' * d;
step = 0;
outBest = [];
evals = 0;
if der0 >= 0 || maxCalls <= 0
    return;
end

alphaPrev = 0;
phiPrev = f0;
alpha = alpha0;
bestArmijoF = inf;
bestArmijoStep = 0;
bestArmijoOut = [];

for i = 1:min(cfg.lbfgsMaxLineSearch, maxCalls)
    candidate = fun(x + alpha .* d);
    evals = evals + 1;
    armijoBound = f0 + c1 * alpha * der0;
    if candidate.f <= armijoBound && candidate.f < bestArmijoF
        bestArmijoF = candidate.f;
        bestArmijoStep = alpha;
        bestArmijoOut = candidate;
    end

    if candidate.f > armijoBound || (i > 1 && candidate.f >= phiPrev)
        [step, outBest, used, bestArmijoStep, bestArmijoOut] = zoom_wolfe( ...
            fun, x, f0, der0, d, alphaPrev, alpha, phiPrev, ...
            bestArmijoStep, bestArmijoOut, cfg, maxCalls-evals);
        evals = evals + used;
        return;
    end

    der = candidate.g' * d;
    if abs(der) <= -c2 * der0
        step = alpha;
        outBest = candidate;
        return;
    end
    if der >= 0
        [step, outBest, used, bestArmijoStep, bestArmijoOut] = zoom_wolfe( ...
            fun, x, f0, der0, d, alpha, alphaPrev, candidate.f, ...
            bestArmijoStep, bestArmijoOut, cfg, maxCalls-evals);
        evals = evals + used;
        return;
    end

    alphaPrev = alpha;
    phiPrev = candidate.f;
    alpha = min(alpha * 2.0, 10.0);
end

% 若强Wolfe条件在预算内无法达到，回退到本轮找到的最小Armijo点。
if ~isempty(bestArmijoOut)
    step = bestArmijoStep;
    outBest = bestArmijoOut;
end
end

function [step, outBest, evals, bestStep, bestOut] = zoom_wolfe( ...
    fun, x, f0, der0, d, alphaLo, alphaHi, phiLo, ...
    bestStep, bestOut, cfg, maxCalls)
c1 = cfg.lbfgsC1;
c2 = cfg.lbfgsC2;
step = 0;
outBest = [];
evals = 0;

for j = 1:min(cfg.lbfgsMaxLineSearch, maxCalls)
    alphaJ = 0.5 * (alphaLo + alphaHi);
    candidate = fun(x + alphaJ .* d);
    evals = evals + 1;
    armijoBound = f0 + c1 * alphaJ * der0;

    if candidate.f <= armijoBound && candidate.f < inf
        if isempty(bestOut) || candidate.f < bestOut.f
            bestStep = alphaJ;
            bestOut = candidate;
        end
    end

    if candidate.f > armijoBound || candidate.f >= phiLo
        alphaHi = alphaJ;
    else
        derJ = candidate.g' * d;
        if abs(derJ) <= -c2 * der0
            step = alphaJ;
            outBest = candidate;
            return;
        end
        if derJ * (alphaHi - alphaLo) >= 0
            alphaHi = alphaLo;
        end
        alphaLo = alphaJ;
        phiLo = candidate.f;
    end

    if abs(alphaHi - alphaLo) < 1e-14
        break;
    end
end

if ~isempty(bestOut)
    step = bestStep;
    outBest = bestOut;
end
end


%% ========================================================================
%  评价指标
%  ========================================================================
function evaluation = evaluate_model(params, X, y)
[channelPred, pred] = hinge_forward(X, params);
yTrue = double(y(:));
err = yTrue - pred;
ssRes = sum(err.^2);
ssTot = sum((yTrue - mean(yTrue)).^2);
if ssTot > 0
    r2 = 1.0 - ssRes / ssTot;
else
    r2 = 0.0;
end

evaluation = struct();
evaluation.R2 = r2;
evaluation.MAE = mean(abs(err));
evaluation.RMSE = sqrt(mean(err.^2));
evaluation.MAPE = mean(abs(err ./ (yTrue + 1e-8))) * 100;
evaluation.MaxError = max(abs(err));
evaluation.predictions = pred;
evaluation.trueValues = yTrue;
evaluation.minChannelForce = min(channelPred(:));
end


%% ========================================================================
%  保存最终结果
%  ========================================================================
function save_results(result, outputDir, cfg)
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

params = double(result.params);
params(:,1) = 0.0;
params(:,2:5) = max(params(:,2:5), 0.0);
params(:,6:8) = min(max(params(:,6:8), 0.0), cfg.adcMax);

paramColumns = {'b','s1','s2','s3','s4','k1','k2','k3'};
paramTable = array2table(params, 'VariableNames', paramColumns);
paramPath = fullfile(outputDir, 'optimized_params_192x8.csv');
writetable(paramTable, paramPath, 'Encoding', 'UTF-8');

eval = result.evaluation;
predTable = table(eval.trueValues, eval.predictions, ...
    eval.predictions - eval.trueValues, abs(eval.predictions - eval.trueValues), ...
    'VariableNames', {'true_force_N','pred_force_N','error_N','abs_error_N'});
predPath = fullfile(outputDir, 'training_predictions.csv');
writetable(predTable, predPath, 'Encoding', 'UTF-8');

gaps = diff(params(:,6:8), 1, 2);
slopeDiffs = diff(params(:,2:5), 1, 2);
slopeViolations = max(-slopeDiffs, 0);
metrics = struct();
metrics.best_start = result.startIdx;
metrics.best_validation_loss = result.valLoss;
metrics.R2 = eval.R2;
metrics.MAE_N = eval.MAE;
metrics.RMSE_N = eval.RMSE;
metrics.MAPE_percent = eval.MAPE;
metrics.MaxError_N = eval.MaxError;
metrics.min_channel_force_N = eval.minChannelForce;
metrics.min_k_gap = min(gaps(:));
slopeValues = params(:,2:5);
metrics.slope_min = min(slopeValues(:));
metrics.slope_max = max(slopeValues(:));
metrics.slope_order_violation_count = nnz(slopeViolations > 1e-6);
metrics.max_slope_order_violation = max(slopeViolations(:));

metricsPath = fullfile(outputDir, 'optimization_metrics.txt');
fid = fopen(metricsPath, 'w');
if fid < 0
    error('无法写入指标文件：%s', metricsPath);
end
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
metricNames = fieldnames(metrics);
for i = 1:numel(metricNames)
    fprintf(fid, '%s: %.12g\n', metricNames{i}, metrics.(metricNames{i}));
end

fprintf('\n%s\n', repmat('=', 1, 76));
fprintf('[步骤6] 最终模型诊断\n');
fprintf('%s\n', repmat('=', 1, 76));
for i = 1:numel(metricNames)
    fprintf('%s: %.12g\n', metricNames{i}, metrics.(metricNames{i}));
end
fprintf('\n输出文件：\n');
fprintf('优化参数：%s\n', paramPath);
fprintf('预测结果：%s\n', predPath);
fprintf('评价指标：%s\n', metricsPath);
end
