% wild_bootstrap_ancova.m
% Three-group covariate-adjusted ANCOVA using restricted-residual Mammen wild
% bootstrap inference (20,000 replicates), global set-level omnibus testing, and
% within-feature Holm-Bonferroni pairwise contrasts.
% Dependencies: Statistics and Machine Learning Toolbox.

function [Results,Global,Posthoc] = wild_bootstrap_ancova(contrastNull, wildType, doBH_FDR)
% 'specific' retains the third group effect under each pairwise null.
% 'global' reuses the omnibus null distribution for historical comparison.
if nargin<1, contrastNull = 'specific'; end
contrastNull = validatestring(contrastNull,{'specific','global'});

FoldName = fullfile('data', 'features');
FileName = 'subject_features.xlsx';
input = fullfile(FoldName, FileName);
opts = detectImportOptions(input,'VariableNamingRule','preserve');
opts = setvartype(opts,'ID','string');
T = readtable(input,opts);
assert(all(~ismissing(T.ID) & strlength(strtrim(T.ID))>0) && ...
    numel(unique(lower(strtrim(T.ID))))==height(T),'One row per unique participant ID is required.');

assert(all(ismember({'Group','BDI'}, T.Properties.VariableNames)), ...
    'Table must contain Group and BDI columns.');

assert(isnumeric(T.Group) && all(ismember(T.Group,[0 1 2])) && ...
    isnumeric(T.BDI) && all(isfinite(T.BDI)), 'Invalid group codes or non-finite BDI scores.');
grpCode = T.Group;
group0  = categorical(grpCode, [0 1 2], {'MDD','ConvBD','DiagBD'});

BDI0 = double(T.BDI);

allNames = T.Properties.VariableNames;
isFeat = startsWith(allNames,'MSE_') | startsWith(allNames,'CSE_');
featureNames = allNames(isFeat);
nFeat = numel(featureNames);

assert(nnz(startsWith(featureNames,'MSE_'))==24 && nnz(startsWith(featureNames,'CSE_'))==21, ...
    'Expected 24 MSE and 21 CSE features for the global analysis.');
assert(all(varfun(@isnumeric,T(:,featureNames),'OutputFormat','uniform')), ...
    'All entropy columns must be numeric.');
group = group0;
BDI = BDI0;
Y = double(T{:,featureNames});
assert(all(isfinite(Y),'all'), 'Nonfinite entropy features. Review input quality before inference.');
assert(all(countcats(group)>=2),'All three groups require at least two independent participants.');

n = size(Y,1);

BDI_mean = mean(BDI, 'omitnan');
BDI_c    = BDI - BDI_mean;

disp('Group sizes:');
disp(countcats(group));

disp('BDI summary by group (mean only):');
tblBDI = table(group, BDI, 'VariableNames', {'group','BDI'});
try
    disp(groupsummary(tblBDI, 'group', 'mean', 'BDI'));
catch
    [gid, gname] = findgroups(group);
    mBDI = splitapply(@mean, BDI, gid);
    disp(table(gname, mBDI, 'VariableNames', {'Group','mean_BDI'}));
end

alpha = 0.05;

nPerm    = 20000;
if nargin<2, wildType = 'mammen'; end
if nargin<3, doBH_FDR = false; end
wildType = validatestring(wildType,{'mammen','rademacher'});
validateattributes(doBH_FDR,{'logical'},{'scalar'});
initial = rng(20260212,'twister');
restore = onCleanup(@() rng(initial));

G = dummyvar(group);
G = G(:,2:3);

X_full = [ones(n,1), G, BDI_c];
X_red  = [ones(n,1), BDI_c];

df1 = size(X_full,2) - size(X_red,2);
df2 = n - size(X_full,2);

assert(df2 > 0 && rank(X_full) == size(X_full,2), ...
    'Insufficient degrees of freedom or rank-deficient design matrix.');
B_full = pinv(X_full);
B_red = pinv(X_red);
XtX_full_inv = B_full * B_full';

C = [0  1  0  0;
     0  0  1  0;
     0 -1  1  0];
contrastNames = {'ConvBD-MDD','DiagBD-MDD','DiagBD-ConvBD'}';

varFactors = diag(C * XtX_full_inv * C');
varFactors = varFactors(:);

beta_red  = B_red  * Y;
yhat_red  = X_red  * beta_red;
resid_red = Y - yhat_red;

beta_full  = B_full * Y;
yhat_full  = X_full * beta_full;
resid_full = Y - yhat_full;

% Constrained least squares under each individual contrast null.
restrictedFits = cell(3,1);
for j=1:3
    direction = XtX_full_inv*C(j,:)'/varFactors(j);
    restrictedFits{j} = X_full*(beta_full - direction*(C(j,:)*beta_full));
end

SST      = sum((Y - mean(Y, 1)).^2, 1);
nonConst = std(Y, 0, 1) > 1e-12 * max(realmin, mean(abs(Y), 1));
SSE_red  = sum(resid_red.^2, 1);
SSE_full = sum(resid_full.^2, 1);

F_obs = nan(nFeat, 1);
validF = nonConst(:) & isfinite(SST(:)) & (SST(:) > 0) & ...
         isfinite(SSE_full(:)) & (SSE_full(:) > 1e-12 * SST(:)) & isfinite(SSE_red(:));
F_obs(validF) = (((SSE_red(validF) - SSE_full(validF)) / df1) ./ (SSE_full(validF) / df2)).';

assert(all(validF), 'Constant or exactly fitted features invalidate the global F statistic.');
F_obs = max(F_obs,0);
eta_p2 = (df1*F_obs) ./ (df1*F_obs + df2);

mu_MDD    = beta_full(1,:).';
mu_ConvBD = (beta_full(1,:) + beta_full(2,:)).';
mu_DiagBD = (beta_full(1,:) + beta_full(3,:)).';
adjMean   = [mu_MDD, mu_ConvBD, mu_DiagBD];

diff_contrast = (C * beta_full).';

MSE_obs = (SSE_full/df2);
MSE_obs = MSE_obs(:).';
se_obs  = sqrt(max(varFactors * MSE_obs, 0));
t_obs   = nan(3, nFeat);
validT  = repmat(validF.', 3, 1) & isfinite(se_obs) & (se_obs > 0);
CB_obs  = C * beta_full;
t_obs(validT) = CB_obs(validT) ./ se_obs(validT);

pNorm   = nan(nFeat,1);
pLevene = nan(nFeat,1);
skewY   = nan(nFeat,1);
kurtExY = nan(nFeat,1);

for i = 1:nFeat
    y = Y(:,i);
    skewY(i)   = skewness(y, 0);
    kurtExY(i) = kurtosis(y, 0) - 3;

    r = resid_full(:,i);

    [~, pNorm(i)] = adtest(r, 'Alpha', alpha);
    pLevene(i) = vartestn(r, group, 'TestType','LeveneAbsolute', 'Display','off');
end

countF = zeros(1, nFeat);
countT = zeros(3, nFeat);

maxF_perm = zeros(nPerm,1);
sumF_perm = zeros(nPerm,1);

T_obs = sum(F_obs(validF));

for b = 1:nPerm
    if strcmpi(wildType, 'rademacher')
        w = sign(randn(n,1));
        w(w==0) = 1;
    else
        % Mammen (1993) two-point wild bootstrap distribution (mean 0, variance 1, skewness 1).
        a = (1 - sqrt(5))/2;
        c = (1 + sqrt(5))/2;
        pA = c/(c-a);
        u = rand(n,1);
        w = c*ones(n,1);
        w(u < pA) = a;
    end

    Yp = yhat_red + bsxfun(@times, resid_red, w);

    beta_full_p  = B_full * Yp;
    resid_full_p = Yp - X_full * beta_full_p;
    SSE_full_p   = sum(resid_full_p.^2, 1);

    beta_red_p  = B_red * Yp;
    resid_red_p = Yp - X_red * beta_red_p;
    SSE_red_p   = sum(resid_red_p.^2, 1);

    Fp = nan(1, nFeat);
    okFp = validF.' & isfinite(SSE_full_p) & (SSE_full_p > 1e-12 * SST);
    Fp(okFp) = ((SSE_red_p(okFp) - SSE_full_p(okFp))/df1) ./ (SSE_full_p(okFp)/df2);

    assert(all(okFp),'Degenerate bootstrap draw. Check for sparse or collinear features.');
    Fp = max(Fp,0);
    countF(okFp) = countF(okFp) + (Fp(okFp) >= F_obs(okFp).');

    maxF_perm(b) = max(Fp);
    sumF_perm(b) = sum(Fp);

    if strcmp(contrastNull,'global')
        t_p = (C*beta_full_p) ./ sqrt(varFactors * (SSE_full_p/df2));
    else
        t_p = nan(3,nFeat);
        for j=1:3
            fitted = restrictedFits{j};
            Yc = fitted + (Y-fitted).*w;
            beta_c = B_full*Yc;
            mse_c = sum((Yc-X_full*beta_c).^2,1)/df2;
            t_p(j,:) = (C(j,:)*beta_c)./sqrt(varFactors(j)*mse_c);
        end
    end
    assert(all(isfinite(t_p),'all'),'Degenerate bootstrap contrast.');
    countT = countT + (abs(t_p) >= abs(t_obs));
end

p_wild = ((1+countF)/(1+nPerm)).';
p_global = (1+sum(sumF_perm>=T_obs))/(1+nPerm);
p_maxF = ((1+sum(maxF_perm>=F_obs.',1))/(1+nPerm)).';
p_contrast = ((1+countT)/(1+nPerm)).';

if doBH_FDR
    [q_BH, sig_BH] = bh_fdr(p_wild, alpha);
else
    q_BH = nan(nFeat,1);
    sig_BH = nan(nFeat,1);
end

method = repmat({'RestrictedWildBootstrap_ANCOVA'}, nFeat, 1);

Results = table(featureNames', method, ...
    F_obs, eta_p2, p_wild, p_maxF, q_BH, sig_BH, ...
    pNorm, pLevene, skewY, kurtExY, ...
    adjMean(:,1), adjMean(:,2), adjMean(:,3), ...
    'VariableNames', {'Variable','Method', ...
                      'F_classical','partialEta2', ...
                      'p_wild_feature','p_maxF_FWER', ...
                      'q_BH_optional','sig_BH_optional', ...
                      'pAndersonDarling_resid','pLevene_resid','skewY','kurtExY', ...
                      'AdjMean_MDD','AdjMean_ConvBD','AdjMean_DiagBD'});

Global = table({'GLOBAL_sumF'}, T_obs, p_global, nPerm, {wildType}, {contrastNull}, ...
    'VariableNames', {'Test','T_obs_sumF','p_global','nPerm','wildType','ContrastNull'});

disp('===== GLOBAL (Primary) wild-bootstrap set-level test =====');
disp(Global);
disp('=========================================================');

Posthoc = table('Size', [0 5], ...
    'VariableTypes', {'cell','cell','double','double','double'}, ...
    'VariableNames', {'Variable','Contrast','AdjMeanDiff','p_wild','p_holm_withinVar'});
idxSig = find(p_wild < alpha);
for k = 1:numel(idxSig)
    idx = idxSig(k);
    vname = featureNames{idx};
    pvals = p_contrast(idx,:)';
    p_holm = holm_bonferroni(pvals);
    diffs = diff_contrast(idx,:)';
    tmp = table(repmat({vname},3,1), contrastNames, diffs, pvals, p_holm, ...
        'VariableNames', {'Variable','Contrast','AdjMeanDiff','p_wild','p_holm_withinVar'});
    Posthoc = [Posthoc; tmp];
end

Posthoc.ContrastNull = repmat({contrastNull},height(Posthoc),1);
writetable(Results, fullfile(FoldName, 'MainResults_WildPermANCOVA_Global.xlsx'),'WriteMode','overwritesheet');
writetable(Global,  fullfile(FoldName, 'GlobalTest_WildPermANCOVA_Global.xlsx'),'WriteMode','overwritesheet');
writetable(Posthoc, fullfile(FoldName, 'Posthoc_WildPermANCOVA_Global.xlsx'),'WriteMode','overwritesheet');

end

function [p_adj, h] = bh_fdr(p, alpha)
    p = p(:);
    p_adj = nan(size(p));
    h = false(size(p));
    valid = isfinite(p);
    pv = p(valid);
    m = numel(pv);
    if m == 0
        return;
    end

    [ps, idx] = sort(pv, 'ascend');
    thresh = (1:m)'/m * alpha;
    w = ps <= thresh;

    hv = false(m,1);
    if any(w)
        k = find(w, 1, 'last');
        hv(idx(1:k)) = true;
    end

    p_adj_sorted = ps .* m ./ (1:m)';
    p_adj_sorted = flipud(cummin(flipud(p_adj_sorted)));
    p_adj_sorted(p_adj_sorted > 1) = 1;

    pv_adj = nan(m,1);
    pv_adj(idx) = p_adj_sorted;
    p_adj(valid) = pv_adj;
    h(valid) = hv;
end

function p_holm = holm_bonferroni(p)
    p = p(:);
    p_holm = nan(size(p));
    valid = isfinite(p);
    pv = p(valid);
    m = numel(pv);
    if m == 0
        return;
    end

    [ps, idx] = sort(pv, 'ascend');
    adj = (m - (0:m-1)') .* ps;
    adj = cummax(adj);
    adj(adj > 1) = 1;

    pv_holm = nan(m, 1);
    pv_holm(idx) = adj;
    p_holm(valid) = pv_holm;
end
