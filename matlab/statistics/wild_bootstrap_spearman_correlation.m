% wild_bootstrap_spearman_correlation.m
% Within-group rank-based correlation analysis between significant EEG entropy
% features and clinical scales using restricted-residual wild bootstrap inference,
% global set-level testing, and within-feature Holm-Bonferroni adjustment.
% Dependencies: Statistics and Machine Learning Toolbox.

function wild_bootstrap_spearman_correlation(wildType)

FoldName    = fullfile('data', 'features');
CorrFile    = 'subject_correlation_features.xlsx';
PosthocFile = 'Posthoc_WildPermANCOVA_Global.xlsx';

clinicalPath = fullfile(FoldName,CorrFile);
opts = detectImportOptions(clinicalPath,'VariableNamingRule','preserve');
opts = setvartype(opts,'ID','string');
T = readtable(clinicalPath,opts);
assert(all(~ismissing(T.ID) & strlength(strtrim(T.ID))>0) && ...
    numel(unique(lower(strtrim(T.ID))))==height(T),'One row per unique participant ID is required.');
P = readtable(fullfile(FoldName,PosthocFile),'VariableNamingRule','preserve');
if isempty(P)
    fprintf('No significant omnibus effects. No correlations were tested.\n');
    return;
end

alpha = 0.05;

nPerm    = 20000;
if nargin<1, wildType = 'mammen'; end
wildType = validatestring(wildType,{'mammen','rademacher'});
initial = rng(20260212,'twister');
restore = onCleanup(@() rng(initial));

clinLabel = {'SAI_total','TAI_total','BDITotal', ...
             'attentional impulsivity','non-planning impulsivity', ...
             'motor impulsivity','BIS'};

grpVar = resolveVarName(T, 'Group');

clinVars = cell(size(clinLabel));
for k = 1:numel(clinLabel)
    clinVars{k} = resolveVarName(T, clinLabel{k});
end
clinVars = clinVars(:).';

allNames = T.Properties.VariableNames;
isFeat   = startsWith(allNames,'MSE_') | startsWith(allNames,'CSE_');
featAll  = allNames(isFeat);

if isempty(featAll)
    error('No feature columns found. Expected prefixes: MSE_ or CSE_.');
end

reqCols = {'Variable','Contrast','p_holm_withinVar'};
assert(all(ismember(reqCols, P.Properties.VariableNames)), 'Invalid ANCOVA contrast table.');
P_sig = P(P.p_holm_withinVar < alpha, :);
if isempty(P_sig)
    fprintf('No Holm-significant contrasts. No correlations were tested.\n');
    return;
end
contrastLabels = ["ConvBD-MDD","DiagBD-MDD","DiagBD-ConvBD"];
assert(all(ismember(string(P_sig.Contrast),contrastLabels)), 'Unrecognized contrast label.');
assert(all(ismember(string(P_sig.Variable),featAll)), 'Missing selected entropy features.');

grpRaw = T.(grpVar);
grpCode = toNumeric(grpRaw);

if any(~ismember(grpCode,[0 1 2]))
    error('Group column could not be converted to numeric coding 0/1/2.');
end

% Reject cross-workbook row or feature mismatches before clinical inference.
source = fullfile(FoldName,'subject_features.xlsx');
opts = detectImportOptions(source,'VariableNamingRule','preserve');
opts = setvartype(opts,'ID','string');
reference = readtable(source,opts);
[found,rows] = ismember(lower(strtrim(T.ID)),lower(strtrim(reference.ID)));
assert(all(found) && height(T)==height(reference) && ...
    all(grpCode == reference.Group(rows)) && all(toNumeric(T.(clinVars{3}))==reference.BDI(rows)), ...
    'Clinical workbook IDs, groups or BDI scores disagree with the ANCOVA input.');
for feature = unique(string(P_sig.Variable(:))).'
    x = toNumeric(T.(feature));
    y = reference.(feature)(rows);
    assert(all(abs(x-y)<=1e-10*max(1,abs(y))),'Clinical workbook has inconsistent entropy values.');
end

groupLabelAll = categorical(grpCode, [0 1 2], {'MDD','ConvBD','DiagBD'});
disp('Group sizes in correlation dataset:');
disp(countcats(groupLabelAll));

groupsToRun = [0 1 2];

for gg = 1:numel(groupsToRun)
    g = groupsToRun(gg);
    gLabel = char(categorical(g, [0 1 2], {'MDD','ConvBD','DiagBD'}));

    fprintf('\n===== Running correlation: Group %d (%s) =====\n', g, gLabel);

    parts = split(string(P_sig.Contrast),'-',2);
    involved = any(parts==string(gLabel),2);
    if ~any(involved), continue; end
    sigFeat = cellstr(unique(string(P_sig.Variable(involved)),'stable')).';
    idxG = (grpCode == g);
    Tg = T(idxG, :);

    varList = [{grpVar}, clinVars, sigFeat];
    varList = unique(varList, 'stable');

    A = Tg(:, varList);
    assert(~any(ismissing(A),'all'), 'Missing clinical values in group %s.',gLabel);

    n0 = height(A);
    nClin = numel(clinVars);
    nFeat = numel(sigFeat);

    X = nan(n0, nClin);
    for j = 1:nClin
        X(:,j) = toNumeric(A{:, clinVars{j}});
    end

    Y = nan(n0, nFeat);
    for i = 1:nFeat
        Y(:,i) = toNumeric(A{:, sigFeat{i}});
    end

    ok = all(isfinite(X),2) & all(isfinite(Y),2);
    assert(all(ok),'Non-finite numerical observations in group %s.',gLabel);
    assert(all(std(X,0,1)>0) && all(std(Y,0,1)>0), ...
        'All seven scales and selected entropy features must vary in group %s.',gLabel);

    n = size(X,1);

    if n < 6
        error('Too few samples in Group %d (%s) after cleaning: n = %d.', g, gLabel, n);
    end

    rho = corr(X, Y, 'Type','Spearman', 'Rows','complete');

    assert(all(abs(rho)<1-10*eps,'all'), ...
        'A perfect rank association has no finite slope t statistic.');
    Xr = tiedrank(X);
    Yr = tiedrank(Y);

    yhat_red  = mean(Yr, 1);
    resid_red = bsxfun(@minus, Yr, yhat_red);

    df2 = n - 2;

    X_full  = cell(nClin,1);
    B_full  = cell(nClin,1);
    varFact = nan(nClin,1);

    t_obs = nan(nClin, nFeat);
    featValid = std(Yr, 0, 1) > 1e-12 * max(realmin, mean(abs(Yr), 1));

    for j = 1:nClin
        x = Xr(:,j);
        x_c = x - mean(x);

        if std(x_c) < eps
            warning('Clinical variable "%s" is (near) constant in Group %s. Setting t/p to NaN.', ...
                clinLabel{j}, gLabel);
            continue;
        end

        Xj = [ones(n,1), x_c];
        if rank(Xj) < 2
            warning('Design matrix rank-deficient for clinical "%s" in Group %s. Setting t/p to NaN.', ...
                clinLabel{j}, gLabel);
            continue;
        end

        X_full{j} = Xj;
        B_full{j} = pinv(Xj);
        XtXinv = B_full{j} * B_full{j}';
        varFact(j) = XtXinv(2,2);

        beta  = B_full{j} * Yr;
        resid = Yr - Xj * beta;

        SSE = sum(resid.^2, 1);
        MSE = SSE / df2;
        se  = sqrt(varFact(j) * MSE);
        assert(all(se>eps),'Perfect rank association. Slope t statistic is undefined.');

        t_row = beta(2,:) ./ se;
        t_row(~featValid) = NaN;
        t_obs(j,:) = t_row;
    end

    validMask = isfinite(t_obs);
    if ~all(validMask(:))
        error('Invalid slope statistics in Group %s.', gLabel);
    end

    T_obs = sum( (t_obs(validMask)).^2 );

    countT     = zeros(nClin, nFeat);
    sumT2_perm = zeros(nPerm,1);

    for b = 1:nPerm
        if strcmpi(wildType, 'rademacher')
            w = sign(randn(n,1));
            w(w==0) = 1;
        else
            % Mammen (1993) two-point restricted-residual wild bootstrap on rank-transformed regressions.
            a  = (1 - sqrt(5))/2;
            c  = (1 + sqrt(5))/2;
            pA = c/(c-a);
            u  = rand(n,1);
            w  = c*ones(n,1);
            w(u < pA) = a;
        end

        Yp = bsxfun(@plus, yhat_red, bsxfun(@times, resid_red, w));

        sumT2 = 0;

        for j = 1:nClin
            if isempty(X_full{j}) || isempty(B_full{j}) || ~isfinite(varFact(j))
                continue;
            end

            Xj = X_full{j};
            Bj = B_full{j};

            beta_p  = Bj * Yp;
            resid_p = Yp - Xj * beta_p;

            SSE_p = sum(resid_p.^2, 1);
            MSE_p = SSE_p / df2;
            se_p  = sqrt(varFact(j) * MSE_p);
            assert(all(se_p>0),'Degenerate bootstrap slope.');

            t_p = beta_p(2,:) ./ se_p;

            vrow = validMask(j,:);
            if any(vrow)
                countT(j, vrow) = countT(j, vrow) + (abs(t_p(vrow)) >= abs(t_obs(j, vrow)));
                sumT2 = sumT2 + sum( t_p(vrow).^2 );
            end
        end

        sumT2_perm(b) = sumT2;
    end

    p_wild = (1 + countT) ./ (1 + nPerm);
    p_wild(~validMask) = NaN;

    p_global = (1 + sum(sumT2_perm >= T_obs)) / (1 + nPerm);

    p_holm = nan(size(p_wild));
    for i = 1:nFeat
        featureP = p_wild(:,i);
        if all(isnan(featureP))
            continue;
        end
        p_holm(:,i) = holm_bonferroni(featureP);
    end
    sig_holm = (p_holm < alpha);

    [clinIdx, featIdx] = ndgrid(1:nClin, 1:nFeat);

    Feature  = sigFeat(featIdx(:));
    Clinical = clinLabel(clinIdx(:));

    Results = table( ...
        repmat({gLabel}, nClin*nFeat, 1), repmat(g, nClin*nFeat, 1), ...
        Feature(:), Clinical(:), repmat(n, nClin*nFeat, 1), ...
        rho(:), t_obs(:), p_wild(:), p_holm(:), sig_holm(:), ...
        'VariableNames', {'GroupLabel','GroupCode','Feature','Clinical','N', ...
                          'rho_Spearman','t_obs','p_wild','p_Holm_withinFeature','sig_Holm_withinFeature'} );

    Global = table( ...
        {gLabel}, n, nClin, nFeat, nClin*nFeat, ...
        T_obs, p_global, nPerm, {wildType}, alpha, ...
        'VariableNames', {'Group','N','nClinical','nFeature','nPairs', ...
                          'T_obs_sumT2','p_global','nPerm','wildType','alpha'} );

    nPairs = nClin*nFeat;
    fprintf('Group %s (n=%d): raw p<0.05 = %d/%d, Holm-withinFeature p<0.05 = %d/%d, GLOBAL p = %.4g\n', ...
        gLabel, n, sum(Results.p_wild < alpha, 'omitnan'), nPairs, ...
        sum(Results.p_Holm_withinFeature < alpha, 'omitnan'), nPairs, ...
        p_global);

    outFile = fullfile(FoldName, sprintf('Correlation_Results_Group%d.xlsx', g));
    writetable(Results, outFile, 'Sheet','Pairwise','WriteMode','overwritesheet');
    writetable(Global,  outFile, 'Sheet','Global','WriteMode','overwritesheet');
end

disp('Correlation analysis completed.');
end

function v = resolveVarName(T, nameIn)
    allNames = T.Properties.VariableNames;

    if ismember(nameIn, allNames)
        v = nameIn; return;
    end

    nameTrim = strtrim(nameIn);
    if ismember(nameTrim, allNames)
        v = nameTrim; return;
    end

    name2 = matlab.lang.makeValidName(nameIn);
    if ismember(name2, allNames)
        v = name2; return;
    end

    name3 = matlab.lang.makeValidName(nameTrim);
    if ismember(name3, allNames)
        v = name3; return;
    end

    error('Variable "%s" not found in table. Check Excel header / VariableNamingRule.', nameIn);
end

function x = toNumeric(v)
    if isnumeric(v)
        x = double(v);
    elseif islogical(v)
        x = double(v);
    else
        x = str2double(string(v));
    end
end

function p_holm = holm_bonferroni(p)
    p = p(:);
    m = numel(p);

    p_holm = nan(m,1);
    isOK = isfinite(p);
    if ~any(isOK)
        return;
    end

    p0 = p(isOK);
    m0 = numel(p0);

    [ps, idx] = sort(p0, 'ascend');
    adj = (m0 - (0:m0-1)') .* ps;
    adj = cummax(adj);
    adj(adj > 1) = 1;

    tmp = nan(m0,1);
    tmp(idx) = adj;

    p_holm(isOK) = tmp;
end
