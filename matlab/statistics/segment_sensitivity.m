function results = segment_sensitivity()
% Repeated subsampling of aligned 30-s segments. No covariate adjustment or
% multiplicity correction is applied to the exploratory rank-sum tests.
root = fullfile('data','features');
input = fullfile(root,'segment_features.xlsx');
opts = detectImportOptions(input,'VariableNamingRule','preserve');
opts = setvartype(opts,'ID','string');
T = readtable(input,opts);
P = readtable(fullfile(root,'Posthoc_WildPermANCOVA_Global.xlsx'));
names = string(T.Properties.VariableNames);
names = names(startsWith(names,["MSE_","CSE_"]));
assert(nnz(startsWith(names,"MSE_"))==24 && nnz(startsWith(names,"CSE_"))==21, ...
    'Expected 24 MSE and 21 CSE features.');
X = T{:,names};
assert(~any(ismissing(T.ID)) && all(isfinite(X),'all'), 'Missing ID or invalid features.');
% Bind every segment to the participant table used by ANCOVA before sampling.
source = fullfile(root,'subject_features.xlsx');
opts = detectImportOptions(source,'VariableNamingRule','preserve');
opts = setvartype(opts,'ID','string');
A = readtable(source,opts);
subjectNames = string(A.Properties.VariableNames);
subjectNames = subjectNames(startsWith(subjectNames,["MSE_","CSE_"]));
assert(isequal(sort(names),sort(subjectNames)) && ...
    all(ismember(["ID","Group","BDI"],string(A.Properties.VariableNames))) && ...
    all(ismember(["Group","BDI"],string(T.Properties.VariableNames))), ...
    'Entropy:SegmentAlignment','The subject and segment tables require matching features, ID, Group and BDI.');
T.ID = strtrim(T.ID);
A.ID = strtrim(A.ID);
[idx,ids] = findgroups(T.ID);
[found,position] = ismember(ids,A.ID);
assert(all(found) && numel(ids)==height(A) && ...
    all(~ismissing(A.ID) & strlength(A.ID)>0) && numel(unique(lower(A.ID)))==height(A), ...
    'Entropy:SegmentAlignment','Participant IDs disagree with the ANCOVA input.');
assert(all(T.Group==A.Group(position(idx))) && all(T.BDI==A.BDI(position(idx))), ...
    'Entropy:SegmentAlignment','Group or BDI disagrees with the ANCOVA input.');
rows = accumarray(idx,(1:height(T))',[],@(v){v});
reference = A{position,names};
overall = splitapply(@(values) median(values,1),X,idx);
assert(all(isfinite(reference),'all') && ...
    all(abs(overall-reference)<=1e-10*max(1,abs(reference)),'all'), ...
    'Entropy:SegmentAlignment','Segment medians disagree with the ANCOVA input.');
groups = cellfun(@(I) unique(T.Group(I)),rows);
assert(all(ismember(groups,[0 1 2])),'Invalid group codes.');
selected = false(size(names));
if ~isempty(P)
    keep = string(P.Contrast)=="DiagBD-MDD" & P.p_holm_withinVar < .05;
    selected = ismember(names,string(P.Variable(keep)));
end
old = rng(20260212,'twister');
restore = onCleanup(@() rng(old));
results = table();
B = 100;
for k = 1:8
    eligible = cellfun(@numel,rows)>=k;
    n = nnz(eligible);
    if n<2, continue; end
    bySubject = rows(eligible);
    g = groups(eligible);
    values = zeros(n,numel(names),B);
    fullEstimate = overall(eligible,:);
    for j = 1:n
        I = bySubject{j};
        for b = 1:B
            values(j,:,b) = median(X(I(randperm(numel(I),k)),:),1);
        end
    end
    mu = mean(values,3);
    mu(mu==0) = NaN;
    cv = mean(100*std(values,0,3)./abs(mu),1,'omitnan');
    rho = nan(B,numel(names));
    hits = nan(B,numel(names));
    for b = 1:B
        rho(b,:) = diag(corr(values(:,:,b),fullEstimate)).';
        if any(g==0) && any(g==2)
            for f = find(selected)
                p = ranksum(values(g==0,f,b),values(g==2,f,b),'tail','both');
                if isfinite(p), hits(b,f) = p<.05; end
            end
        end
    end
    result = table(repmat(k,numel(names),1),repmat(n,numel(names),1),names(:), ...
        cv(:),mean(rho,1,'omitnan').',mean(hits,1,'omitnan').', ...
        'VariableNames',{'Segments','N','Feature','MeanCVPercent','MeanPearsonR','RankSumHitRate'});
    results = [results; result];
end
assert(~isempty(results),'At least two eligible participants are required.');
writetable(results,fullfile(root,'segment_sensitivity.xlsx'),'WriteMode','overwritesheet');
end
