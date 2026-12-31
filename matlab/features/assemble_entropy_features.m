function assemble_entropy_features()
% Join both feature families by recording basename and preserve aligned segment rows.
root = fullfile('data','features');
register = fullfile(root,'participants.xlsx');
opts = detectImportOptions(register,'VariableNamingRule','preserve');
opts = setvartype(opts,'ID','string');
T = readtable(register,opts);
clinical = {'SAI_total','TAI_total','attentional impulsivity','non-planning impulsivity', ...
    'motor impulsivity','BIS'};
hasClinical = all(ismember(clinical,T.Properties.VariableNames));
if hasClinical, scales = T(:,clinical); end
T = T(:,{'ID','Group','BDI'});
T.ID = strtrim(T.ID);
assert(height(T)>0 && all(~ismissing(T.ID) & strlength(T.ID)>0) && ...
    height(T)==numel(unique(lower(T.ID))), 'Participant codes must be unique and nonempty.');
assert(isnumeric(T.Group) && all(ismember(T.Group,[0 1 2])) && ...
    isnumeric(T.BDI) && all(isfinite(T.BDI)), 'Use numeric groups 0, 1 or 2 and finite BDI scores.');
groups = ["MDD","ConvertedBD","DiagnosedBD"];
segments = cell(height(T),1);
subjects = nan(height(T),45);
for i = 1:height(T)
    folder = fullfile('data','clean30s_segments_qc',groups(1+T.Group(i)));
    expected = T.ID(i) + "_seg30s_cleanQC";
    entries = dir(fullfile(folder,'*_seg30s_cleanQC.mat'));
    row = find(strcmpi({entries.name},expected + ".mat"));
    assert(isscalar(row),'Expected a unique segment file for register row %d.',i);
    [~,stem] = fileparts(entries(row).name);
    mseFile = fullfile(folder,'MSE_band_entropy',[stem '_MSE.mat']);
    cseFile = fullfile(folder,[stem '_CSE.mat']);
    assert(isfile(mseFile) && isfile(cseFile),'Entropy:MissingFeatures', ...
        'Both feature families are required for register row %d.',i);
    entropy_qc_source(fullfile(folder,entries(row).name));
    A = load(mseFile,'all_segments_band_entropy','band_entropy_labels','toleranceScope');
    B = load(cseFile,'segment_CSE','feature_labels');
    assert(isfield(A,'toleranceScope'),'Recompute entropy with an explicit tolerance definition.');
    labels = ["MSE_" + string(A.band_entropy_labels),"CSE_" + string(B.feature_labels)];
    if i==1
        featureNames = labels;
        toleranceScope = A.toleranceScope;
    end
    assert(isequal(featureNames,labels) && strcmp(toleranceScope,A.toleranceScope), ...
        'Feature order or tolerance definition differs across recordings.');
    X = [A.all_segments_band_entropy,B.segment_CSE];
    assert(size(X,2)==45 && ~isempty(X) && all(isfinite(X),'all'), ...
        'Review missing or invalid entropy values for register row %d.',i);
    subjects(i,:) = median(X,1);
    segments{i} = [T(repmat(i,size(X,1),1),:),array2table(X,'VariableNames',cellstr(labels))];
end
subjectTable = [T,array2table(subjects,'VariableNames',cellstr(featureNames))];
subjectFile = fullfile(root,'subject_features.xlsx');
segmentFile = fullfile(root,'segment_features.xlsx');
clinicalFile = fullfile(root,'subject_correlation_features.xlsx');
if hasClinical, assert(~isfile(clinicalFile),'Archive the prior clinical workbook.'); end
assert(~isfile(subjectFile) && ~isfile(segmentFile),'Archive previous tables before assembly.');
writetable(subjectTable,subjectFile);
writetable(vertcat(segments{:}),segmentFile);
if hasClinical
    scales.BDITotal = T.BDI;
    writetable([subjectTable,scales],clinicalFile);
end
end
