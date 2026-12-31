function test_entropy_statistics()
% End-to-end synthetic fixture for participant aggregation and group inference.
previous = pwd;
stream = rng(442,'twister');
restoreFolder = onCleanup(@() cd(previous));
restoreRng = onCleanup(@() rng(stream));
scratch = tempname;
mkdir(scratch);
cd(scratch);
fprintf('Synthetic test output: %s\n', scratch);
mkdir(fullfile('data','features'));
n = 54;
ID = "Synthetic" + (1:n)';
Group = repelem((0:2)',18);
BDI = round(rand(n,1)*25);
clinical = {'SAI_total','TAI_total','attentional impulsivity', ...
    'non-planning impulsivity','motor impulsivity','BIS'};
participants = [table(ID,Group,BDI),array2table(randn(n,6),'VariableNames',clinical)];
writetable(participants,fullfile('data','features','participants.xlsx'));
groups = ["MDD","ConvertedBD","DiagnosedBD"];
band_entropy_labels = cellstr("region_"+(1:24));
feature_labels = cellstr("pair_"+(1:21));
toleranceScope = 'segment';
for i = 1:n
    folder = fullfile('data','clean30s_segments_qc',groups(Group(i)+1));
    if ~isfolder(folder), mkdir(fullfile(folder,'MSE_band_entropy')); end
    stem = ID(i)+"_seg30s_cleanQC";
    qcFile = fullfile(folder,stem+".mat");
    save(qcFile,'i');
    qcSha256 = entropy_qc_source(qcFile);
    all_segments_band_entropy = 1+rand(8,24);
    all_segments_band_entropy(:,1) = all_segments_band_entropy(:,1)+Group(i)/2;
    segment_CSE = 1+rand(8,21);
    segment_CSE(:,1) = segment_CSE(:,1)+(Group(i)==1)*.9;
    save(fullfile(folder,'MSE_band_entropy',stem+"_MSE.mat"), ...
        'all_segments_band_entropy','band_entropy_labels','toleranceScope','qcSha256');
    save(fullfile(folder,stem+"_CSE.mat"),'segment_CSE','feature_labels','qcSha256');
end
assemble_entropy_features();
A = readtable(fullfile('data','features','subject_features.xlsx'));
assert(height(A)==n && width(A)==48);
[features,globalTest,posthoc] = wild_bootstrap_ancova();
assert(height(features)==45 && globalTest.p_global<=.05 && globalTest.nPerm==20000);
assert(all(posthoc.p_holm_withinVar>=posthoc.p_wild) && nnz(posthoc.p_holm_withinVar<.05)>=4);

% Cross-check all 45 ANCOVA F statistics using direct least squares.
X = [ones(n,1),Group==1,Group==2,BDI-mean(BDI)];
Y = A{:,4:48};
reduced = X(:,[1,4]);
res1 = Y-X*(X\Y);
res0 = Y-reduced*(reduced\Y);
reference = (sum(res0.^2,1)-sum(res1.^2,1))/2./(sum(res1.^2,1)/(n-4));
assert(max(abs(reference(:)-features.F_classical))<1e-10);
wild_bootstrap_spearman_correlation();
for g = 0:2
    r = readtable(fullfile('data','features',sprintf('Correlation_Results_Group%d.xlsx',g)));
    assert(height(r)>0 && all(r.p_Holm_withinFeature>=r.p_wild));
end
stability = segment_sensitivity();
assert(height(stability)==45*8 && nnz(isfinite(stability.RankSumHitRate))>=8);
assert(max(abs(stability.MeanCVPercent(stability.Segments==8)))<1e-10);
disp('Synthetic entropy statistics tests passed.');
end
