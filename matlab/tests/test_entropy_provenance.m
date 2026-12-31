function test_entropy_provenance()
% Simulate existing feature files without rerunning the entropy estimators.
previous = pwd;
restoreFolder = onCleanup(@() cd(previous));
scratch = tempname;
mkdir(scratch);
cd(scratch);
folder = fullfile('data','clean30s_segments_qc','MDD');
root = fullfile('data','features');
mkdir(fullfile(folder,'MSE_band_entropy'));
mkdir(root);
T = table("Synthetic",0,5,'VariableNames',{'ID','Group','BDI'});
writetable(T,fullfile(root,'participants.xlsx'));

stem = 'Synthetic_seg30s_cleanQC';
qc = fullfile(folder,[stem '.mat']);
mse = fullfile(folder,'MSE_band_entropy',[stem '_MSE.mat']);
cse = fullfile(folder,[stem '_CSE.mat']);
segments = zeros(62,30000,'single');
segments(1,1) = 1;
save(qc,'segments');
qcSha256 = entropy_qc_source(qc);
toleranceScope = 'segment';
all_segments_band_entropy = 1:24;
segment_CSE = 1:21;
band_entropy_labels = cellstr("region_"+(1:24));
feature_labels = cellstr("pair_"+(1:21));
save(mse,'qcSha256','all_segments_band_entropy','band_entropy_labels','toleranceScope');
save(cse,'segment_CSE','feature_labels');
actions = {@compute_band_scale_mse,@compute_cross_sample_entropy,@assemble_entropy_features};
checkRejection(actions,'Entropy:MissingSource');
save(cse,'qcSha256','-append');
compute_band_scale_mse();
compute_cross_sample_entropy();

segments(1,1) = 2;
save(qc,'segments');
checkRejection(actions,'Entropy:SourceMismatch');
segments = zeros(62,30000,0,'single');
save(qc,'segments');
checkRejection(actions,'Entropy:SourceMismatch');
assert(~isfile(fullfile(root,'subject_features.xlsx')) && ~isfile(fullfile(root,'segment_features.xlsx')));
a = load(mse,'qcSha256');
b = load(cse,'qcSha256');
assert(isequal(a.qcSha256,qcSha256) && isequal(b.qcSha256,qcSha256));
disp('Entropy provenance tests passed.');
end

function checkRejection(actions,expected)
for i=1:numel(actions)
    try
        actions{i}();
    catch ME
        if strcmp(ME.identifier,expected), continue; end
        rethrow(ME);
    end
    error('Entropy:TestFailure','The stage accepted missing or mismatched QC provenance.');
end
end
