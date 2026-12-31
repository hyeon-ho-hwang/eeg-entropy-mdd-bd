% compute_cross_sample_entropy.m
% Batch computation of 21 intra- and inter-regional cross-sample entropy (CSE)
% features across 15 non-overlapping 2-s epochs per 30-s resting-state EEG segment
% (Richman & Moorman, 2000; fs = 1000 Hz).

function compute_cross_sample_entropy(use_parallel)
if nargin<1, use_parallel = false; end
validateattributes(use_parallel,{'logical'},{'scalar'});

base_path   = fullfile('data', 'clean30s_segments_qc');
directories = {'DiagnosedBD', 'ConvertedBD', 'MDD'};

sampling_rate      = 1000;
segment_length_sec = 30;
epoch_length_sec   = 2;
epoch_samples      = sampling_rate * epoch_length_sec;
segment_samples    = sampling_rate * segment_length_sec;
expected_epochs    = segment_samples / epoch_samples;

if abs(expected_epochs - round(expected_epochs)) > eps
    error('ConfigurationError:Epoching', ...
        'segment_samples (%d) must be divisible by epoch_samples (%d).', segment_samples, epoch_samples);
end
expected_epochs = round(expected_epochs);

m    = 2;
r    = 0.15;
norm_method = 2;
tau  = 1;

if use_parallel && isempty(gcp('nocreate'))
    parpool('local');
end

nChannels_expected = 62;

clusters = struct();
clusters.left_frontal   = [4, 9, 8, 7];
clusters.right_frontal  = [5, 11, 12, 13];
clusters.left_parietal  = [45, 44, 43, 53, 52];
clusters.right_parietal = [47, 48, 49, 55, 56];
clusters.left_central   = [18, 17, 16, 27, 26, 25, 36, 35, 34];
clusters.right_central  = [20, 21, 22, 29, 30, 31, 38, 39, 40];

cluster_order = {'left_frontal','right_frontal','left_parietal','right_parietal','left_central','right_central'};

validate_clusters(clusters, cluster_order, nChannels_expected);

[intraPairs, interPairs, feature_labels] = build_feature_definitions(clusters, cluster_order);
nFeat = numel(feature_labels);
if nFeat ~= 21
    error('FeatureDefError:CountMismatch', 'Expected 21 features, got %d.', nFeat);
end

parameters = struct();
parameters.m             = m;
parameters.r             = r;
parameters.norm          = norm_method;
parameters.tau           = tau;
parameters.sampling_rate = sampling_rate;
parameters.epoch_length  = epoch_length_sec;
parameters.clusters      = clusters;

epoch_indices = cell(expected_epochs, 1);
for e = 1:expected_epochs
    epoch_indices{e} = (e-1)*epoch_samples + (1:epoch_samples);
end

num_total   = 0;
num_success = 0;
num_failed  = 0;
num_skipped = 0;

t0 = tic;

fprintf('==== CSE batch processing started ====\n');
fprintf('Base path: %s\n', base_path);
fprintf('Directories: %s\n', strjoin(directories, ', '));
fprintf('Epoch: %d sec (%d samples), Segment: %d sec (%d samples), Expected epochs/segment: %d\n', ...
    epoch_length_sec, epoch_samples, segment_length_sec, segment_samples, expected_epochs);
fprintf('CSE params: m=%d, r=%.3f, norm=%d, tau=%d\n', m, r, norm_method, tau);
fprintf('Parallel: %s\n', ternary(use_parallel, 'ON (parfor over segments)', 'OFF (serial)'));

for d = 1:numel(directories)
    dir_path = fullfile(base_path, directories{d});
    if exist(dir_path, 'dir') ~= 7
        msg = sprintf('WARNING: Directory not found -> %s (skipping)', dir_path);
        fprintf(2, '%s\n', msg);
        continue;
    end

    files = dir(fullfile(dir_path, '*_seg30s_cleanQC.mat'));
    if isempty(files)
        msg = sprintf('INFO: No .mat files in %s', dir_path);
        fprintf('%s\n', msg);
        continue;
    end

    fprintf('\n---- Directory: %s | %d mat files detected ----\n', dir_path, numel(files));

    for f = 1:numel(files)
        file_name = files(f).name;

        num_total = num_total + 1;
        in_file   = fullfile(dir_path, file_name);
        [~, baseName, ext] = fileparts(in_file);
        out_file  = fullfile(dir_path, [baseName '_CSE' ext]);

        fprintf('\n[%d] Processing: %s\n', num_total, in_file);

        qcSha256 = entropy_qc_source(in_file);
        if isfile(out_file)
            msg = sprintf('  Verified prior CSE output: %s', out_file);
            fprintf('%s\n', msg);
            num_skipped = num_skipped + 1;
            continue;
        end

        try
            segments = validated_entropy_segments(in_file);
            nSeg = size(segments,3);
        catch ME
            fprintf(2,'Input validation failed: %s\n',ME.message);
            num_failed = num_failed+1;
            continue;
        end

        segment_CSE = nan(nSeg, nFeat);
        validSeg    = false(nSeg, 1);
        segLogs     = cell(nSeg, 1);

        if use_parallel
            parfor k = 1:nSeg
                segData_k = segments(:, 1:segment_samples, k);
                [segment_CSE(k,:), validSeg(k), segLogs{k}] = process_one_segment( ...
                    segData_k, k, epoch_indices, intraPairs, interPairs, m, r, norm_method, tau);
            end
        else
            for k = 1:nSeg
                segData_k = segments(:, 1:segment_samples, k);
                [segment_CSE(k,:), validSeg(k), segLogs{k}] = process_one_segment( ...
                    segData_k, k, epoch_indices, intraPairs, interPairs, m, r, norm_method, tau);
            end
        end

        for k = 1:nSeg
            if ~isempty(segLogs{k})
                for li = 1:numel(segLogs{k})
                    msg = sprintf('  %s', segLogs{k}{li});
                    fprintf(2, '%s\n', msg);
                end
            end
        end

        if any(validSeg)
            subject_CSE = median(segment_CSE(validSeg, :), 1);
        else
            subject_CSE = nan(1, nFeat);
            msg = sprintf('  INFO: no valid segments after QC/error handling -> subject_CSE set to NaN -> %s', in_file);
            fprintf(2, '%s\n', msg);
        end

        if any(~isfinite(subject_CSE))
            subject_CSE = nan(1, nFeat);
            msg = sprintf('  INFO: subject_CSE contains NaN/Inf -> forced to NaN vector -> %s', in_file);
            fprintf(2, '%s\n', msg);
        end

        assert(isequal(qcSha256,entropy_qc_source(in_file)) && ~isfile(out_file), ...
            'Entropy:SourceChanged','QC input or CSE output changed during computation.');
        try
            save(out_file, 'qcSha256', 'subject_CSE', 'segment_CSE', 'feature_labels', 'parameters');
            if any(validSeg)
                fprintf('  OK: saved -> %s (valid segments: %d/%d)\n', out_file, nnz(validSeg), nSeg);
                num_success = num_success + 1;
            else
                fprintf('  OK (empty/invalid): saved -> %s (valid segments: 0/%d)\n', out_file, nSeg);
                num_skipped = num_skipped + 1;
            end
        catch ME_save
            msg = sprintf('  FAIL: save error -> %s | %s', out_file, ME_save.message);
            fprintf(2, '%s\n', msg);
            num_failed = num_failed + 1;
            continue;
        end
    end
end

elapsed = toc(t0);

fprintf('\n==== CSE batch processing finished ====\n');
fprintf('Total files considered: %d\n', num_total);
fprintf('Success (valid subject_CSE): %d\n', num_success);
fprintf('Failed:                     %d\n', num_failed);
fprintf('Skipped/Empty/Invalid:      %d\n', num_skipped);
fprintf('Elapsed time (sec):         %.1f\n', elapsed);

assert(num_success+num_skipped>0,'No CSE output was generated or found.');
if num_failed>0
    warning('Entropy:Batch','%d recordings could not be processed.',num_failed);
end
end

function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end

function validate_clusters(clusters, cluster_order, nChannels_expected)
    allIdx = [];
    for i = 1:numel(cluster_order)
        cname = cluster_order{i};
        if ~isfield(clusters, cname)
            error('ClusterError:MissingField', 'clusters.%s is missing.', cname);
        end
        idx = clusters.(cname);
        if isempty(idx) || ~isnumeric(idx)
            error('ClusterError:Empty', 'clusters.%s is empty or non-numeric.', cname);
        end
        idx = idx(:)';
        if any(idx ~= round(idx))
            error('ClusterError:NonInteger', 'clusters.%s contains non-integer indices.', cname);
        end
        if any(idx < 1) || any(idx > nChannels_expected)
            error('ClusterError:OutOfRange', 'clusters.%s contains out-of-range indices (1..%d).', cname, nChannels_expected);
        end
        if numel(unique(idx)) ~= numel(idx)
            error('ClusterError:DuplicateWithin', 'clusters.%s contains duplicated indices.', cname);
        end
        allIdx = [allIdx, idx];
    end

    if numel(unique(allIdx)) ~= numel(allIdx)
        warning('ClusterWarning:OverlapAcrossClusters', ...
            'Some channel indices appear in multiple clusters. Please verify cluster definitions.');
    end
end

function [intraPairs, interPairs, feature_labels] = build_feature_definitions(clusters, cluster_order)

    nC = numel(cluster_order);
    nIntra = nC;
    nInter = nC*(nC-1)/2;

    intraPairs = cell(1, nIntra);
    interPairs = cell(1, nInter);
    feature_labels = cell(1, nIntra + nInter);

    for i = 1:nC
        cname = cluster_order{i};
        idx = clusters.(cname);
        idx = idx(:);
        intraPairs{i} = nchoosek(idx, 2);
        feature_labels{i} = ['intra_' cname];
    end

    p = 1;
    lbl = nIntra + 1;
    for i = 1:nC-1
        for j = i+1:nC
            ci = cluster_order{i};
            cj = cluster_order{j};
            idxA = clusters.(ci);
            idxB = clusters.(cj);
            [A,B] = ndgrid(idxA(:), idxB(:));
            interPairs{p} = [A(:), B(:)];
            feature_labels{lbl} = ['inter_' ci '_' cj];
            p   = p + 1;
            lbl = lbl + 1;
        end
    end
end

function [segCSE_row, isValid, localLogs] = process_one_segment(segData, segIdx, epoch_indices, intraPairs, interPairs, m, R, normMethod, tau)

    nFeat = numel(intraPairs) + numel(interPairs);
    nEpoch = numel(epoch_indices);

    segCSE_row = nan(1, nFeat);
    isValid    = false;
    localLogs  = {};

    if ~all(isfinite(segData(:)))
        localLogs{end+1} = sprintf('Segment %d SKIP: non-finite values (NaN/Inf) in segment data.', segIdx);
        return;
    end

    epochCSE = nan(nEpoch, nFeat);

    for e = 1:nEpoch
        idx = epoch_indices{e};
        epochData = double(segData(:, idx));

        try
            epochCSE(e, :) = compute_epoch_CSE_features(epochData, intraPairs, interPairs, m, R, normMethod, tau);
        catch ME_epoch
            localLogs{end+1} = sprintf('Segment %d FAIL at epoch %d: %s', segIdx, e, ME_epoch.message);
            return;
        end
    end

    segCSE_row = median(epochCSE, 1);
    if any(~isfinite(segCSE_row))
        localLogs{end+1} = sprintf('Segment %d FAIL: non-finite segment median (NaN/Inf).', segIdx);
        segCSE_row = nan(1, nFeat);
        isValid = false;
        return;
    end

    isValid = true;
end

function feat = compute_epoch_CSE_features(epochData, intraPairs, interPairs, m, R, normMethod, tau)

    if ~isnumeric(epochData) || ~isreal(epochData)
        error('EpochError:Type', 'epochData must be a real numeric matrix.');
    end
    if any(std(epochData(unique(vertcat(intraPairs{:})),:),0,2)==0)
        error('EpochError:Constant','CSE requires nonconstant channels in every epoch.');
    end
    if ~all(isfinite(epochData(:)))
        error('EpochError:NonFinite', 'epochData contains NaN/Inf.');
    end

    nFeat = numel(intraPairs) + numel(interPairs);
    feat = zeros(1, nFeat);

    fi = 1;
    for k = 1:numel(intraPairs)
        pairs = intraPairs{k};
        vals = nan(size(pairs,1), 1);

        for p = 1:size(pairs,1)
            x = epochData(pairs(p,1), :);
            y = epochData(pairs(p,2), :);

            v = fast_cse(x, y, m, R, normMethod, tau);
            if isfinite(v)
                vals(p) = v;
            end
        end

        feat(fi) = mean(vals);
        fi = fi + 1;
    end

    for k = 1:numel(interPairs)
        pairs = interPairs{k};
        vals = nan(size(pairs,1), 1);

        for p = 1:size(pairs,1)
            x = epochData(pairs(p,1), :);
            y = epochData(pairs(p,2), :);

            v = fast_cse(x, y, m, R, normMethod, tau);
            if isfinite(v)
                vals(p) = v;
            end
        end

        feat(fi) = mean(vals);
        fi = fi + 1;
    end
end

% Vectorized Cross-Sample Entropy (Richman & Moorman, 2000): norm=1 applies min-max [0,1]
% rescaling with mean-SD tolerance; norm=2 applies per-series z-score standardization with r=R;
% returns NaN if Bmr==0 and Inf if Bmr>0 with Amr==0.
function xSE_opt = fast_cse(x, y, m, R, norm, tau)

    narginchk(5, 6);
    if nargin < 6 || isempty(tau)
        tau = 1;
    end

    if ~isvector(x) || ~isvector(y)
        error('fast_cse:InputType', 'x and y must be vectors.');
    end
    if ~isnumeric(x) || ~isnumeric(y) || ~isreal(x) || ~isreal(y)
        error('fast_cse:InputType', 'x and y must be real numeric vectors.');
    end

    x = double(x(:));
    y = double(y(:));

    if numel(x) ~= numel(y)
        error('fast_cse:LengthMismatch', 'x and y must have the same length.');
    end

    validateattributes(m,   {'numeric'}, {'scalar','integer','>=',1});
    validateattributes(tau, {'numeric'}, {'scalar','integer','>=',1});
    validateattributes(R,   {'numeric'}, {'scalar','real','finite','positive'});
    validateattributes(norm,{'numeric'}, {'scalar','integer'});

    if ~all(isfinite(x)) || ~all(isfinite(y))
        error('fast_cse:NonFinite', 'x and y must be finite (no NaN/Inf).');
    end

    N = numel(x);
    L = N - m*tau;
    if L < 1
        error('fast_cse:TooShort', ...
              'Time series too short: need N >= m*tau + 1. (N=%d, m=%d, tau=%d)', N, m, tau);
    end

    switch norm
        case 1
            xmin = min(x); xmax = max(x);
            ymin = min(y); ymax = max(y);

            dx = xmax - xmin;
            dy = ymax - ymin;

            if dx == 0 || dy == 0
                xSE_opt = NaN;
                warning('fast_cse:ConstantSignal', ...
                        'Constant signal under norm==1 (max==min). CSE undefined -> NaN.');
                return;
            end

            xn = (x - xmin) ./ dx;
            yn = (y - ymin) ./ dy;
            r = R * ((std(xn) + std(yn)) / 2);

        case 2
            sx = std(x);
            sy = std(y);

            if sx == 0 || sy == 0
                xSE_opt = NaN;
                warning('fast_cse:ZeroStd', ...
                        'Zero standard deviation under norm==2. CSE undefined -> NaN.');
                return;
            end

            xn = (x - mean(x)) ./ sx;
            yn = (y - mean(y)) ./ sy;
            r = R;

        otherwise
            error('fast_cse:NormUnsupported', 'norm must be 1 or 2.');
    end

    xn = double(xn);
    yn = double(yn);
    r  = double(r);

    % One pointwise comparison map serves both template lengths.
    Bmr = 0;
    Amr = 0;
    for first = 1:1024:L
        j = first:min(first+1023,L);
        d = abs(xn - yn(first:j(end)+m*tau).') <= r;
        mask = d(1:L,1:numel(j));
        for k = 1:m-1
            mask = mask & d((1:L)+k*tau,(1:numel(j))+k*tau);
        end
        Bmr = Bmr + nnz(mask);
        Amr = Amr + nnz(mask & d((1:L)+m*tau,(1:numel(j))+m*tau));
    end

    if Bmr == 0
        xSE_opt = NaN;
        warning('fast_cse:NoMatchAtM', 'No matches at m (Bmr=0) -> NaN.');
        return;
    elseif Amr == 0
        xSE_opt = Inf;
        warning('fast_cse:NoMatchAtMp1', 'No matches at m+1 (Amr=0) -> Inf.');
        return;
    else
        xSE_opt = -log(Amr/Bmr);
    end
end
