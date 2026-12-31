function T = extract_clean30s_segments_qc(cfg)
% EXTRACT_CLEAN30S_SEGMENTS_QC Extract quality-controlled 30-s EEG segments.
%   Selects non-overlapping 30-s resting-state segments from continuous EEGLAB
%   .set recordings (assumed in microvolts, 62 channels, 1000 Hz) using amplitude
%   hard gates and multi-metric QC. Fallback selection is disabled by default.
%   Dependencies: EEGLAB and Signal Processing Toolbox.

if nargin < 1 || isempty(cfg)
    cfg = defaultCfg();
else
    cfg = mergeStructRecursive(defaultCfg(), cfg);
end

ensureDir(cfg.out_root);

ts = char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'));
logFile = fullfile(cfg.out_root, sprintf('clean30s_extract_log_%s.txt', ts));

if cfg.logging.diary_enable
    diary(logFile);
    stopDiary = onCleanup(@() diary('off'));
end

fprintf('====================================================================\n');
fprintf('Clean 30-s non-overlap EEG segment extraction + QC\n');
fprintf('Start time            : %s\n', char(datetime('now','Format','yyyy-MM-dd HH:mm:ss')));
fprintf('Output root           : %s\n', cfg.out_root);
if cfg.logging.diary_enable, fprintf('Log file              : %s\n',logFile); end
fprintf('Parallel enabled      : %d\n', cfg.parallel.enable);
fprintf('EEG amplitude units   : %s (EEG.data is assumed to be microvolts)\n', cfg.signal.units);
fprintf('Segment length        : %g s (%d samples @ %d Hz)\n', cfg.segment.sec, ...
    round(cfg.segment.sec * cfg.segment.srate_hz), cfg.segment.srate_hz);
fprintf('Hard gate             : max(|x|) <= %g uV\n', cfg.artifact.peak_abs_uV);
fprintf('Boundary exclusion    : %d (margin = %.3f s)\n', cfg.boundary.exclude, cfg.boundary.exclude_margin_sec);
fprintf('Top-K (full QC)       : %s\n', num2str(cfg.prescreen.topK));
fprintf('Prescreen fallback    : %d\n', cfg.prescreen.fallback_if_no_clean);
fprintf('Select-best fallback  : %d (prefer_nonboundary=%d, allow_hard_fail=%d)\n', ...
    cfg.fallback.enable, cfg.fallback.prefer_nonboundary, cfg.fallback.allow_hardgate_fail);
fprintf('====================================================================\n\n');

ensureEEGLABInitialized(cfg.eeglab_root);

checkDependencies();

jobs = buildJobList(cfg);
if isempty(jobs)
    if cfg.logging.diary_enable, diary off; end
    error('No .set files found under configured group folders.');
end

assert(~any(isfile({jobs.outMat})),'Entropy:ExistingQC', ...
    'QC output already exists. Use a fresh private output directory or archive the old results.');

fprintf('Discovered %d job(s) across %d group(s).\n\n', numel(jobs), numel(cfg.groups));

overallTic = tic;

workerLogFile = '';
if cfg.parallel.enable
    [rows, workerLogFile] = runParallel(jobs, cfg, ts);
else
    rows = runSequential(jobs, cfg);
end

totalTimeSec = toc(overallTic);

manifestStruct = [rows{:}];
T = struct2table(manifestStruct, 'AsArray', true);

manifest_csv = fullfile(cfg.out_root, sprintf('manifest_%s.csv', ts));
manifest_mat = fullfile(cfg.out_root, sprintf('manifest_%s.mat', ts));

writetable(T, manifest_csv);
save(manifest_mat, 'T', 'cfg', 'jobs', 'logFile', 'workerLogFile');
fprintf('Saved manifests: %s and %s\n',manifest_csv,manifest_mat);

n_ok      = sum(strcmpi(string(T.status), "ok"));
n_okfb    = sum(strcmpi(string(T.status), "ok_fallback"));
n_noseg   = sum(strcmpi(string(T.status), "no_segment"));
n_noclean = sum(strcmpi(string(T.status), "no_clean_segment"));
n_skip    = sum(startsWith(string(T.status), "skipped", 'IgnoreCase', true));
n_fail    = sum(strcmpi(string(T.status), "failed"));

fprintf('\n====================================================================\n');
fprintf('Finished time         : %s\n', char(datetime('now','Format','yyyy-MM-dd HH:mm:ss')));
fprintf('Total time            : %.2f min (avg %.2f s/job)\n', totalTimeSec/60, totalTimeSec/max(1,numel(jobs)));
fprintf('OK                    : %d\n', n_ok);
fprintf('OK (fallback)         : %d\n', n_okfb);
fprintf('No segment            : %d\n', n_noseg);
fprintf('No clean (fallback off): %d\n', n_noclean);
fprintf('Skipped               : %d\n', n_skip);
fprintf('Failed                : %d\n', n_fail);
if cfg.parallel.enable && ~isempty(workerLogFile)
    fprintf('Worker log            : %s\n', workerLogFile);
end
fprintf('====================================================================\n');

if n_fail>0
    warning('EEG:QCFailure','At least one recording failed. Review the private manifest.');
end

end

function cfg = defaultCfg()

cfg = struct();

cfg.eeglab_root = '';

cfg.groups = struct( ...
    'name',   {'DiagnosedBD','ConvertedBD','MDD'}, ...
    'in_dir', { ...
        fullfile('data', 'preprocessed', 'DiagnosedBD'), ...
        fullfile('data', 'preprocessed', 'ConvertedBD'), ...
        fullfile('data', 'preprocessed', 'MDD')} );

cfg.out_root = fullfile('data', 'clean30s_segments_qc');

cfg.signal = struct();
cfg.signal.units = 'uV';
cfg.signal.units_long = 'microvolts';
cfg.signal.units_statement = ['EEGLAB EEG.data values are assumed to be expressed in microvolts (uV). ' ...
                              'No amplitude scaling is performed by this pipeline.'];

cfg.segment = struct();
cfg.segment.sec      = 30;
cfg.segment.srate_hz = 1000;
cfg.segment.nchan    = 62;

cfg.boundary = struct();
cfg.boundary.exclude = true;
cfg.boundary.exclude_margin_sec = 0.0;

cfg.artifact = struct();
cfg.artifact.peak_abs_uV = 90;

cfg.prescreen = struct();
cfg.prescreen.enable = false;
cfg.prescreen.topK   = Inf;
cfg.prescreen.weights = struct('amplitude', 0.40, 'gradient', 0.30, 'kurtosis', 0.30);
cfg.prescreen.fallback_if_no_clean = true;

cfg.qc = struct();

cfg.qc.amplitude = struct();
cfg.qc.amplitude.ptp_threshold_uV   = 90;
cfg.qc.amplitude.ptp_win_sec        = 0.20;
cfg.qc.amplitude.pass_ratio         = 0.90;

cfg.qc.variance = struct();
cfg.qc.variance.robust_zthr  = 3;
cfg.qc.variance.pass_ratio   = 0.80;

cfg.qc.kurtosis = struct();
cfg.qc.kurtosis.max_dev_u    = 5;
cfg.qc.kurtosis.pass_ratio   = 0.90;

cfg.qc.spectral = struct();
cfg.qc.spectral.slope_range_default = [-2.5, -0.5];
cfg.qc.spectral.pass_ratio          = 0.80;
cfg.qc.spectral.score_softthr       = 0.30;

cfg.qc.spectral.freq_fit_hz = [1 45];
cfg.qc.spectral.exclude_alpha = true;
cfg.qc.spectral.alpha_band_hz = [8 12];

cfg.qc.spectral.welch_win_sec   = 2;
cfg.qc.spectral.welch_ovlp_frac = 0.5;
cfg.qc.spectral.n_logfreq       = 64;
cfg.qc.spectral.nfft_cap        = 16384;

cfg.qc.spectral.auto_calibrate      = true;
cfg.qc.spectral.auto_win_sec        = 10;
cfg.qc.spectral.auto_num_windows    = 12;
cfg.qc.spectral.auto_half_range_min = 0.9;
cfg.qc.spectral.auto_clamp          = [-4.0, -0.2];

cfg.qc.gradient = struct();
cfg.qc.gradient.use_bandlimit = true;
cfg.qc.gradient.band_hz       = [1 45];
cfg.qc.gradient.filter_order  = 4;
cfg.qc.gradient.quantile      = 99.9;
cfg.qc.gradient.zthr          = 6;
cfg.qc.gradient.pass_ratio    = 0.80;

cfg.qc.weights = struct( ...
    'amplitude', 0.30, ...
    'variance',  0.20, ...
    'kurtosis',  0.20, ...
    'spectral',  0.15, ...
    'gradient',  0.15);

cfg.selection = struct();
cfg.selection.max_segments_to_save = Inf;
cfg.selection.sort_saved_by = "time";

cfg.validation = struct();
cfg.validation.require_continuous = true;
cfg.validation.fail_on_naninf     = true;
cfg.validation.enforce_srate      = true;
cfg.validation.enforce_nchan      = true;

cfg.io = struct();
cfg.io.save_precision  = 'single';
cfg.io.save_v73        = true;
cfg.io.filename_suffix = '_seg30s_cleanQC.mat';

cfg.parallel = struct();
cfg.parallel.enable   = false;
cfg.parallel.nWorkers = [];

cfg.logging = struct();
cfg.logging.diary_enable = false;
cfg.logging.verbose      = true;
cfg.logging.max_examples = 5;

cfg.fallback = struct();
cfg.fallback.enable = false;
cfg.fallback.prefer_nonboundary = true;
cfg.fallback.allow_hardgate_fail = false;
cfg.fallback.boundary_penalty = 0.25;
cfg.fallback.peak_abs_weight = 0.10;

end

function checkDependencies()
req = { ...
    'eeglab', ...
    'pop_loadset', ...
    'pwelch', ...
    'butter', ...
    'filtfilt', ...
    'hamming' ...
    };

missing = {};
for i = 1:numel(req)
    if exist(req{i}, 'file') == 0 && exist(req{i}, 'builtin') == 0
        missing{end+1} = req{i};
    end
end

if ~isempty(missing)
    error(['Missing required function(s): %s\n' ...
           'Ensure EEGLAB is on path (eeglab, pop_loadset) and Signal Processing Toolbox is installed (pwelch, butter, filtfilt, hamming).'], ...
           strjoin(missing, ', '));
end
end

function jobs = buildJobList(cfg)
jobs = struct('group', {}, 'inDir', {}, 'outDir', {}, 'inFile', {}, 'outMat', {});
k = 0;

for g = 1:numel(cfg.groups)
    gname = cfg.groups(g).name;
    inDir = cfg.groups(g).in_dir;

    if ~exist(inDir, 'dir')
        fprintf('[WARN] Input directory not found. Skipping group: %s\n', inDir);
        continue;
    end

    outDir = fullfile(cfg.out_root, gname);
    ensureDir(outDir);

    files = dir(fullfile(inDir, '*.set'));
    if isempty(files)
        fprintf('[INFO] No .set files in group %s (%s)\n', gname, inDir);
        continue;
    end

    for i = 1:numel(files)
        k = k + 1;
        inFile = files(i).name;
        [~, base, ~] = fileparts(inFile);
        outMat = fullfile(outDir, [base cfg.io.filename_suffix]);

        jobs(k).group = gname;
        jobs(k).inDir = inDir;
        jobs(k).outDir = outDir;
        jobs(k).inFile = inFile;
        jobs(k).outMat = outMat;
    end
end

end

function rows = runSequential(jobs, cfg)
n = numel(jobs);
rows = cell(n, 1);

for j = 1:n
    rows{j} = processOneJob(jobs(j), cfg, [], 0);
end
end

function [rows, workerLogFile] = runParallel(jobs, cfg, ts)
if isempty(gcp('nocreate'))
    if isempty(cfg.parallel.nWorkers)
        parpool();
    else
        parpool(cfg.parallel.nWorkers);
    end
end

DQ = parallel.pool.DataQueue;

workerLogFile = fullfile(cfg.out_root, sprintf('worker_log_%s.txt', ts));
wfid = fopen(workerLogFile, 'a');
if wfid < 0
    error('Failed to open worker log file: %s', workerLogFile);
end
cleanupObj = onCleanup(@() fclose(wfid));

afterEach(DQ, @(s) writeWorkerLog(s, wfid));

n = numel(jobs);
rows = cell(n, 1);

parfor j = 1:n
    task = getCurrentTask();
    if isempty(task), wid = 0; else, wid = task.ID; end
    rows{j} = processOneJob(jobs(j), cfg, DQ, wid);
end

end

function writeWorkerLog(s, wfid)
try
    fprintf('%s\n', s);
catch
end
try
    fprintf(wfid, '%s\n', s);
catch
end
end

function row = processOneJob(job, cfg, DQ, wid)
t0 = tic;
row = initManifestRow(job, cfg);

logMsg(DQ, wid, sprintf('[%s] START  %s', job.group, fullfile(job.inDir, job.inFile)));

assert(~isfile(job.outMat),'Entropy:ExistingQC','QC output appeared after preflight.');

try
    ensureEEGLABInitialized(cfg.eeglab_root);

    EEG = pop_loadset('filename', job.inFile, 'filepath', job.inDir);

    validateEEG(EEG, cfg);

    data = EEG.data;
    fs   = double(EEG.srate);
    nCh  = size(data, 1);
    nS   = size(data, 2);

    segSamp = round(cfg.segment.sec * fs);
    nCand   = floor(nS / segSamp);

    if nCand >= 1
        candStart = (0:nCand-1) * segSamp + 1;
        candEnd   = candStart + segSamp - 1;
    else
        candStart = zeros(0, 1);
        candEnd   = zeros(0, 1);
    end

    row.fs_hz        = fs;
    row.nCh          = nCh;
    row.nSamp        = nS;
    row.duration_sec = safeDiv(nS, fs);
    row.segment_sec  = cfg.segment.sec;
    row.segment_samp = segSamp;
    row.nCand_total  = nCand;

    boundaryMarginSamples = max(0, round(cfg.boundary.exclude_margin_sec * fs));
    [boundaryLatSamples, boundaryLatSec] = getBoundaryLatenciesEEGLAB(EEG, fs, nS);

    boundaryExcluded = false(nCand, 1);
    if cfg.boundary.exclude && nCand > 0 && ~isempty(boundaryLatSamples)
        boundaryExcluded = boundaryMaskFromLatencies(boundaryLatSamples, segSamp, nCand, boundaryMarginSamples);
    end

    slopeRangeUsed = cfg.qc.spectral.slope_range_default;
    calinfo = struct('fallback', true, 'reason', 'auto-calibration not executed', ...
                     'median', NaN, 'mad', NaN, 'n', 0, 'q10', NaN, 'q90', NaN);

    row.slope_lo = slopeRangeUsed(1);
    row.slope_hi = slopeRangeUsed(2);

    if cfg.validation.fail_on_naninf && any(~isfinite(data(:)))
        calinfo = struct('fallback', true, 'reason', 'NaN/Inf detected', ...
                         'median', NaN, 'mad', NaN, 'n', 0, 'q10', NaN, 'q90', NaN);

        [segments, segInfo, meta, qc] = makeEmptyOutput(EEG, job, cfg, fs, nCh, nS, nCand, segSamp, ...
            candStart, candEnd, slopeRangeUsed, calinfo, ...
            boundaryLatSamples, boundaryLatSec, boundaryExcluded, boundaryMarginSamples);

        meta.status = 'skipped_naninf';
        saveSubjectMAT(job.outMat, segments, segInfo, meta, qc, cfg);

        row.status = 'skipped_naninf';
        row.runtime_sec = toc(t0);
        logMsg(DQ, wid, sprintf('[%s] SKIP   NaN/Inf detected -> saved empty: %s', job.group, job.outMat));
        return;
    end

    if nCand < 1
        calinfo = struct('fallback', true, 'reason', 'recording shorter than one segment', ...
                         'median', NaN, 'mad', NaN, 'n', 0, 'q10', NaN, 'q90', NaN);

        [segments, segInfo, meta, qc] = makeEmptyOutput(EEG, job, cfg, fs, nCh, nS, nCand, segSamp, ...
            candStart, candEnd, slopeRangeUsed, calinfo, ...
            boundaryLatSamples, boundaryLatSec, boundaryExcluded, boundaryMarginSamples);

        meta.status = 'no_segment';
        saveSubjectMAT(job.outMat, segments, segInfo, meta, qc, cfg);

        row.status = 'no_segment';
        row.runtime_sec = toc(t0);
        logMsg(DQ, wid, sprintf('[%s] DONE   no segment (too short) -> %s', job.group, job.outMat));
        return;
    end

    if cfg.qc.spectral.auto_calibrate
        [slopeRangeUsed, calinfo] = calibrateSpectralSlopeRangeFromRecording(data, fs, cfg);
    end
    row.slope_lo = slopeRangeUsed(1);
    row.slope_hi = slopeRangeUsed(2);

    gradFilt = designGradientFilter(fs, cfg.qc.gradient.band_hz, cfg.qc.gradient.filter_order);

    peakAbs_uV      = nan(nCand, 1);
    hardAmpPass     = false(nCand, 1);
    artifactPass    = false(nCand, 1);

    preScore   = -inf(nCand, 1);
    preAmp     = nan(nCand, 1);
    preGrad    = nan(nCand, 1);
    preKurt    = nan(nCand, 1);

    doPrescreen = cfg.prescreen.enable && isfinite(cfg.prescreen.topK) && cfg.prescreen.topK > 0 && cfg.prescreen.topK < nCand;

    for i = 1:nCand
        ix = candStart(i):candEnd(i);
        seg = data(:, ix);

        pk = double(max(abs(seg(:))));
        peakAbs_uV(i)  = pk;
        hardAmpPass(i) = (pk <= cfg.artifact.peak_abs_uV);

        artifactPass(i) = hardAmpPass(i) && ~boundaryExcluded(i);

        if artifactPass(i)
            if doPrescreen
                segd = double(seg);
                [preScore(i), preDiag] = quickPrescreenScore(segd, cfg, pk, gradFilt);
                preAmp(i)  = preDiag.amplitude_score;
                preGrad(i) = preDiag.gradient_pass_ratio_fast;
                preKurt(i) = preDiag.kurtosis_pass_ratio_fast;
            else
                preScore(i) = 0.0;
            end
        end
    end

    validIdx = find(artifactPass & isfinite(preScore));
    row.nCand_artifactpass    = sum(artifactPass);
    row.nCand_prescreen_valid = numel(validIdx);

    if isempty(validIdx) && ~cfg.fallback.enable
        [segments, segInfo, meta, qc] = makeEmptyOutput(EEG, job, cfg, fs, nCh, nS, nCand, segSamp, ...
            candStart, candEnd, slopeRangeUsed, calinfo, ...
            boundaryLatSamples, boundaryLatSec, boundaryExcluded, boundaryMarginSamples);

        qc.peak_abs_uV               = peakAbs_uV;
        qc.hard_amplitude_pass       = hardAmpPass;
        qc.boundary_excluded         = boundaryExcluded;
        qc.artifact_pass             = artifactPass;
        qc.prescreen_score           = preScore;
        qc.prescreen_ampScore        = preAmp;
        qc.prescreen_gradPassRatio   = preGrad;
        qc.prescreen_kurtPassRatio   = preKurt;

        meta.status = 'no_clean_segment';
        saveSubjectMAT(job.outMat, segments, segInfo, meta, qc, cfg);

        row.status = 'no_clean_segment';
        row.nCand_routed_fullqc = 0;
        row.nPass_fullqc = 0;
        row.pass_ratio_total = 0;
        row.pass_ratio_routed = NaN;
        row.nSaved = 0;
        row.runtime_sec = toc(t0);

        logMsg(DQ, wid, sprintf('[%s] DONE   no candidate passed hard gates -> %s', job.group, job.outMat));
        return;
    elseif isempty(validIdx) && cfg.fallback.enable
        logMsg(DQ, wid, sprintf('[%s] INFO   no candidate passed hard gates -> will use select-best fallback', job.group));
    end

    idxEval = selectCandidatesForFullQC(validIdx, preScore, cfg);

    evalMask = false(nCand, 1);
    evalMask(idxEval) = true;

    metrics = initFullQCMetrics(nCand);
    passFullQC = false(nCand, 1);

    [metrics, passFullQC] = evaluateFullQCForIndices(metrics, passFullQC, data, candStart, candEnd, idxEval, ...
        fs, cfg, slopeRangeUsed, gradFilt);

    passIdxClean = find(passFullQC);

    if cfg.prescreen.enable && cfg.prescreen.fallback_if_no_clean
        K = cfg.prescreen.topK;
        usedFiniteK = isfinite(K) && (K > 0);
        if usedFiniteK && isempty(passIdxClean)
            idxRest = setdiff(validIdx, idxEval);
            if ~isempty(idxRest)
                evalMask(idxRest) = true;
                [metrics, passFullQC] = evaluateFullQCForIndices(metrics, passFullQC, data, candStart, candEnd, idxRest, ...
                    fs, cfg, slopeRangeUsed, gradFilt);
                passIdxClean = find(passFullQC);
            end
        end
    end

    metrics.soft_score = computeSoftCompositeScoresFromMetrics(metrics, peakAbs_uV, cfg);

    if isfinite(cfg.selection.max_segments_to_save) && numel(passIdxClean) > cfg.selection.max_segments_to_save
        if strcmpi(cfg.selection.sort_saved_by, "score")
            [~, ord] = sort(metrics.composite_score(passIdxClean), 'descend');
            passIdxClean = passIdxClean(ord(1:cfg.selection.max_segments_to_save));
        else
            passIdxClean = passIdxClean(1:cfg.selection.max_segments_to_save);
        end
        passIdxClean = sort(passIdxClean);
    end

    nClean = numel(passIdxClean);
    row.nPass_fullqc = nClean;
    row.pass_ratio_total  = safeDiv(nClean, nCand);
    row.pass_ratio_routed = safeDiv(nClean, sum(evalMask));

    selectedIdx = passIdxClean;
    isFallbackUsed = false;
    fallbackReason = "";
    fallbackBestIdx = NaN;
    fallbackBestScore = NaN;

    if isempty(selectedIdx) && cfg.fallback.enable
        isFallbackUsed = true;
        fallbackReason = "no_clean_segment_fullqc";

        pool = (1:nCand).';
        if cfg.fallback.prefer_nonboundary && any(~boundaryExcluded)
            pool = find(~boundaryExcluded);
            pool = pool(:);
        end

        if ~cfg.fallback.allow_hardgate_fail
            pool = intersect(pool, find(artifactPass));
            pool = pool(:);
        end

        if isempty(pool)
            isFallbackUsed = false;
            fallbackReason = "";
        else
            needEval = pool(~evalMask(pool));
            if ~isempty(needEval)
                evalMask(needEval) = true;
                [metrics, passFullQC] = evaluateFullQCForIndices(metrics, passFullQC, data, candStart, candEnd, needEval, ...
                    fs, cfg, slopeRangeUsed, gradFilt);
                passFullQC = passFullQC & artifactPass;

                metrics.soft_score = computeSoftCompositeScoresFromMetrics(metrics, peakAbs_uV, cfg);
            end

            soft = metrics.soft_score;
            soft(~isfinite(soft)) = -Inf;

            if isfield(cfg.fallback, 'boundary_penalty') && cfg.fallback.boundary_penalty > 0
                soft(boundaryExcluded) = soft(boundaryExcluded) - cfg.fallback.boundary_penalty;
            end

            selMask = false(nCand, 1);
            selMask(pool) = true;
            soft(~selMask) = -Inf;

            if all(soft == -Inf)
                [~, ord] = min(peakAbs_uV(pool));
                fallbackBestIdx = pool(ord);
                fallbackBestScore = NaN;
            else
                [fallbackBestScore, fallbackBestIdx] = max(soft);

                ties = find(soft == fallbackBestScore);
                if numel(ties) > 1
                    [~, ord2] = sortrows([peakAbs_uV(ties), ties], [1 2]);
                    fallbackBestIdx = ties(ord2(1));
                end
            end

            selectedIdx = fallbackBestIdx;
            row.fallback_used = true;
            row.fallback_cand_index = fallbackBestIdx;
            row.fallback_soft_score = fallbackBestScore;
        end
    end

    row.nCand_routed_fullqc = sum(evalMask);

    nSaved = numel(selectedIdx);
    row.nSaved = nSaved;

    segments = zeros(nCh, segSamp, nSaved, cfg.io.save_precision);

    for k = 1:nSaved
        i = selectedIdx(k);
        ix = candStart(i):candEnd(i);
        seg = data(:, ix);

        if strcmpi(cfg.io.save_precision, 'single')
            segments(:, :, k) = single(seg);
        else
            segments(:, :, k) = double(seg);
        end
    end

    if nSaved > 0
        start_sample = candStart(selectedIdx).';
        end_sample   = candEnd(selectedIdx).';
        start_time_s = (start_sample - 1) / fs;
        end_time_s   = (end_sample - 1) / fs;

        is_clean_fullqc = passFullQC(selectedIdx);
        is_fallback = false(nSaved, 1);
        if isFallbackUsed
            is_fallback(:) = true;
        end

        fallback_soft_score = metrics.soft_score(selectedIdx);
        fallback_reason = strings(nSaved, 1);
        if isFallbackUsed
            fallback_reason(:) = string(fallbackReason);
        end

        segInfo = table( ...
            selectedIdx(:), ...
            start_sample(:), end_sample(:), ...
            start_time_s(:), end_time_s(:), ...
            peakAbs_uV(selectedIdx), ...
            metrics.amp_pass_ratio(selectedIdx), metrics.amp_ptp_peak_uV(selectedIdx), ...
            metrics.variance_within(selectedIdx), ...
            metrics.kurt_pass_ratio(selectedIdx), metrics.kurt_dev_max(selectedIdx), ...
            metrics.spec_pass_ratio(selectedIdx), metrics.spec_score(selectedIdx), metrics.spec_median_slope(selectedIdx), ...
            metrics.grad_pass_ratio(selectedIdx), ...
            metrics.composite_score(selectedIdx), ...
            fallback_soft_score(:), ...
            is_clean_fullqc(:), ...
            is_fallback(:), ...
            fallback_reason(:), ...
            'VariableNames', { ...
                'cand_index', ...
                'start_sample','end_sample', ...
                'start_time_sec','end_time_sec', ...
                'peak_abs_uV', ...
                'amp_pass_ratio','amp_ptp_peak_uV', ...
                'variance_within', ...
                'kurtosis_pass_ratio','kurtosis_dev_max', ...
                'spectral_pass_ratio','spectral_score','spectral_median_slope', ...
                'gradient_pass_ratio', ...
                'composite_score', ...
                'soft_score', ...
                'is_clean_fullqc', ...
                'is_fallback', ...
                'fallback_reason' ...
            } );
    else
        segInfo = table();
    end

    qc = struct();

    qc.data_units = cfg.signal.units;
    qc.data_units_statement = cfg.signal.units_statement;

    qc.spectral_slope_range_used = slopeRangeUsed;
    qc.spectral_calibration      = calinfo;

    qc.boundary_exclusion_enabled        = cfg.boundary.exclude;
    qc.boundary_exclusion_margin_sec     = cfg.boundary.exclude_margin_sec;
    qc.boundary_exclusion_margin_samples = boundaryMarginSamples;
    qc.boundary_latencies_sample         = boundaryLatSamples(:);
    qc.boundary_latencies_sec            = boundaryLatSec(:);

    qc.candidate_start_sample = candStart(:);
    qc.candidate_end_sample   = candEnd(:);

    qc.peak_abs_uV           = peakAbs_uV;
    qc.hard_amplitude_pass   = hardAmpPass;
    qc.boundary_excluded     = boundaryExcluded;
    qc.artifact_pass         = artifactPass;

    qc.prescreen_score           = preScore;
    qc.prescreen_ampScore        = preAmp;
    qc.prescreen_gradPassRatio   = preGrad;
    qc.prescreen_kurtPassRatio   = preKurt;

    qc.fullqc_evaluated = evalMask;
    qc.fullqc_pass      = passFullQC;

    qc.metrics = metrics;

    qc.pass_ratio_total  = row.pass_ratio_total;
    qc.pass_ratio_routed = row.pass_ratio_routed;

    qc.fallback = struct();
    qc.fallback.enabled = cfg.fallback.enable;
    qc.fallback.used = isFallbackUsed;
    qc.fallback.reason = char(fallbackReason);
    qc.fallback.selected_candidate = fallbackBestIdx;
    qc.fallback.selected_soft_score = fallbackBestScore;
    if nSaved > 0
        qc.fallback.selected_is_clean_fullqc = logical(passFullQC(selectedIdx(1)));
        qc.fallback.selected_hard_amp_pass   = logical(hardAmpPass(selectedIdx(1)));
        qc.fallback.selected_is_boundary     = logical(boundaryExcluded(selectedIdx(1)));
    else
        qc.fallback.selected_is_clean_fullqc = false;
        qc.fallback.selected_hard_amp_pass   = false;
        qc.fallback.selected_is_boundary     = false;
    end

    meta = struct();
    meta.status          = '';
    meta.group           = job.group;
    meta.input_dir       = job.inDir;
    meta.input_file      = job.inFile;
    meta.output_file     = job.outMat;
    meta.created_at      = char(datetime('now','Format','yyyy-MM-dd HH:mm:ss'));

    meta.srate_hz        = fs;
    meta.n_channels      = nCh;
    meta.n_samples       = nS;
    meta.recording_sec   = safeDiv(nS, fs);

    meta.data_units      = cfg.signal.units;
    meta.data_units_long = cfg.signal.units_long;
    meta.data_units_statement = cfg.signal.units_statement;

    meta.segment_sec     = cfg.segment.sec;
    meta.segment_samples = segSamp;
    meta.n_candidates    = nCand;
    meta.n_routed_fullqc = sum(evalMask);

    meta.n_clean_fullqc  = nClean;
    meta.n_selected_saved = nSaved;

    meta.hard_gate_peak_abs_uV = cfg.artifact.peak_abs_uV;

    meta.boundary_exclusion = struct();
    meta.boundary_exclusion.enabled = cfg.boundary.exclude;
    meta.boundary_exclusion.margin_sec = cfg.boundary.exclude_margin_sec;
    meta.boundary_exclusion.margin_samples = boundaryMarginSamples;
    meta.boundary_exclusion.n_boundary_events = numel(boundaryLatSamples);
    meta.boundary_exclusion.n_candidates_excluded = sum(boundaryExcluded);

    meta.qc_params = struct( ...
        'amplitude', cfg.qc.amplitude, ...
        'variance',  cfg.qc.variance, ...
        'kurtosis',  cfg.qc.kurtosis, ...
        'spectral',  cfg.qc.spectral, ...
        'gradient',  cfg.qc.gradient, ...
        'weights',   cfg.qc.weights, ...
        'prescreen', cfg.prescreen, ...
        'selection', cfg.selection, ...
        'boundary',  cfg.boundary, ...
        'fallback',  cfg.fallback);

    meta.chan_labels = tryGetChanLabels(EEG);

    meta.fallback = qc.fallback;

    if nClean > 0
        row.status = 'ok';
        meta.status = 'ok';
    elseif isFallbackUsed && nSaved > 0
        row.status = 'ok_fallback';
        meta.status = 'ok_fallback';
    else
        row.status = 'no_clean_segment';
        meta.status = 'no_clean_segment';
    end

    saveSubjectMAT(job.outMat, segments, segInfo, meta, qc, cfg);

    row.runtime_sec = toc(t0);

    logMsg(DQ, wid, sprintf(['[%s] DONE   %s | cand=%d | hardpass=%d | routed=%d | clean=%d | saved=%d | ' ...
                             'fallback=%d | slope=[%.2f,%.2f] | boundary_excl=%d | out=%s'], ...
        job.group, job.inFile, nCand, row.nCand_artifactpass, row.nCand_routed_fullqc, nClean, nSaved, ...
        isFallbackUsed, slopeRangeUsed(1), slopeRangeUsed(2), sum(boundaryExcluded), job.outMat));

catch ME
    if strcmp(ME.identifier,'Entropy:ExistingQC'), rethrow(ME); end
    row.status = 'failed';
    row.runtime_sec = toc(t0);
    row.error_message = ME.message;

    if ~isempty(ME.stack)
        row.error_where = sprintf('%s:%d', ME.stack(1).name, ME.stack(1).line);
    else
        row.error_where = '';
    end

    logMsg(DQ, wid, sprintf('[%s] FAILED %s | %s (%s)', job.group, job.inFile, row.error_message, row.error_where));
end

end

function row = initManifestRow(job, cfg)
row = struct();
row.group     = job.group;
row.infile    = job.inFile;
row.outfile   = job.outMat;

row.status    = '';

row.fs_hz        = NaN;
row.nCh          = NaN;
row.nSamp        = NaN;
row.duration_sec = NaN;

row.segment_sec  = cfg.segment.sec;
row.segment_samp = round(cfg.segment.sec * cfg.segment.srate_hz);

row.nCand_total           = NaN;
row.nCand_artifactpass    = NaN;
row.nCand_prescreen_valid = NaN;
row.nCand_routed_fullqc   = NaN;

row.nPass_fullqc      = NaN;
row.pass_ratio_total  = NaN;
row.pass_ratio_routed = NaN;

row.nSaved = NaN;
row.fallback_used = false;
row.fallback_cand_index = NaN;
row.fallback_soft_score = NaN;

row.slope_lo = NaN;
row.slope_hi = NaN;

row.runtime_sec   = NaN;
row.error_message = '';
row.error_where   = '';
end

function saveSubjectMAT(outMat, segments, segInfo, meta, qc, cfg)
assert(~isfile(outMat),'Entropy:ExistingQC','QC output appeared during extraction.');
if cfg.io.save_v73
    save(outMat, 'segments', 'segInfo', 'meta', 'qc', '-v7.3');
else
    save(outMat, 'segments', 'segInfo', 'meta', 'qc');
end
end

function [segments, segInfo, meta, qc] = makeEmptyOutput(EEG, job, cfg, fs, nCh, nS, nCand, segSamp, ...
    candStart, candEnd, slopeRangeUsed, calinfo, boundaryLatSamples, boundaryLatSec, boundaryExcluded, boundaryMarginSamples)

segments = zeros(nCh, segSamp, 0, cfg.io.save_precision);
segInfo  = table();

meta = struct();
meta.status          = '';
meta.group           = job.group;
meta.input_dir       = job.inDir;
meta.input_file      = job.inFile;
meta.output_file     = job.outMat;
meta.created_at      = char(datetime('now','Format','yyyy-MM-dd HH:mm:ss'));

meta.srate_hz        = fs;
meta.n_channels      = nCh;
meta.n_samples       = nS;
meta.recording_sec   = safeDiv(nS, fs);

meta.data_units      = cfg.signal.units;
meta.data_units_long = cfg.signal.units_long;
meta.data_units_statement = cfg.signal.units_statement;

meta.segment_sec     = cfg.segment.sec;
meta.segment_samples = segSamp;
meta.n_candidates    = nCand;
meta.n_routed_fullqc = 0;

meta.n_clean_fullqc = 0;
meta.n_selected_saved = 0;

meta.hard_gate_peak_abs_uV = cfg.artifact.peak_abs_uV;

meta.boundary_exclusion = struct();
meta.boundary_exclusion.enabled = cfg.boundary.exclude;
meta.boundary_exclusion.margin_sec = cfg.boundary.exclude_margin_sec;
meta.boundary_exclusion.margin_samples = boundaryMarginSamples;
meta.boundary_exclusion.n_boundary_events = numel(boundaryLatSamples);
meta.boundary_exclusion.n_candidates_excluded = sum(boundaryExcluded);

meta.qc_params = struct( ...
    'amplitude', cfg.qc.amplitude, ...
    'variance',  cfg.qc.variance, ...
    'kurtosis',  cfg.qc.kurtosis, ...
    'spectral',  cfg.qc.spectral, ...
    'gradient',  cfg.qc.gradient, ...
    'weights',   cfg.qc.weights, ...
    'prescreen', cfg.prescreen, ...
    'selection', cfg.selection, ...
    'boundary',  cfg.boundary, ...
    'fallback',  cfg.fallback);

meta.chan_labels = tryGetChanLabels(EEG);

qc = struct();

qc.data_units = cfg.signal.units;
qc.data_units_statement = cfg.signal.units_statement;

qc.spectral_slope_range_used = slopeRangeUsed;
qc.spectral_calibration      = calinfo;

qc.boundary_exclusion_enabled        = cfg.boundary.exclude;
qc.boundary_exclusion_margin_sec     = cfg.boundary.exclude_margin_sec;
qc.boundary_exclusion_margin_samples = boundaryMarginSamples;
qc.boundary_latencies_sample         = boundaryLatSamples(:);
qc.boundary_latencies_sec            = boundaryLatSec(:);

qc.candidate_start_sample = candStart(:);
qc.candidate_end_sample   = candEnd(:);

qc.peak_abs_uV         = [];
qc.hard_amplitude_pass = [];
qc.boundary_excluded   = boundaryExcluded(:);
qc.artifact_pass       = [];

qc.prescreen_score           = [];
qc.prescreen_ampScore        = [];
qc.prescreen_gradPassRatio   = [];
qc.prescreen_kurtPassRatio   = [];

qc.fullqc_evaluated = [];
qc.fullqc_pass      = [];

qc.metrics = initFullQCMetrics(0);

qc.pass_ratio_total  = NaN;
qc.pass_ratio_routed = NaN;

qc.fallback = struct('enabled', cfg.fallback.enable, 'used', false, 'reason', '', ...
                     'selected_candidate', NaN, 'selected_soft_score', NaN, ...
                     'selected_is_clean_fullqc', false, 'selected_hard_amp_pass', false, ...
                     'selected_is_boundary', false);

end

function validateEEG(EEG, cfg)
if ~isstruct(EEG) || ~isfield(EEG, 'data') || isempty(EEG.data)
    error('Invalid EEG: EEG.data missing/empty.');
end

if ~isfield(EEG, 'srate') || ~isscalar(EEG.srate) || ~isfinite(EEG.srate) || EEG.srate <= 0
    error('Invalid EEG: EEG.srate missing/invalid.');
end

if cfg.validation.require_continuous
    if ~isfield(EEG, 'trials') || EEG.trials ~= 1
        error('EEG must be continuous (EEG.trials == 1). Found trials=%d.', safeGetField(EEG, 'trials', NaN));
    end
end

fs = double(EEG.srate);
nCh = size(EEG.data, 1);

if cfg.validation.enforce_srate
    if fs ~= cfg.segment.srate_hz
        error('Sampling rate mismatch: EEG.srate=%g Hz, expected=%g Hz.', fs, cfg.segment.srate_hz);
    end
end

if cfg.validation.enforce_nchan
    if nCh ~= cfg.segment.nchan
        error('Channel count mismatch: nCh=%d, expected=%d.', nCh, cfg.segment.nchan);
    end
end

if isfield(EEG, 'nbchan') && ~isempty(EEG.nbchan)
    if EEG.nbchan ~= nCh
        error('EEG.nbchan inconsistent with size(EEG.data,1): nbchan=%d, nCh=%d.', EEG.nbchan, nCh);
    end
end
end

function ensureEEGLABInitialized(eeglab_root)
persistent isInit

if isempty(isInit) || ~isInit
    if ~isempty(eeglab_root)
        if exist(eeglab_root, 'dir')
            addpath(eeglab_root);
        else
            error('EEGLAB root not found: %s', eeglab_root);
        end
    end

    if exist('eeglab', 'file') ~= 2
        error('EEGLAB not found on MATLAB path. Set cfg.eeglab_root or add EEGLAB to path.');
    end

    if exist('pop_loadset','file')~=2, eeglab('nogui'); end
    isInit = true;
end
end

function logMsg(DQ, wid, msg)
ts = char(datetime('now','Format','HH:mm:ss'));
line = sprintf('%s [W%02d] %s', ts, wid, msg);

if ~isempty(DQ)
    try
        send(DQ, line);
    catch
    end
else
    fprintf('%s\n', line);
end
end

function gradFilt = designGradientFilter(fs, bandHz, eff_order)
nyq = fs / 2;

lo = max(0.1, min(bandHz(1), nyq * 0.9));
hi = min(bandHz(2), nyq * 0.9);

gradFilt = struct('enabled', false, 'b', [], 'a', [], 'bandHz', [lo hi], 'fs', fs);

if lo < hi
    Wn = [lo hi] / nyq;
    ord = max(1, floor(eff_order / 2));
    [b, a] = butter(ord, Wn, 'bandpass');
    gradFilt.enabled = true;
    gradFilt.b = b;
    gradFilt.a = a;
end
end

function [latSamples, latSec] = getBoundaryLatenciesEEGLAB(EEG, fs, nS)
latSamples = [];

try
    if isfield(EEG, 'event') && ~isempty(EEG.event)
        for i = 1:numel(EEG.event)
            if isBoundaryEventType(EEG.event(i).type)
                if isfield(EEG.event(i), 'latency') && ~isempty(EEG.event(i).latency)
                    lat = toDoubleScalar(EEG.event(i).latency);
                    assert(isfinite(lat),'Invalid boundary latency.');
                    latSamples(end+1, 1) = lat;
                else
                    error('Missing boundary latency.');
                end
            end
        end
    end
catch ME
    error('Unable to verify recording boundaries: %s', ME.message);
end

if isempty(latSamples)
    latSec = [];
    return;
end

latSamples = unique(latSamples(:));
latSamples = latSamples(latSamples >= 1 & latSamples <= nS);

latSec = (latSamples - 1) / fs;
end

function tf = isBoundaryEventType(eventType)
tf = false;

try
    if iscell(eventType) && isscalar(eventType)
        eventType = eventType{1};
    end

    if isnumeric(eventType)
        tf = any(eventType == -99);
        return;
    end

    if ischar(eventType) || isstring(eventType)
        s = lower(strtrim(string(eventType)));
        if contains(s, "boundary")
            tf = true;
            return;
        end
        v = str2double(s);
        if isfinite(v) && v == -99
            tf = true;
            return;
        end
    end
catch
    tf = false;
end
end

function mask = boundaryMaskFromLatencies(boundaryLatSamples, segSamp, nCand, marginSamples)
mask = false(nCand, 1);

if isempty(boundaryLatSamples) || nCand < 1
    return;
end

b = boundaryLatSamples(:);
b = b(isfinite(b));

if isempty(b)
    return;
end

m = max(0, round(marginSamples));

lo = b - m;
hi = b + m;

lo = max(1, lo);
hi = max(1, hi);

% A boundary at n+0.5 lies between samples n and n+1.
segLo = ceil(ceil(lo) / segSamp);
segHi = ceil(floor(hi) / segSamp);

keep = (segLo <= nCand) & (segHi >= 1) & (segLo <= segHi);
segLo = max(1, segLo(keep));
segHi = min(nCand, segHi(keep));

for i = 1:numel(segLo)
    mask(segLo(i):segHi(i)) = true;
end
end

function [score, preDiag] = quickPrescreenScore(seg, cfg, peakAbs_uV, gradFilt)
thr = cfg.artifact.peak_abs_uV;
ampScore = max(0, 1 - (peakAbs_uV / max(thr, eps)));

[~, gradRatio] = gradientQuality(seg, cfg, gradFilt, true);

k = kurtosisPearson(seg, 2);
kdev = abs(k - 3);
kurtRatio = mean(kdev < cfg.qc.kurtosis.max_dev_u);

w = cfg.prescreen.weights;
score = w.amplitude * ampScore + w.gradient * gradRatio + w.kurtosis * kurtRatio;

preDiag = struct();
preDiag.amplitude_score = ampScore;
preDiag.gradient_pass_ratio_fast = gradRatio;
preDiag.kurtosis_pass_ratio_fast = kurtRatio;
end

function idxEval = selectCandidatesForFullQC(validIdx, preScore, cfg)
if isempty(validIdx)
    idxEval = zeros(0, 1);
    return;
end

if ~cfg.prescreen.enable
    idxEval = validIdx(:);
    return;
end

K = cfg.prescreen.topK;

if ~isfinite(K) || K <= 0 || K >= numel(validIdx)
    idxEval = validIdx(:);
    return;
end

K = min(K, numel(validIdx));
[~, ord] = maxk(preScore(validIdx), K);
idxEval = validIdx(ord);
idxEval = idxEval(:);
end

function metrics = initFullQCMetrics(nCand)
metrics = struct();
metrics.amp_pass_ratio    = nan(nCand, 1);
metrics.amp_ptp_peak_uV   = nan(nCand, 1);
metrics.variance_within   = nan(nCand, 1);
metrics.kurt_pass_ratio   = nan(nCand, 1);
metrics.kurt_dev_max      = nan(nCand, 1);
metrics.spec_score        = nan(nCand, 1);
metrics.spec_pass_ratio   = nan(nCand, 1);
metrics.spec_median_slope = nan(nCand, 1);
metrics.grad_pass_ratio   = nan(nCand, 1);
metrics.composite_score   = nan(nCand, 1);

metrics.soft_score        = nan(nCand, 1);
end

function [metrics, passMask] = evaluateFullQCForIndices(metrics, passMask, data, candStart, candEnd, idxList, fs, cfg, slopeRangeUsed, gradFilt)
for jj = 1:numel(idxList)
    i = idxList(jj);
    ix = candStart(i):candEnd(i);

    segd = double(data(:, ix));
    q = assessSegmentQuality(segd, fs, cfg, slopeRangeUsed, gradFilt);

    metrics.amp_pass_ratio(i)    = q.amplitude_pass_ratio;
    metrics.amp_ptp_peak_uV(i)   = q.amplitude_ptp_peak_uV;
    metrics.variance_within(i)   = q.variance_within;
    metrics.kurt_pass_ratio(i)   = q.kurtosis_pass_ratio;
    metrics.kurt_dev_max(i)      = q.kurtosis_dev_max;
    metrics.spec_score(i)        = q.spectral_score;
    metrics.spec_pass_ratio(i)   = q.spectral_pass_ratio;
    metrics.spec_median_slope(i) = q.spectral_median_slope;
    metrics.grad_pass_ratio(i)   = q.gradient_pass_ratio;
    metrics.composite_score(i)   = q.composite_score;

    passMask(i) = q.is_clean;
end
end

function q = assessSegmentQuality(seg, fs, cfg, slopeRange, gradFilt)
q = struct();

win = max(1, round(cfg.qc.amplitude.ptp_win_sec * fs));

ptp = movmax(seg, win, 2) - movmin(seg, win, 2);
ptp_peak = max(ptp, [], 2);

ch_var = var(seg, 0, 2);
nonFlat = isfinite(ch_var) & (ch_var > 1e-6);

pass_ch_amp = nonFlat & (ptp_peak < cfg.qc.amplitude.ptp_threshold_uV);
amp_pass_ratio = mean(pass_ch_amp);

q.amplitude_pass_ratio  = amp_pass_ratio;
q.amplitude_ok          = (amp_pass_ratio >= cfg.qc.amplitude.pass_ratio);
q.amplitude_ptp_peak_uV = max(ptp_peak);

medv = median(ch_var);
madv = robustMAD(ch_var);
zv = abs((ch_var - medv) / max(madv, eps));

within = mean(nonFlat & (zv < cfg.qc.variance.robust_zthr));
q.variance_within = within;
q.variance_ok     = (within >= cfg.qc.variance.pass_ratio);

kurtv = kurtosisPearson(seg, 2);
kdev  = abs(kurtv - 3);
kpass = mean(nonFlat & (kdev < cfg.qc.kurtosis.max_dev_u));

q.kurtosis_pass_ratio = kpass;
q.kurtosis_dev_max    = max(kdev);
q.kurtosis_ok         = (kpass >= cfg.qc.kurtosis.pass_ratio);

[specScore, specPass, medianSlope] = assessSpectralQuality(seg, fs, cfg, slopeRange);
q.spectral_score        = specScore;
q.spectral_pass_ratio   = specPass;
q.spectral_median_slope = medianSlope;
q.spectral_ok           = (specPass >= cfg.qc.spectral.pass_ratio);

[gradOK, gradRatio] = gradientQuality(seg, cfg, gradFilt, false);
q.gradient_ok         = gradOK;
q.gradient_pass_ratio = gradRatio;

q.is_clean = q.amplitude_ok && q.variance_ok && q.kurtosis_ok && q.spectral_ok && q.gradient_ok;

if q.is_clean
    w = cfg.qc.weights;
    q.composite_score = w.amplitude * q.amplitude_pass_ratio + ...
                        w.variance  * q.variance_within + ...
                        w.kurtosis  * q.kurtosis_pass_ratio + ...
                        w.spectral  * q.spectral_score + ...
                        w.gradient  * q.gradient_pass_ratio;
else
    q.composite_score = 0;
end
end

function [spectral_score, pass_ratio, medianSlope] = assessSpectralQuality(seg, fs, cfg, slopeRange)
nCh = size(seg, 1);
scores = zeros(nCh, 1);
slopes = nan(nCh, 1);

lo = slopeRange(1);
hi = slopeRange(2);
mid = mean(slopeRange);
half = max((hi - lo) / 2, eps);

has_robustfit = (exist('robustfit', 'file') == 2);

L = size(seg, 2);
win_len = min(L, max(4, round(cfg.qc.spectral.welch_win_sec * fs)));
win = hamming(win_len);
nover = floor(cfg.qc.spectral.welch_ovlp_frac * win_len);
nfft = chooseNFFT(win_len, fs, cfg.qc.spectral.nfft_cap);

[pxx, f] = pwelch(seg.', win, nover, nfft, fs);

f_lo = max(cfg.qc.spectral.freq_fit_hz(1), 1);
f_hi = min(cfg.qc.spectral.freq_fit_hz(2), fs/2 - 0.5);

mask = (f >= f_lo) & (f <= f_hi);
if nnz(mask) < 5
    spectral_score = 0.0;
    pass_ratio = 0.0;
    medianSlope = NaN;
    return;
end

lf = log10(f(mask));
lp = log10(max(pxx(mask, :), realmin('double')));

try
    lfq = linspace(lf(1), lf(end), cfg.qc.spectral.n_logfreq).';
    lpq = interp1(lf, lp, lfq, 'pchip');
catch
    npt = min(32, numel(lf));
    lfq = linspace(lf(1), lf(end), npt).';
    lpq = interp1(lf, lp, lfq, 'linear', 'extrap');
end

if cfg.qc.spectral.exclude_alpha
    alpha_lo = cfg.qc.spectral.alpha_band_hz(1);
    alpha_hi = cfg.qc.spectral.alpha_band_hz(2);
    fgrid = 10.^lfq;
    keep = ~(fgrid >= alpha_lo & fgrid <= alpha_hi);
    if nnz(keep) >= 5
        lfq = lfq(keep);
        lpq = lpq(keep, :);
    end
end

for ic = 1:nCh
    slope = estimateRobustSlopeLogLog(lfq(:), lpq(:, ic), has_robustfit);
    slopes(ic) = slope;

    if ~isfinite(slope)
        scores(ic) = 0.0;
    else
        d = abs(slope - mid);
        scores(ic) = max(0, 1 - d / half);
    end
end

medianSlope = median(slopes(isfinite(slopes)));

pass_mask = scores > cfg.qc.spectral.score_softthr;
pass_ratio = mean(pass_mask);

if any(pass_mask)
    spectral_score = mean(scores(pass_mask));
else
    spectral_score = 0.0;
end
end

function slope = estimateRobustSlopeLogLog(lf, lp, has_robustfit)
valid = isfinite(lf) & isfinite(lp);
x = lf(valid);
y = lp(valid);

if numel(x) < 5
    slope = NaN;
    return;
end

medx = median(x);
medy = median(y);
madx = robustMAD(x);
mady = robustMAD(y);

xz = (x - medx) / max(madx, eps);
yz = (y - medy) / max(mady, eps);

if has_robustfit
    state = warning('error','stats:statrobustfit:IterationLimit');
    restore = onCleanup(@() warning(state));
    try
        b = robustfit(xz, yz, 'huber', 1.345, 'on');
        slope = b(2) * (mady / max(madx, eps));
        if isfinite(slope), return; end
    catch
    end
    try
        b = robustfit(xz, yz, 'bisquare', 4.685, 'on');
        slope = b(2) * (mady / max(madx, eps));
        if isfinite(slope), return; end
    catch
    end
end

try
    slope = theilSenSlope(x, y);
    if isfinite(slope), return; end
catch
end

try
    qlo = percentileVec(x, 20);
    qhi = percentileVec(x, 80);
    keep = (x >= qlo) & (x <= qhi);
    if nnz(keep) >= 2
        p = polyfit(x(keep), y(keep), 1);
    else
        p = polyfit(x, y, 1);
    end
    slope = p(1);
catch
    slope = NaN;
end
end

function m = theilSenSlope(x, y)
x = x(:); y = y(:);
n = numel(x);

if n < 3
    m = NaN;
    return;
end

S = zeros(n*(n-1)/2, 1);
idx = 0;

for i = 1:n-1
    dx = x(i+1:n) - x(i);
    dy = y(i+1:n) - y(i);
    valid = (dx ~= 0);
    ns = nnz(valid);
    if ns > 0
        S(idx+1:idx+ns) = dy(valid) ./ dx(valid);
        idx = idx + ns;
    end
end

if idx == 0
    m = NaN;
else
    m = median(S(1:idx));
end
end

function [ok, pass_ratio] = gradientQuality(seg, cfg, gradFilt, fastMode)
X = seg;

if ~fastMode && cfg.qc.gradient.use_bandlimit && gradFilt.enabled
    X = bandlimitForGradient(X, gradFilt);
end

G = diff(X, 1, 2);
medG = median(G, 2);
madG = robustMADRows(G);

Gz = abs(G - medG) ./ max(madG, eps);

zq = percentileRows(Gz, cfg.qc.gradient.quantile);
pass_ch = (zq < cfg.qc.gradient.zthr);

pass_ratio = mean(pass_ch);
ok = (pass_ratio >= cfg.qc.gradient.pass_ratio);
end

function Xf = bandlimitForGradient(X, gradFilt)
if ~gradFilt.enabled
    Xf = X;
    return;
end
Xf = filtfilt(gradFilt.b, gradFilt.a, X.').';
end

function [slopeRange, calinfo] = calibrateSpectralSlopeRangeFromRecording(data, fs, cfg)
defaultRange = cfg.qc.spectral.slope_range_default;

X = double(data);
[nCh, nS] = size(X);

win_len = max(1, round(cfg.qc.spectral.auto_win_sec * fs));
if nS < win_len
    slopeRange = defaultRange;
    calinfo = struct('fallback', true, 'reason', 'recording shorter than calibration window', ...
                     'median', NaN, 'mad', NaN, 'n', 0, 'q10', NaN, 'q90', NaN);
    return;
end

nwin_target = cfg.qc.spectral.auto_num_windows;
starts = round(linspace(1, nS - win_len + 1, max(1, nwin_target)));
starts = unique(starts);
nwin = numel(starts);

has_robustfit = (exist('robustfit', 'file') == 2);
slopes = nan(nCh, nwin);

welch_win_samp = max(4, round(cfg.qc.spectral.welch_win_sec * fs));
win_w = min(win_len, welch_win_samp);
win = hamming(win_w);
nover = floor(cfg.qc.spectral.welch_ovlp_frac * win_w);
nfft = chooseNFFT(win_w, fs, cfg.qc.spectral.nfft_cap);

f_lo = max(cfg.qc.spectral.freq_fit_hz(1), 1);
f_hi = min(cfg.qc.spectral.freq_fit_hz(2), fs/2 - 0.5);

for iw = 1:nwin
    seg = X(:, starts(iw):(starts(iw)+win_len-1));

    [pxx, f] = pwelch(seg.', win, nover, nfft, fs);

    mask = (f >= f_lo) & (f <= f_hi);
    if nnz(mask) < 5
        continue;
    end

    lf = log10(f(mask));
    lp = log10(max(pxx(mask, :), realmin('double')));

    try
        lfq = linspace(lf(1), lf(end), cfg.qc.spectral.n_logfreq).';
        lpq = interp1(lf, lp, lfq, 'pchip');
    catch
        npt = min(32, numel(lf));
        lfq = linspace(lf(1), lf(end), npt).';
        lpq = interp1(lf, lp, lfq, 'linear', 'extrap');
    end

    if cfg.qc.spectral.exclude_alpha
        alpha_lo = cfg.qc.spectral.alpha_band_hz(1);
        alpha_hi = cfg.qc.spectral.alpha_band_hz(2);
        fgrid = 10.^lfq;
        keep = ~(fgrid >= alpha_lo & fgrid <= alpha_hi);
        if nnz(keep) >= 5
            lfq = lfq(keep);
            lpq = lpq(keep, :);
        end
    end

    for ic = 1:nCh
        slopes(ic, iw) = estimateRobustSlopeLogLog(lfq(:), lpq(:, ic), has_robustfit);
    end
end

v = slopes(:);
v = v(isfinite(v));

if numel(v) < 10
    slopeRange = defaultRange;
    calinfo = struct('fallback', true, 'reason', 'insufficient slope samples', ...
                     'median', NaN, 'mad', NaN, 'n', numel(v), 'q10', NaN, 'q90', NaN);
    return;
end

med = median(v);
mad = robustMAD(v);
q10 = percentileVec(v, 10);
q90 = percentileVec(v, 90);

half = max(cfg.qc.spectral.auto_half_range_min, mad);

lo = med - half;
hi = med + half;

clamp = cfg.qc.spectral.auto_clamp;
lo = max(clamp(1), lo);
hi = min(clamp(2), hi);

if ~(lo < hi)
    slopeRange = defaultRange;
    calinfo = struct('fallback', true, 'reason', 'collapsed range after clamping', ...
                     'median', med, 'mad', mad, 'n', numel(v), 'q10', q10, 'q90', q90);
    return;
end

slopeRange = [lo hi];
calinfo = struct('fallback', false, 'reason', '', ...
                 'median', med, 'mad', mad, 'n', numel(v), 'q10', q10, 'q90', q90);
end

function nfft = chooseNFFT(win_len, fs, cap)
nfft_from_win = 2^nextpow2(win_len);
nfft_from_bin = 2^nextpow2(max(1, round(2*fs)));
nfft = max(nfft_from_win, nfft_from_bin);
nfft = min(nfft, cap);
end

function k = kurtosisPearson(X, dim)
mu = mean(X, dim);
xc = X - mu;
m2 = mean(xc.^2, dim);
m4 = mean(xc.^4, dim);
k = m4 ./ max(m2.^2, eps);
end

function s = robustMAD(x)
x = x(:);
m = median(x);
s = median(abs(x - m)) / 0.6745;
s = max(s, eps);
end

function s = robustMADRows(X)
m = median(X, 2);
s = median(abs(X - m), 2) / 0.6745;
s = max(s, eps);
end

function q = percentileRows(X, p)
p = max(0, min(100, p));
n = size(X, 2);

if n == 1
    q = X(:, 1);
    return;
end

if exist('prctile', 'file') == 2
    try
        q = prctile(X, p, 2);
        return;
    catch
    end
end

pos = (p/100) * (n - 1) + 1;
lo = floor(pos);
hi = ceil(pos);
w  = pos - lo;

lo = max(1, min(n, lo));
hi = max(1, min(n, hi));

if lo == hi
    k_small = lo;
    k_large = n - lo + 1;

    if k_small <= k_large
        V = mink(X, k_small, 2);
        q = V(:, end);
    else
        V = maxk(X, k_large, 2);
        q = V(:, end);
    end
    return;
end

k_small = hi;
k_large = n - lo + 1;

if k_small <= k_large
    V = mink(X, k_small, 2);
    x_lo = V(:, lo);
    x_hi = V(:, hi);
else
    V = maxk(X, k_large, 2);
    idx_lo = n - lo + 1;
    idx_hi = n - hi + 1;
    x_lo = V(:, idx_lo);
    x_hi = V(:, idx_hi);
end

q = (1 - w) .* x_lo + w .* x_hi;
end

function q = percentileVec(x, p)
x = x(:);
x = x(isfinite(x));
if isempty(x)
    q = NaN;
    return;
end

p = max(0, min(100, p));
xs = sort(x, 'ascend');
n = numel(xs);

if n == 1
    q = xs(1);
    return;
end

pos = (p/100) * (n - 1) + 1;
lo = floor(pos);
hi = ceil(pos);
w  = pos - lo;

lo = max(1, min(n, lo));
hi = max(1, min(n, hi));

q = (1 - w) * xs(lo) + w * xs(hi);
end

function labels = tryGetChanLabels(EEG)
labels = {};
try
    if isfield(EEG, 'chanlocs') && ~isempty(EEG.chanlocs)
        labels = arrayfun(@(c) c.labels, EEG.chanlocs, 'UniformOutput', false);
    end
catch
    labels = {};
end
end

function ensureDir(p)
if ~exist(p, 'dir')
    mkdir(p);
end
end

function y = safeDiv(a, b)
if isempty(a) || isempty(b) || ~isfinite(a) || ~isfinite(b) || b == 0
    y = NaN;
else
    y = a / b;
end
end

function v = safeGetField(S, fieldName, defaultVal)
try
    if isstruct(S) && isfield(S, fieldName)
        v = S.(fieldName);
    else
        v = defaultVal;
    end
catch
    v = defaultVal;
end
end

function out = mergeStructRecursive(base, override)
out = base;

if ~isstruct(override)
    out = override;
    return;
end

fn = fieldnames(override);
for i = 1:numel(fn)
    f = fn{i};
    if isfield(out, f) && isstruct(out.(f)) && isstruct(override.(f)) && isscalar(out.(f)) && isscalar(override.(f))
        out.(f) = mergeStructRecursive(out.(f), override.(f));
    else
        out.(f) = override.(f);
    end
end
end

function x = toDoubleScalar(v)
x = NaN;
try
    if iscell(v) && isscalar(v)
        v = v{1};
    end
    if isnumeric(v)
        if isscalar(v)
            x = double(v);
        else
            x = double(v(1));
        end
        return;
    end
    if ischar(v) || isstring(v)
        x = str2double(string(v));
        return;
    end
catch
    x = NaN;
end
end

% Continuous soft quality score used exclusively when no candidate passes all hard QC gates.
function soft = computeSoftCompositeScoresFromMetrics(metrics, peakAbs_uV, cfg)

n = numel(metrics.amp_pass_ratio);
soft = nan(n, 1);

w = cfg.qc.weights;

for i = 1:n
    if ~isfinite(metrics.amp_pass_ratio(i)) || ~isfinite(metrics.amp_ptp_peak_uV(i)) || ...
       ~isfinite(metrics.variance_within(i)) || ...
       ~isfinite(metrics.kurt_pass_ratio(i)) || ~isfinite(metrics.kurt_dev_max(i)) || ...
       ~isfinite(metrics.spec_score(i)) || ~isfinite(metrics.spec_pass_ratio(i)) || ...
       ~isfinite(metrics.grad_pass_ratio(i))
        continue;
    end

    amp_ratio = clamp01(metrics.amp_pass_ratio(i) / max(cfg.qc.amplitude.pass_ratio, eps));
    amp_peak  = clamp01(1 - metrics.amp_ptp_peak_uV(i) / max(cfg.qc.amplitude.ptp_threshold_uV, eps));
    ampSoft   = 0.5 * amp_ratio + 0.5 * amp_peak;

    varSoft   = clamp01(metrics.variance_within(i) / max(cfg.qc.variance.pass_ratio, eps));

    kurt_ratio = clamp01(metrics.kurt_pass_ratio(i) / max(cfg.qc.kurtosis.pass_ratio, eps));
    kurt_dev   = clamp01(1 - metrics.kurt_dev_max(i) / max(cfg.qc.kurtosis.max_dev_u, eps));
    kurtSoft   = 0.5 * kurt_ratio + 0.5 * kurt_dev;

    spec_score = clamp01(metrics.spec_score(i));
    spec_ratio = clamp01(metrics.spec_pass_ratio(i) / max(cfg.qc.spectral.pass_ratio, eps));
    specSoft   = 0.5 * spec_score + 0.5 * spec_ratio;

    gradSoft   = clamp01(metrics.grad_pass_ratio(i) / max(cfg.qc.gradient.pass_ratio, eps));

    s = w.amplitude * ampSoft + ...
        w.variance  * varSoft + ...
        w.kurtosis  * kurtSoft + ...
        w.spectral  * specSoft + ...
        w.gradient  * gradSoft;

    if isfield(cfg, 'fallback') && isfield(cfg.fallback, 'peak_abs_weight') && cfg.fallback.peak_abs_weight > 0
        if i <= numel(peakAbs_uV) && isfinite(peakAbs_uV(i))
            pkThr = max(cfg.artifact.peak_abs_uV, eps);
            pkScore = 1 / (1 + (peakAbs_uV(i) / pkThr));
            a = clamp01(cfg.fallback.peak_abs_weight);
            s = (1-a) * s + a * pkScore;
        end
    end

    soft(i) = clamp01(s);
end

end

function y = clamp01(x)
y = min(1, max(0, x));
end
