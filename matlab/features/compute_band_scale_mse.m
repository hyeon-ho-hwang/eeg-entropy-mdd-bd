% compute_band_scale_mse.m
% Batch computation of regional multiscale sample entropy (m = 2, r = 0.15 SD,
% scale factors 1-70) and 24 band-scale entropy features (6 scalp regions x 4
% frequency-mapped scale bands) from 30-s resting-state EEG segments (fs = 1000 Hz).

function compute_band_scale_mse(toleranceScope, useParallel)
% The original segment SD defines the reference tolerance. Use 'scale' for
% a sensitivity analysis with the SD of each coarse-grained time series.
if nargin<1, toleranceScope = 'segment'; end
if nargin<2, useParallel = false; end
toleranceScope = validatestring(toleranceScope,{'segment','scale'});
validateattributes(useParallel,{'logical'},{'scalar'});

inputDirs = {
    fullfile('data', 'clean30s_segments_qc', 'DiagnosedBD')
    fullfile('data', 'clean30s_segments_qc', 'ConvertedBD')
    fullfile('data', 'clean30s_segments_qc', 'MDD')
};

outSubFolderName = 'MSE_band_entropy';
verbose = true;

m = 2;
tau = 1;
r = 0.15;
maxSF = 70;
scaleFactors = 1:maxSF;

bands = struct();
bands.gamma = 7:12;
bands.beta  = 13:29;
bands.alpha = 30:40;
bands.theta = 41:70;
bandOrder = {'gamma','beta','alpha','theta'};

clusters = struct();
clusters.right_frontal  = [5, 11, 12, 13];
clusters.left_frontal   = [4, 9, 8, 7];
clusters.right_parietal = [47, 48, 49, 55, 56];
clusters.left_parietal  = [45, 44, 43, 53, 52];
clusters.right_central  = [20, 21, 22, 29, 30, 31, 38, 39, 40];
clusters.left_central   = [18, 17, 16, 27, 26, 25, 36, 35, 34];

regionOrder = {'right_frontal','left_frontal','right_parietal','left_parietal','right_central','left_central'};

band_entropy_labels = cell(1, numel(regionOrder)*numel(bandOrder));
k = 1;
for iReg = 1:numel(regionOrder)
    for iB = 1:numel(bandOrder)
        band_entropy_labels{k} = sprintf('%s_%s', regionOrder{iReg}, bandOrder{iB});
        k = k + 1;
    end
end
nFeatures = numel(band_entropy_labels);

errorLog = {};

allClusterCh = unique([ ...
    clusters.right_frontal, clusters.left_frontal, ...
    clusters.right_parietal, clusters.left_parietal, ...
    clusters.right_central, clusters.left_central], 'stable');

nAllCh = numel(allClusterCh);

chRowMap = zeros(62,1);
chRowMap(allClusterCh) = 1:nAllCh;

clusterRows = struct();
for iReg = 1:numel(regionOrder)
    regName = regionOrder{iReg};
    clusterRows.(regName) = chRowMap(clusters.(regName));
end

if useParallel && isempty(gcp('nocreate'))
    parpool('local');
end
processed = 0;
skipped = 0;

for iDir = 1:numel(inputDirs)
    inDir = inputDirs{iDir};
    if ~isfolder(inDir)
        warning('[SKIP] Folder not found: %s', inDir);
        errorLog(end+1,:) = {inDir, '', 'Input folder not found'};
        continue;
    end

    outDir = fullfile(inDir, outSubFolderName);
    if ~exist(outDir,'dir')
        mkdir(outDir);
    end

    fileList = dir(fullfile(inDir, '*_seg30s_cleanQC.mat'));
    if verbose
        fprintf('\n============================================================\n');
        fprintf('[DIR] %s\n', inDir);
        fprintf('  #Files: %d\n', numel(fileList));
        fprintf('  Output: %s\n', outDir);
        fprintf('============================================================\n');
    end

    for iF = 1:numel(fileList)
        inFile = fullfile(inDir, fileList(iF).name);
        [~, baseName, ext] = fileparts(fileList(iF).name);
        outFile = fullfile(outDir, [baseName '_MSE' ext]);

        qcSha256 = entropy_qc_source(inFile);
        if isfile(outFile)
            savedSettings = load(outFile,'toleranceScope');
            assert(isfield(savedSettings,'toleranceScope') && strcmp(savedSettings.toleranceScope,toleranceScope), ...
                'Archive prior MSE outputs before changing the tolerance definition.');
            skipped = skipped+1;
            if verbose
                fprintf('[SKIP] Verified prior output: %s\n', outFile);
            end
            continue;
        end

        try
            if verbose
                fprintf('\n[FILE %d/%d] %s\n', iF, numel(fileList), fileList(iF).name);
            end

            [segments,chanNames] = validated_entropy_segments(inFile);
            nSeg = size(segments,3);
            all_segments_band_entropy = NaN(nSeg, nFeatures);

            for iSeg = 1:nSeg
                if verbose
                    fprintf('  Segment %d/%d\n', iSeg, nSeg);
                end

                segDataSub = double(segments(allClusterCh,:,iSeg));
                mseAllCh = nan(nAllCh,maxSF);
                if useParallel
                    parfor ii=1:nAllCh
                        mseAllCh(ii,:) = channelMSE(segDataSub(ii,:),scaleFactors,m,tau,r,toleranceScope);
                    end
                else
                    for ii=1:nAllCh
                        mseAllCh(ii,:) = channelMSE(segDataSub(ii,:),scaleFactors,m,tau,r,toleranceScope);
                    end
                end
                if any(~isfinite(mseAllCh),'all')
                    error('Undefined sample entropy for at least one channel and scale.');
                end

                regionMSE = NaN(numel(regionOrder), maxSF);
                for iReg = 1:numel(regionOrder)
                    regName = regionOrder{iReg};
                    rows = clusterRows.(regName);
                    regionMSE(iReg, :) = mean(mseAllCh(rows, :), 1);
                end

                feat = NaN(1, nFeatures);
                col = 1;
                for iReg = 1:numel(regionOrder)
                    mseVec = regionMSE(iReg, :);

                    feat(col) = mean(mseVec(bands.gamma), 2); col = col + 1;
                    feat(col) = mean(mseVec(bands.beta ), 2); col = col + 1;
                    feat(col) = mean(mseVec(bands.alpha), 2); col = col + 1;
                    feat(col) = mean(mseVec(bands.theta), 2); col = col + 1;
                end

                all_segments_band_entropy(iSeg, :) = feat;
            end

            medianVals = median(all_segments_band_entropy, 1);

            median_band_entropy = struct('label', band_entropy_labels(:), ...
                                         'value', num2cell(medianVals(:)));
            median_band_entropy = median_band_entropy.';

            assert(isequal(qcSha256,entropy_qc_source(inFile)) && ~isfile(outFile), ...
                'Entropy:SourceChanged','QC input or MSE output changed during computation.');
            save(outFile, 'qcSha256', ...
                'median_band_entropy', ...
                'all_segments_band_entropy', ...
                'band_entropy_labels', ...
                'regionOrder', 'bandOrder', 'bands', ...
                'm', 'tau', 'r', 'scaleFactors', ...
                'allClusterCh','chanNames','toleranceScope');
            processed = processed+1;

            if verbose
                fprintf('[SAVE] %s\n', outFile);
            end

        catch ME
            if startsWith(ME.identifier,'Entropy:'), rethrow(ME); end
            warning('[ERROR] %s -> %s', fileList(iF).name, ME.message);
            errorLog(end+1,:) = {inDir, fileList(iF).name, ME.message};
            continue;
        end
    end
end

if ~isempty(errorLog)
    warning('Entropy:Batch','%d input folders or recordings could not be processed.',size(errorLog,1));
end
assert(processed+skipped>0,'No valid MSE output was generated or found.');
fprintf('MSE processing completed. Saved %d, previously computed %d.\n',processed,skipped);
end

function values = channelMSE(x,scales,m,tau,r,scope)
    sd = std(x);
    assert(isfinite(sd) && sd>0, 'A constant channel has undefined standardized entropy.');
    x = (x-mean(x))/sd;
    values = nan(1,numel(scales));
    for sf = scales
        cg = coarsegraining_fast(x,sf);
        tolerance = r;
        if strcmp(scope,'scale'), tolerance = r*std(cg); end
        values(sf) = sampen_fast(cg,m,tau,tolerance);
    end
end

function output = coarsegraining_fast(input, factor)
    x = input(:);
    n = length(x);
    blk = floor(n / factor);
    if blk <= 0
        output = [];
        return;
    end
    x = x(1:blk*factor);
    output = mean(reshape(x, factor, blk), 1).';
end

% Exact Sample Entropy (Richman & Moorman, 2000) accelerated via Chebyshev spatial binning.
function entr = sampen_fast(ts, m, tau, r)

    ts = ts(:);
    if isempty(ts) || any(~isfinite(ts))
        entr = NaN; return;
    end
    if r <= 0 || ~isfinite(r)
        entr = NaN; return;
    end

    N = length(ts);
    M = N - m*tau;
    if M <= 1
        entr = NaN; return;
    end

    if max(ts) - min(ts) == 0
        entr = 0; return;
    end

    idx0 = (1:M)';

    Y_m = zeros(M, m);
    for k = 1:m
        Y_m(:,k) = ts(idx0 + (k-1)*tau);
    end

    Y_a = zeros(M, m+1);
    for k = 1:(m+1)
        Y_a(:,k) = ts(idx0 + (k-1)*tau);
    end

    B = countPairsChebyshev_binned(Y_m, r);
    if B == 0
        entr = NaN; return;
    end

    A = countPairsChebyshev_binned(Y_a, r);
    if A == 0
        entr = Inf; return;
    end

    entr = -log(A / B);
end

function countPairs = countPairsChebyshev_binned(Y, r)

    [N, D] = size(Y);
    if N < 2
        countPairs = 0; return;
    end

    bw = r * (1 + 1e-12);
    minY = min(Y, [], 1);
    bin = floor((Y - minY) / bw);
    maxBin = max(bin, [], 1);
    nBins = maxBin + 1;

    key = bin2key(bin, nBins);
    [uKey, ~, g] = unique(key);
    nGroups = numel(uKey);

    members = accumarray(g, (1:N)', [nGroups,1], @(x){x});
    firstIdx = accumarray(g, (1:N)', [nGroups,1], @(x) x(1));
    groupBin = bin(firstIdx, :);

    maxKey = prod(double(nBins));
    useMapVec = (maxKey <= 2e7);
    if useMapVec
        mapVec = zeros(maxKey, 1, 'uint32');
        mapVec(double(uKey)) = uint32(1:nGroups);
    else
        map = containers.Map('KeyType','uint64','ValueType','uint32');
        for ii = 1:nGroups
            map(uKey(ii)) = uint32(ii);
        end
    end

    offsets = neighbor_offsets(D);
    countPairs = 0;

    for i = 1:nGroups
        idxA = members{i};
        b0 = groupBin(i, :);

        neigh = b0 + offsets;
        valid = all(neigh >= 0, 2) & all(neigh < nBins, 2);
        neigh = neigh(valid, :);

        neighKey = bin2key(neigh, nBins);

        if useMapVec
            neighGroup = mapVec(double(neighKey));
        else
            neighGroup = zeros(size(neighKey), 'uint32');
            for kk = 1:numel(neighKey)
                if isKey(map, neighKey(kk))
                    neighGroup(kk) = map(neighKey(kk));
                end
            end
        end

        neighGroup = unique(double(neighGroup(neighGroup > 0)));

        for j = neighGroup(:)'
            if j < i
                continue;
            elseif j == i
                countPairs = countPairs + countWithin(Y, idxA, r);
            else
                idxB = members{j};
                countPairs = countPairs + countBetween(Y, idxA, idxB, r);
            end
        end
    end
end

function key = bin2key(bin, nBins)
    [~, D] = size(bin);
    key = uint64(bin(:,1));
    mult = uint64(1);
    for d = 2:D
        mult = mult * uint64(nBins(d-1));
        key = key + mult * uint64(bin(:,d));
    end
    key = key + 1;
end

function offsets = neighbor_offsets(D)
    persistent off2 off3
    if D == 2 && ~isempty(off2)
        offsets = off2; return;
    elseif D == 3 && ~isempty(off3)
        offsets = off3; return;
    end

    grids = cell(1,D);
    [grids{:}] = ndgrid(-1:1);
    offsets = zeros(numel(grids{1}), D);
    for d = 1:D
        offsets(:,d) = grids{d}(:);
    end

    if D == 2
        off2 = offsets;
    elseif D == 3
        off3 = offsets;
    end
end

function c = countWithin(Y, idx, r)
    n = numel(idx);
    if n < 2
        c = 0; return;
    end

    Ya = Y(idx, :);
    D = size(Ya, 2);

    if n <= 2000
        mask = true(n, n);
        for d = 1:D
            mask = mask & (abs(Ya(:,d) - Ya(:,d)') <= r);
        end
        c = (nnz(mask) - n) / 2;
    else
        c = 0;
        for ii = 1:n-1
            diffs = max(abs(Ya(ii+1:end,:) - Ya(ii,:)), [], 2);
            c = c + sum(diffs <= r);
        end
    end
end

function c = countBetween(Y, idxA, idxB, r)
    nA = numel(idxA);
    nB = numel(idxB);
    if nA == 0 || nB == 0
        c = 0; return;
    end

    Ya = Y(idxA, :);
    Yb = Y(idxB, :);
    D = size(Ya, 2);

    maxPairsMatrix = 1e6;
    if nA * nB <= maxPairsMatrix
        mask = true(nA, nB);
        for d = 1:D
            mask = mask & (abs(Ya(:,d) - Yb(:,d)') <= r);
            if ~any(mask(:))
                break;
            end
        end
        c = nnz(mask);
    else
        c = 0;
        if nA <= nB
            chunkSize = max(1, floor(maxPairsMatrix / nA));
            for s = 1:chunkSize:nB
                e = min(nB, s + chunkSize - 1);
                mask = true(nA, e-s+1);
                for d = 1:D
                    mask = mask & (abs(Ya(:,d) - Yb(s:e,d)') <= r);
                    if ~any(mask(:))
                        break;
                    end
                end
                c = c + nnz(mask);
            end
        else
            chunkSize = max(1, floor(maxPairsMatrix / nB));
            for s = 1:chunkSize:nA
                e = min(nA, s + chunkSize - 1);
                mask = true(e-s+1, nB);
                for d = 1:D
                    mask = mask & (abs(Ya(s:e,d) - Yb(:,d)') <= r);
                    if ~any(mask(:))
                        break;
                    end
                end
                c = c + nnz(mask);
            end
        end
    end
end
