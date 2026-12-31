function preprocess_resting_eeg_no_filter()
% Process eyes-open recordings acquired at 1000 Hz with acquisition filters in place.
% Requires EEGLAB, loadcurry, clean_rawdata (clean_asr), ICLabel and Wavelet Toolbox.
groups = {'MDD','ConvertedBD','DiagnosedBD'};
locations = fullfile('resources','channel_locations_62ch.ced');
assert(isfile(locations),'Provide the verified 62-channel location file.');
old = rng(20260212,'twister');
restore = onCleanup(@() rng(old));
count = 0;
for g = 1:numel(groups)
    source = fullfile('data','raw_eeg',groups{g});
    target = fullfile('data','preprocessed',groups{g});
    files = dir(fullfile(source,'*.cdt'));
    if isempty(files), continue; end
    if ~isfolder(target), mkdir(target); end
    for i = 1:numel(files)
        [~,name] = fileparts(files(i).name);
        assert(~isfile(fullfile(target,[name '.set'])) && ~isfile(fullfile(target,[name '.fdt'])), ...
            'Archive previous output before preprocessing.');
        EEG = loadcurry(fullfile(source,files(i).name), ...
            'KeepTriggerChannel','True','CurryLocations','False');
        assert(EEG.srate==1000 && ismatrix(EEG.data) && EEG.trials==1, ...
            'Expected a continuous 1000 Hz recording.');
        labels = upper(strtrim(string({EEG.chanlocs.labels})));
        auxiliary = ismember(labels,["M1","M2"]) | ...
            startsWith(labels,["HEO","VEO","EO","EK","ECG","EMG","TR"]);
        if any(auxiliary), EEG = pop_select(EEG,'nochannel',find(auxiliary)); end
        assert(EEG.nbchan==62 && all(isfinite(EEG.data),'all'),'Expected 62 finite EEG channels.');
        EEG = pop_chanedit(EEG,'load',{locations,'filetype','autodetect'});
        assert(isequal(upper(strtrim(string({EEG.chanlocs.labels}))),labels(~auxiliary)), ...
            'Location file channel order does not match the recording.');

        EEG.data = double(EEG.data);
        EEG.data = EEG.data - mean(EEG.data,2);
        n = size(EEG.data,2);
        EEG = clean_asr(EEG,20,0.5);
        assert(isequal(size(EEG.data),[62 n]), 'ASR must preserve recording length and channel count.');
        artifacts = wdenoise(EEG.data.',10,'Wavelet','bior4.4','DenoisingMethod','Bayes', ...
            'ThresholdRule','Soft','NoiseEstimate','LevelDependent');
        EEG.data = EEG.data - artifacts.';
        r = rank(double(EEG.data));
        assert(r>1, 'Insufficient rank for ICA.');
        options = {'icatype','runica','extended',1,'rndreset','off','interrupt','off'};
        if r < EEG.nbchan, options = [options,{'pca',r}]; end
        EEG = pop_runica(EEG,options{:});
        EEG = pop_iclabel(EEG,'default');
        prob = EEG.etc.ic_classification.ICLabel.classifications;
        assert(size(prob,2)==7 && all(isfinite(prob),'all'),'Invalid ICLabel probabilities.');
        flagged = find(prob(:,2)>.50 | any(prob(:,3:7)>.90,2));
        % When the cap binds, prioritize the largest non-brain class probability.
        [~,order] = sort(max(prob(flagged,2:7),[],2),'descend');
        nRemove = min(numel(flagged),floor(.20*size(prob,1)));
        if nRemove>0, EEG = pop_subcomp(EEG,flagged(order(1:nRemove)),0); end
        EEG = pop_reref(EEG,[]);
        assert(all(isfinite(EEG.data),'all'),'Nonfinite preprocessed samples.');
        pop_saveset(EEG,'filename',[name '.set'],'filepath',target);
        count = count+1;
        fprintf('Completed recording %d with %d components removed.\n',count,nRemove);
    end
end
assert(count>0, 'No .cdt recordings found under data/raw_eeg/{MDD,ConvertedBD,DiagnosedBD}.');
end
