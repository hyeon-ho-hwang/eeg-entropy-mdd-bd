function qcSha256 = entropy_qc_source(qcFile)
% Bind both feature families to the entire QC MAT file, including segment order.
qcFile = char(qcFile);
[folder,stem] = fileparts(qcFile);
qcSha256 = fileDigest(qcFile);
outputs = {fullfile(folder,'MSE_band_entropy',[stem '_MSE.mat']), ...
           fullfile(folder,[stem '_CSE.mat'])};
for i = 1:numel(outputs)
    if ~isfile(outputs{i}), continue; end
    variables = who('-file',outputs{i});
    assert(ismember('qcSha256',variables),'Entropy:MissingSource', ...
        'Feature output lacks a QC digest. Archive both outputs and recompute them.');
    saved = load(outputs{i},'qcSha256');
    assert(isequal(saved.qcSha256,qcSha256),'Entropy:SourceMismatch', ...
        'Feature output belongs to a different QC file. Archive both outputs and recompute them.');
end
end

function hash = fileDigest(path)
assert(usejava('jvm'),'Entropy:NoJVM','SHA-256 verification requires the MATLAB JVM.');
file = fopen(path,'rb');
assert(file>=0,'Entropy:UnreadableSource','Cannot open the QC file for verification.');
closeFile = onCleanup(@() fclose(file));
md = java.security.MessageDigest.getInstance('SHA-256');
assert(fseek(file,0,'eof')==0,'Entropy:UnreadableSource','Cannot determine QC file size.');
remaining = ftell(file);
assert(remaining>0 && fseek(file,0,'bof')==0,'Entropy:UnreadableSource','Empty or unreadable QC file.');
while remaining>0
    count = min(1048576,remaining);
    bytes = fread(file,count,'*int8');
    assert(numel(bytes)==count,'Entropy:UnreadableSource','Incomplete QC read.');
    md.update(bytes);
    remaining = remaining-count;
end
assert(isempty(fread(file,1,'*int8')),'Entropy:SourceChanged','QC file grew during verification.');
hash = lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]));
end
