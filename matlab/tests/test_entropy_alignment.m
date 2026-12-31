function test_entropy_alignment()
% Detect wrong participant, group, BDI or median in the segment workbook.
origin=pwd; restoreFolder=onCleanup(@() cd(origin));
scratch=tempname; mkdir(scratch); cd(scratch);
root=fullfile('data','features'); mkdir(root);
names=["MSE_" + (1:24),"CSE_"+ (1:21)];
ID="Synthetic"+(1:9)'; Group=repelem((0:2)',3); BDI=(1:9)';
X=reshape((1:(9*45))/100,9,45);
A=[table(ID,Group,BDI),array2table(X,'VariableNames',cellstr(names))];
H=table("MSE_1","DiagBD-MDD",0.01,'VariableNames',{'Variable','Contrast','p_holm_withinVar'});
writetable(H,fullfile(root,'Posthoc_WildPermANCOVA_Global.xlsx'));
writetable(A(end:-1:1,:),fullfile(root,'subject_features.xlsx'));
file=fullfile(root,'segment_features.xlsx');
S=A(repelem(1:height(A),2),:);
S{1:2:end,names}=X-.02; S{2:2:end,names}=X+.02;
writetable(S,file);
ok=segment_sensitivity();
assert(height(ok)==90 && all(ok.N==9));
assert(all(abs(ok.MeanCVPercent(ok.Segments==2))<1e-10));
disp('Valid reordered workbook passed.');
for variant=["ID","Group","BDI","median","case","missing","feature"]
    altered=S;
    switch variant
        case "ID", altered.ID(1:2)="Unregistered";
        case "Group", altered.Group(1:2)=2;
        case "BDI", altered.BDI(1)=10;
        case "median", altered.MSE_1(1:2)=.5;
        case "case", altered.ID(1)=upper(altered.ID(1));
        case "missing", altered=altered(3:end,:);
        case "feature", altered=renamevars(altered,'MSE_1','MSE_replaced');
    end
    writetable(altered,file,'WriteMode','overwritesheet');
    try
        segment_sensitivity();
    catch ME
        if ~strcmp(ME.identifier,'Entropy:SegmentAlignment')
            rethrow(ME)
        end
        fprintf('Rejected %s\n',variant);
        continue
    end
    error('Entropy:TestFailure','Unexpectedly accepted %s mismatch',variant);
end
end
