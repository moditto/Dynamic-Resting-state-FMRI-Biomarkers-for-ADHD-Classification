function buildFilteredInputFolders(finalSubjectsCSV, sourceFunRaw, sourceT1Raw, destDir)
% BUILDFILTEREDINPUTFOLDERS  Copies only the subjects listed in
% final_subjects_table.csv (the 678 that passed diagnosis/QC/imaging
% filtering) from your full FunRaw/T1Raw trees into a clean destDir/FunRaw
% and destDir/T1Raw, so DPARSFA only preprocesses subjects that will
% actually be used -- not the 99 already excluded.
%
% finalSubjectsCSV: path to final_subjects_table.csv from buildFinalCohort
% sourceFunRaw / sourceT1Raw: your existing full FunRaw/T1Raw folders
%                              (e.g. from reorganizeBIDSforDPARSF)
% destDir: where to create the filtered FunRaw/T1Raw (needs enough free
%          space for ~678 subjects -- check your external drive first)

    subjects = readtable(finalSubjectsCSV);
    ids = subjects.subject_id;

    funDest = fullfile(destDir, 'FunRaw');
    t1Dest = fullfile(destDir, 'T1Raw');
    if ~exist(funDest, 'dir'), mkdir(funDest); end
    if ~exist(t1Dest, 'dir'), mkdir(t1Dest); end

    nCopied = 0;
    nMissing = 0;
    missingLog = {};

    for i = 1:numel(ids)
        sid = ids{i};

        srcFun = fullfile(sourceFunRaw, sid);
        srcT1 = fullfile(sourceT1Raw, sid);
        okFun = exist(srcFun, 'dir');
        okT1 = exist(srcT1, 'dir');

        if okFun
            copyfile(srcFun, fullfile(funDest, sid));
        else
            missingLog(end+1, :) = {sid, 'FunRaw folder not found'}; %#ok<AGROW>
            nMissing = nMissing + 1;
            continue
        end
        if okT1
            copyfile(srcT1, fullfile(t1Dest, sid));
        else
            missingLog(end+1, :) = {sid, 'T1Raw folder not found'}; %#ok<AGROW>
            nMissing = nMissing + 1;
            continue
        end
        nCopied = nCopied + 1;

        if mod(i, 50) == 0
            fprintf('Copied %d / %d...\n', i, numel(ids));
        end
    end

    fprintf('\nDone. %d subjects copied cleanly, %d had a problem.\n', nCopied, nMissing);
    fprintf('Filtered FunRaw: %s\nFiltered T1Raw:  %s\n', funDest, t1Dest);

    if ~isempty(missingLog)
        missingT = cell2table(missingLog, 'VariableNames', {'subject_id','issue'});
        writetable(missingT, fullfile(destDir, 'copy_issues_log.csv'));
        fprintf('\n%d subjects had issues -- see copy_issues_log.csv. This should NOT\n', nMissing);
        fprintf('happen if final_subjects_table.csv came from buildFinalCohort using this\n');
        fprintf('same FunRaw/T1Raw -- investigate before proceeding if this is non-zero.\n');
    end
end
