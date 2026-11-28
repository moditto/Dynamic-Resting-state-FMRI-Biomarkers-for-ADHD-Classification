function export_roi_signals(rootDir, cohortCSV)
% EXPORT_ROI_SIGNALS  Collect the per-participant outputs into one file for the Python analysis.
%
%   export_roi_signals('D:\ADHD200_proc', 'D:\ADHD200_repo\data\participants.csv')
%
% Writes rootDir\export\roi_signals.mat with, for every processed participant:
%   subject_id, roi_noGSR{i}, roi_GSR{i}  (volumes x 230, unfiltered, single)
%   rp{i} (volumes x 6 realignment parameters), TR(i), normMode{i}
% and rootDir\export\participants_export.csv (phenotype + processing log).
% Reads every preprocessing_log*.csv (pilot and parallel workers). The .mat file is about 300 MB.

    outDir = fullfile(rootDir, 'export'); if ~exist(outDir, 'dir'), mkdir(outDir); end
    L = table();
    for lf = dir(fullfile(rootDir, 'preprocessing_log*.csv'))'                 % pilot log + one per worker
        T = readtable(fullfile(lf.folder, lf.name), 'Delimiter', ',', 'TextType', 'char');
        if isempty(T), continue, end
        T.normMode = cellstr(string(T.normMode)); T.message = cellstr(string(T.message));
        T.mtime = repmat(lf.datenum, height(T), 1);
        L = [L; T]; %#ok<AGROW>
    end
    L = sortrows(L, 'mtime'); L.mtime = [];
    [~, last] = unique(L.subject, 'last'); L = L(sort(last), :);     % latest attempt per participant
    L = L(startsWith(L.status, 'ok'), :);
    C = readtable(cohortCSV, 'Delimiter', ',', 'TextType', 'char');
    n = height(L);
    roi_noGSR = cell(n, 1); roi_GSR = cell(n, 1); rp = cell(n, 1);
    keep = true(n, 1);
    for i = 1:n
        d = fullfile(rootDir, 'subjects', L.subject{i});
        try
            a = load(fullfile(d, 'ROISignals_noGSR.mat')); b = load(fullfile(d, 'ROISignals_GSR.mat'));
            roi_noGSR{i} = single(a.ROISignals); roi_GSR{i} = single(b.ROISignals);
            rp{i} = single(load(fullfile(d, 'rp.txt')));
        catch ME
            fprintf('  skipped %s: %s\n', L.subject{i}, ME.message); keep(i) = false;
        end
    end
    L = L(keep, :); roi_noGSR = roi_noGSR(keep); roi_GSR = roi_GSR(keep); rp = rp(keep);
    subject_id = L.subject; TR = L.TR; normMode = L.normMode; %#ok<NASGU>
    save(fullfile(outDir, 'roi_signals.mat'), 'subject_id', 'roi_noGSR', 'roi_GSR', 'rp', 'TR', 'normMode', '-v7');
    P = innerjoin(L, C, 'LeftKeys', 'subject', 'RightKeys', 'subject_id');
    writetable(P, fullfile(outDir, 'participants_export.csv'));
    fprintf('Exported %d participants to %s\n', height(L), outDir);
    disp(groupcounts(P, {'cohort', 'normMode'}));
end
