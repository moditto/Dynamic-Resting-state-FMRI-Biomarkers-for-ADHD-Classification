function R = process_subject(sid, srcDir, workingDir, atlasPath, ST, outDir)
% PROCESS_SUBJECT  Corrected preprocessing and ROI extraction for one participant.
%
% sid        participant folder name, e.g. 'NeuroIMAGE_sub-2574674'
% srcDir     folder holding FunRaw/<sid> and T1Raw/<sid> (uncompressed .nii), e.g.
%            'D:\ADHD200_input'
% workingDir empty DPARSF working folder, e.g. 'D:\ADHD200_proc\work'
% atlasPath  rWholeBrain230.nii (230 regions on the 3-mm DPARSF grid)
% ST         table from slice_timing
% outDir     where per-participant outputs are kept, e.g. 'D:\ADHD200_proc\subjects'
%
% Steps: copy raw images -> move origins to the brain centre (recenter_origin) ->
% DPARSF with cohort-specific slice timing, with and without GSR, no filtering ->
% extract 230-region series from both outputs -> quality check (regions without
% signal) -> if any region lacks signal after DARTEL, retry once with EPI-template
% normalisation and keep the run with fewer empty regions -> save, clean up.
% Never throws: errors are returned in R.status / R.message.

    t0 = tic;
    R = struct('subject', sid, 'cohort', '', 'status', 'FAILED', 'message', '', ...
        'normMode', '', 'emptyROIs_noGSR', NaN, 'emptyROIs_GSR', NaN, ...
        'nVolumes', NaN, 'TR', NaN, 'shiftT1_mm', NaN, 'shiftFun_mm', NaN, 'minutes', NaN);
    try
        spm('defaults', 'fmri'); spm_get_defaults('cmdline', true);
        cohort = regexprep(sid, '_sub-.*$', '');
        R.cohort = cohort;
        row = find(strcmp(ST.cohort, cohort));
        if isempty(row), error('no slice timing for cohort %s', cohort); end

        keepDir = fullfile(outDir, sid);
        if ~exist(keepDir, 'dir'), mkdir(keepDir); end

        best = []; lastErr = '';
        for mode = {'seg', 'epi'}
            m = mode{1};
            % each attempt gets its own DPARSF working folder, so a file left open by a
            % failed attempt can never block the next one (or another MATLAB worker)
            wdm = fullfile(workingDir, [sid '_' m]);
            if exist(wdm, 'dir'), try, rmdir(wdm, 's'); catch, end, end
            if exist(wdm, 'dir')                          % locked leftover: use a fresh folder
                wdm = [wdm '_' datestr(now, 'yyyymmddHHMMSS')];
            end
            mkdir(wdm);
            try
                res = runOnce(sid, cohort, srcDir, wdm, atlasPath, ST(row, :), m, keepDir);
            catch ME2
                where = '';
                if ~isempty(ME2.stack), where = sprintf(' [%s line %d]', ME2.stack(1).name, ME2.stack(1).line); end
                msg = sprintf('%s: %s%s', m, regexprep(ME2.message, '[\r\n]+', ' '), where);
                if isempty(lastErr), lastErr = msg; else, lastErr = [lastErr ' || ' msg]; end
                fid = fopen(fullfile(keepDir, ['error_' m '.txt']), 'w');
                if fid > 0, fprintf(fid, '%s\n', getReport(ME2, 'extended', 'hyperlinks', 'off')); fclose(fid); end
                try, rmdir(wdm, 's'); catch, end          % free disk space; the error report is kept
                continue
            end
            try, rmdir(wdm, 's'); catch, end
            junk = [dir(fullfile(keepDir, 'ROICorrelation*')); dir(fullfile(keepDir, 'ROISignals_*.txt'))];
            for j = 1:numel(junk), try, delete(fullfile(junk(j).folder, junk(j).name)); catch, end, end
            if isempty(best) || res.emptyROIs_noGSR < best.emptyROIs_noGSR
                best = res;
                promote(keepDir, m);                 % keep this run's files as the final ones
            end
            if res.emptyROIs_noGSR == 0, break, end  % complete coverage; no retry needed
        end
        if isempty(best), error('%s', lastErr); end
        R.message = lastErr;
        fn = fieldnames(best);
        for f = 1:numel(fn), R.(fn{f}) = best.(fn{f}); end
        R.status = 'ok';
        if best.emptyROIs_noGSR > 0, R.status = 'ok_incomplete_coverage'; end
    catch ME
        R.message = regexprep(ME.message, '[\r\n]+', ' | ');
    end
    R.minutes = toc(t0) / 60;
end


function res = runOnce(sid, cohort, srcDir, wd, atlasPath, st, mode, keepDir)
    stageDirs = dir(fullfile(wd, 'FunImg*')); stageDirs = [stageDirs; dir(fullfile(wd, 'T1Img*')); ...
        dir(fullfile(wd, 'Masks')); dir(fullfile(wd, 'RealignParameter'))];
    for k = 1:numel(stageDirs)                       % clear this participant's leftovers
        p = fullfile(wd, stageDirs(k).name, sid);
        if exist(p, 'dir'), try, rmdir(p, 's'); catch, end, end
    end
    funDst = fullfile(wd, 'FunImg', sid); t1Dst = fullfile(wd, 'T1Img', sid);
    mkdir(funDst); mkdir(t1Dst);
    funFile = copyNifti(fullfile(srcDir, 'FunRaw', sid), funDst, 'functional');
    t1File = copyNifti(fullfile(srcDir, 'T1Raw', sid), t1Dst, 'T1');
    V = spm_vol(funFile);
    nSl = V(1).dim(3);
    if nSl ~= st.nSlices
        % a scan with a different slice count than the cohort's sidecar: keep the
        % cohort's acquisition scheme (sequential / interleaved odd- or even-first)
        % and rebuild the order for this slice count
        o = st.order{1};
        if isequal(o(:)', 1:numel(o)), newOrder = 1:nSl;
        elseif (o(1) == 2 || (o(1) == 1 && o(2) == 3))
            % interleaved; every cohort follows the Siemens parity rule (odd slice
            % count -> odd slices first, even count -> even slices first)
            if mod(nSl, 2) == 1, newOrder = [1:2:nSl, 2:2:nSl]; else, newOrder = [2:2:nSl, 1:2:nSl]; end
        else, error('%s has %d slices; cohort %s expects %d (unknown scheme)', sid, nSl, cohort, st.nSlices);
        end
        st.order = {newOrder}; st.nSlices = nSl; st.refSlice = newOrder(ceil(nSl / 2));
        fid = fopen(fullfile(keepDir, 'slice_timing_note.txt'), 'w');
        fprintf(fid, '%d slices (cohort %d); order %s; ref %d\n', nSl, numel(o), mat2str(newOrder), st.refSlice); fclose(fid);
        fprintf('  %s: %d slices (cohort %d); using the cohort scheme rebuilt for %d slices\n', ...
            sid, nSl, numel(o), nSl);
    end
    hdr = niftiinfo(funFile);
    TR = double(hdr.PixelDimensions(4)); if TR > 100, TR = TR / 1000; end

    res.shiftFun_mm = recenter_origin(funFile);
    res.shiftT1_mm = recenter_origin(t1File);

    Cfg = build_dparsf_cfg(wd, st.order{1}, st.refSlice, st.nSlices, mode);
    Cfg.SubjectID = {sid};
    Cfg.TR = TR;
    DPARSFA_run(Cfg);

    tplDir = fullfile(fileparts(fileparts(which('DPARSFA_run'))), 'Templates');
    readMask = @(f) reshape(spm_read_vols(spm_vol(fullfile(tplDir, f))) > 0.5, [], 1);

    if strcmp(mode, 'seg')
        % DPARSF stopped after realignment, coregistration and segmentation. Apply the
        % unified-segmentation deformation to the realigned series, then regress the
        % nuisance model at ROI level. Because ROI averaging is linear, this equals
        % voxel-wise regression followed by averaging (what DPARSF does), with the same
        % model: constant + linear trend, 6 realignment parameters, mean WM and CSF
        % signals from DPABI's MNI-space masks (as DPARSF's 'SPM' masks after
        % normalisation); the GSR variant adds the mean brain-mask signal.
        yDef = dir(fullfile(wd, 'T1ImgNewSegment', sid, 'y_*.nii'));
        if isempty(yDef), error('no y_ deformation from segmentation for %s', sid); end
        yDef = fullfile(yDef(1).folder, yDef(1).name);
        src = dir(fullfile(wd, 'FunImgAR', sid, '*.nii'));
        if isempty(src), error('realigned series not found for %s', sid); end
        dst = fullfile(wd, 'FunImgNormSeg', sid);
        if ~exist(dst, 'dir'), mkdir(dst); end
        copyfile(fullfile(src(1).folder, src(1).name), dst);
        normaliseWrite(fullfile(dst, src(1).name), yDef);
        delete(fullfile(dst, src(1).name));
        img = fullfile(dst, ['w' src(1).name]);
        checkGrid(atlasPath, img);

        y_ExtractROISignal(img, {atlasPath}, fullfile(keepDir, [mode '_raw']), '', 1);
        s = load(fullfile(keepDir, ['ROISignals_' mode '_raw.mat']));
        raw = double(s.ROISignals);
        nT = size(raw, 1);

        Y = spm_read_vols(spm_vol(img)); Y = reshape(Y, [], size(Y, 4));
        wm = mean(Y(readMask('WhiteMask_09_61x73x61.img'), :), 1, 'omitnan')';
        csf = mean(Y(readMask('CsfMask_07_61x73x61.img'), :), 1, 'omitnan')';
        gs = mean(Y(readMask('BrainMask_05_61x73x61.img'), :), 1, 'omitnan')';
        clear Y
        rpf = dir(fullfile(wd, 'RealignParameter', sid, 'rp_*.txt'));
        rp = load(fullfile(rpf(1).folder, rpf(1).name));
        if size(rp, 1) ~= nT, error('rp has %d rows, series has %d volumes', size(rp, 1), nT); end
        t = (1:nT)'; t = (t - mean(t)) / std(t);
        N = [ones(nT, 1), t, rp, wm, csf];
        ts = raw - N * (N \ raw);
        NG = [N, gs];
        tsG = raw - NG * (NG \ raw);
        res.emptyROIs_noGSR = sum(std(raw, 0, 1) == 0 | any(~isfinite(raw), 1));
        res.emptyROIs_GSR = res.emptyROIs_noGSR;
        GlobalSignal = gs; Nuisance = N; %#ok<NASGU>
        ROISignals = ts;  save(fullfile(keepDir, ['ROISignals_' mode '_noGSR.mat']), 'ROISignals', 'Nuisance');
        ROISignals = tsG; save(fullfile(keepDir, ['ROISignals_' mode '_GSR.mat']), 'ROISignals', 'Nuisance', 'GlobalSignal');
    else
        % 'epi': DPARSF normalised and regressed (no global signal). The GSR variant
        % regresses the brain-mask mean of the residual data from the residuals
        % (Frisch-Waugh-Lovell: identical to joint regression with the global signal).
        D = dir(fullfile(wd, 'FunImg*')); D = D([D.isdir]);
        names = {D.name};
        ok = ~cellfun(@isempty, regexp(names, '^FunImgAR.*C.*W$|^FunImgAR.*W.*C$', 'once'));
        names = names(ok);
        hasSub = cellfun(@(n) ~isempty(dir(fullfile(wd, n, sid, '*.nii'))), names);
        names = names(hasSub);
        if isempty(names), error('DPARSF nuisance-regressed output not found for %s', sid); end
        [~, i1] = max(cellfun(@numel, names));
        nii = dir(fullfile(wd, names{i1}, sid, '*.nii'));
        img = fullfile(nii(1).folder, nii(1).name);
        checkGrid(atlasPath, img);

        y_ExtractROISignal(img, {atlasPath}, fullfile(keepDir, [mode '_noGSR']), '', 1);
        s = load(fullfile(keepDir, ['ROISignals_' mode '_noGSR.mat']));
        ts = double(s.ROISignals);
        Y = spm_read_vols(spm_vol(img)); Y = reshape(Y, [], size(Y, 4));
        gs = mean(Y(readMask('BrainMask_05_61x73x61.img'), :), 1, 'omitnan')';
        clear Y
        X = [ones(numel(gs), 1), gs];
        tsG = ts - X * (X \ ts);
        ROISignals = tsG; GlobalSignal = gs; %#ok<NASGU>
        save(fullfile(keepDir, ['ROISignals_' mode '_GSR.mat']), 'ROISignals', 'GlobalSignal');
        res.emptyROIs_noGSR = sum(std(ts, 0, 1) == 0 | any(~isfinite(ts), 1));
        res.emptyROIs_GSR = sum(std(tsG, 0, 1) < 1e-12 | any(~isfinite(tsG), 1));
    end
    res.nVolumes = size(ts, 1);
    rp = dir(fullfile(wd, 'RealignParameter', sid, 'rp_*.txt'));
    if ~isempty(rp)
        copyfile(fullfile(rp(1).folder, rp(1).name), fullfile(keepDir, ['rp_' mode '.txt']));
    end
    res.normMode = mode;
    res.TR = TR;

    for k = 1:numel(stageDirs)                       % clean intermediates for this participant
        p = fullfile(wd, stageDirs(k).name, sid);
        if exist(p, 'dir'), try, rmdir(p, 's'); catch, end, end
    end
    D = dir(fullfile(wd, 'FunImg*'));
    for k = 1:numel(D)
        p = fullfile(wd, D(k).name, sid);
        if exist(p, 'dir'), try, rmdir(p, 's'); catch, end, end
    end
    p = fullfile(wd, 'T1ImgNewSegment', sid); if exist(p, 'dir'), try, rmdir(p, 's'); catch, end, end
    p = fullfile(wd, 'T1ImgCoreg', sid); if exist(p, 'dir'), try, rmdir(p, 's'); catch, end, end
end


function checkGrid(atlasPath, img)
    A = spm_vol(atlasPath); W = spm_vol(img);
    if any(A(1).dim ~= W(1).dim) || max(abs(A(1).mat(:) - W(1).mat(:))) > 1e-2
        error('normalised grid does not match atlas grid');
    end
    M = spm_vol(fullfile(fileparts(fileparts(which('DPARSFA_run'))), 'Templates', 'BrainMask_05_61x73x61.img'));
    if any(M.dim ~= W(1).dim), error('DPABI mask grid does not match'); end
end


function normaliseWrite(img, yDef)
% Apply the unified-segmentation forward deformation; 3-mm grid identical to DPARSF's.
    V = spm_vol(img);
    job.subj.def = {yDef};
    job.subj.resample = arrayfun(@(k) sprintf('%s,%d', img, k), 1:numel(V), 'UniformOutput', false)';
    job.woptions.bb = [-90 -126 -72; 90 90 108];
    job.woptions.vox = [3 3 3];
    job.woptions.interp = 4;
    job.woptions.prefix = 'w';
    matlabbatch{1}.spm.spatial.normalise.write = job;
    spm_jobman('run', matlabbatch);
end


function promote(keepDir, mode)
% Copy the chosen run's files to their final names.
    for v = {'noGSR', 'GSR'}
        src = fullfile(keepDir, ['ROISignals_' mode '_' v{1} '.mat']);
        if isfile(src), copyfile(src, fullfile(keepDir, ['ROISignals_' v{1} '.mat'])); end
    end
    rp = fullfile(keepDir, ['rp_' mode '.txt']);
    if isfile(rp), copyfile(rp, fullfile(keepDir, 'rp.txt')); end
    fid = fopen(fullfile(keepDir, 'chosen_normalisation.txt'), 'w'); fprintf(fid, '%s\n', mode); fclose(fid);
end


function out = copyNifti(srcFolder, dstFolder, what)
% Copy the participant's run-1 image (.nii or .nii.gz) into dstFolder as .nii.
    f = [dir(fullfile(srcFolder, '*.nii')); dir(fullfile(srcFolder, '*.nii.gz'))];
    if isempty(f), error('no %s image (.nii or .nii.gz) in %s', what, srcFolder); end
    pick = find(contains({f.name}, 'run-1'), 1); if isempty(pick), pick = 1; end
    src = fullfile(f(pick).folder, f(pick).name);
    if endsWith(src, '.gz')
        g = gunzip(src, dstFolder); out = g{1};
    else
        copyfile(src, dstFolder); out = fullfile(dstFolder, f(pick).name);
    end
end
