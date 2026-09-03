function computeMotionAndFinalizeCohort(essentialOutputsDir, finalSubjectsCSV, trainLogPath, testLogPath, outputCSV)
% COMPUTEMOTIONANDFINALIZECOHORT  Computes head motion metrics from
% DPARSF's realignment parameter files (rp_*.txt) for every subject that
% successfully completed preprocessing, applies the >3mm translation /
% >3deg rotation exclusion threshold, and produces the final QC'd cohort
% list -- merging with age/sex/site/split info from final_subjects_table.csv.
%
% Motion metrics computed per subject:
%   - max_translation_mm: max absolute translation (X/Y/Z) across all
%     timepoints, relative to the reference volume (SPM's rp_*.txt
%     convention -- columns 1-3, in mm)
%   - max_rotation_deg: max absolute rotation (pitch/roll/yaw), converted
%     from SPM's native radians (columns 4-6) to degrees
%   - mean_fd: mean framewise displacement (Power et al., 2012 formula:
%     sum of absolute frame-to-frame differences in the 6 realignment
%     parameters, with rotation converted to mm via a 50mm head-radius
%     arc-length approximation) -- needed for StatsToolkit.motionConfoundTest
%     (reviewer comment #13)
%
% EXCLUSION RULE (document this exact wording in your Methods):
%   Subjects with max_translation_mm > 3 OR max_rotation_deg > 3 at any
%   timepoint were excluded. Subjects missing an rp_*.txt file (data
%   integrity issue) are also conservatively excluded.
%
% Inputs:
%   essentialOutputsDir - e.g. 'E:\ADHD200_DPARSF_Final\EssentialOutputs'
%   finalSubjectsCSV    - master cohort table (subject_id, site,
%                          diagnosis, split, age, sex, mean_fd placeholder)
%   trainLogPath        - preprocessing_log_train.csv
%   testLogPath         - preprocessing_log_test.csv
%   outputCSV           - where to save the final, motion-QC'd cohort
%
% Usage:
%   computeMotionAndFinalizeCohort( ...
%       'E:\ADHD200_DPARSF_Final\EssentialOutputs', ...
%       'H:\ADHD200_DPARSF_Input\final_subjects_table.csv', ...
%       'E:\ADHD200_DPARSF_Final\preprocessing_logs\preprocessing_log_train.csv', ...
%       'E:\ADHD200_DPARSF_Final\preprocessing_logs\preprocessing_log_test.csv', ...
%       'E:\ADHD200_DPARSF_Final\final_cohort_postmotion.csv')

    HEAD_RADIUS_MM = 50;              % standard assumption, Power et al. 2012
    TRANSLATION_THRESHOLD_MM = 3;
    ROTATION_THRESHOLD_DEG = 3;

    % ---- Load master subject table ----
    subjTable = readtable(finalSubjectsCSV);

    % Remove any pre-existing placeholder mean_fd column so it doesn't
    % collide with the one we're about to compute
    if ismember('mean_fd', subjTable.Properties.VariableNames)
        subjTable.mean_fd = [];
    end

    % ---- Load preprocessing logs, keep only subjects marked 'ok' ----
    % Delimiter specified explicitly -- auto-detection has proven
    % unreliable on these files (likely confused by underscores/hyphens
    % in subject IDs like KKI_sub-1623716).
    trainLog = readtable(trainLogPath, 'Delimiter', ',');
    testLog = readtable(testLogPath, 'Delimiter', ',');
    okTrain = trainLog.subject(strcmp(trainLog.status, 'ok'));
    okTest = testLog.subject(strcmp(testLog.status, 'ok'));
    okSubjects = [okTrain; okTest];

    fprintf('Subjects with successful preprocessing: %d (train) + %d (test) = %d\n', ...
        numel(okTrain), numel(okTest), numel(okSubjects));

    % ---- Compute motion metrics for each successfully-preprocessed subject ----
    n = numel(okSubjects);
    maxTranslation = nan(n,1);
    maxRotation = nan(n,1);
    meanFD = nan(n,1);
    nTimepoints = nan(n,1);
    rpFileFound = false(n,1);

    for i = 1:n
        sid = okSubjects{i};
        subjDir = fullfile(essentialOutputsDir, sid);
        rpFiles = dir(fullfile(subjDir, 'rp_*.txt'));
        if isempty(rpFiles)
            fprintf('  WARNING: no rp_*.txt found for %s -- will be excluded (missing data)\n', sid);
            continue
        end
        rpFileFound(i) = true;
        rp = load(fullfile(rpFiles(1).folder, rpFiles(1).name));  % Nx6: tx,ty,tz,pitch,roll,yaw(rad)

        translation = rp(:,1:3);          % mm
        rotationDeg = rp(:,4:6) * (180/pi);

        maxTranslation(i) = max(abs(translation(:)));
        maxRotation(i) = max(abs(rotationDeg(:)));
        nTimepoints(i) = size(rp,1);

        % Framewise displacement (Power et al., 2012)
        if size(rp,1) > 1
            dRp = diff(rp, 1, 1);
            dTranslation = dRp(:,1:3);
            dRotationMM = dRp(:,4:6) * HEAD_RADIUS_MM;   % arc-length approximation
            fd = sum(abs([dTranslation, dRotationMM]), 2);
            meanFD(i) = mean(fd);
        end
    end

    excludedForMotion = (maxTranslation > TRANSLATION_THRESHOLD_MM) | (maxRotation > ROTATION_THRESHOLD_DEG);
    excludedForMotion(~rpFileFound) = true;   % missing data -> conservative exclusion

    motionTable = table(okSubjects, maxTranslation, maxRotation, meanFD, nTimepoints, rpFileFound, excludedForMotion, ...
        'VariableNames', {'subject_id','max_translation_mm','max_rotation_deg','mean_fd','n_timepoints','rp_file_found','excluded_for_motion'});

    fprintf('\nMotion QC results:\n');
    fprintf('  Subjects with rp file found: %d / %d\n', sum(rpFileFound), n);
    fprintf('  Excluded for motion (>%.1fmm translation or >%.1fdeg rotation): %d\n', ...
        TRANSLATION_THRESHOLD_MM, ROTATION_THRESHOLD_DEG, sum(excludedForMotion));
    fprintf('  Passing motion QC: %d\n', sum(~excludedForMotion));

    if any(excludedForMotion)
        fprintf('\nSubjects excluded for motion:\n');
        excludedList = okSubjects(excludedForMotion);
        for i = 1:numel(excludedList)
            idx = find(strcmp(okSubjects, excludedList{i}));
            fprintf('  %s: max_translation=%.2fmm, max_rotation=%.2fdeg%s\n', ...
                excludedList{i}, maxTranslation(idx), maxRotation(idx), ...
                ternary(~rpFileFound(idx), ' (rp file missing)', ''));
        end
    end

    % ---- Merge into master subject table ----
    subjTable = outerjoin(subjTable, motionTable, 'Keys', 'subject_id', 'MergeKeys', true, 'Type', 'left');

    subjTable.preprocessing_ok = ismember(subjTable.subject_id, okSubjects);
    subjTable.excluded_for_motion(isnan(subjTable.excluded_for_motion)) = true;  % not attempted/not found -> exclude
    subjTable.excluded_for_motion = logical(subjTable.excluded_for_motion);
    subjTable.final_included = subjTable.preprocessing_ok & ~subjTable.excluded_for_motion;

    % ---- Save ----
    writetable(subjTable, outputCSV);

    % ---- Summary ----
    fprintf('\n=== FINAL COHORT SUMMARY ===\n');
    for splitName = {'train','test'}
        s = splitName{1};
        mask = strcmpi(subjTable.split, s);
        fprintf('%s: %d total attempted, %d preprocessing OK, %d passed motion QC, %d FINAL INCLUDED\n', ...
            s, sum(mask), sum(mask & subjTable.preprocessing_ok), ...
            sum(mask & subjTable.preprocessing_ok & ~subjTable.excluded_for_motion), ...
            sum(mask & subjTable.final_included));
    end
    fprintf('TOTAL FINAL COHORT: %d\n', sum(subjTable.final_included));
    fprintf('\nSaved to: %s\n', outputCSV);
end


function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end
