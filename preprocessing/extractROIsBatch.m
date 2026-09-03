%% extractROIsBatch.m
% Bypasses DPARSF's GUI "Define ROI" dialog (which has been erroring for
% you) by calling the underlying function it uses internally,
% y_ExtractROISignal.m, directly. This function ships inside your
% existing DPABI install at:
%   <DPABI_root>/DPARSF/Subfunctions/y_ExtractROISignal.m
% so no new download is needed -- just make sure DPABI is on your path
% (addpath(genpath('C:\path\to\DPABI')) if unsure).
%
% Real function signature (confirmed from the DPABI source):
%   [ROISignals] = y_ExtractROISignal(AllVolume, ROIDef, OutputName, ...
%       MaskData, IsMultipleLabel, ROISelectedIndex, IsNeedDetrend, ...
%       Band, TR, TemporalMask, ScrubbingMethod, ScrubbingTiming, ...
%       Header, CUTNUMBER)
% We only need the first 5 arguments here; the rest have sensible
% defaults inside the function.
%   AllVolume        - path to the subject's preprocessed 4D NIfTI file
%   ROIDef            - cell array; each cell can be a mask filepath
%                        (.nii/.nii.gz), among other options
%   OutputName        - where to save the resulting ROISignals .mat/.txt
%   MaskData          - '' (no additional brain mask needed here --
%                        the atlas file itself defines the ROIs)
%   IsMultipleLabel   - 1, since Schaefer-200 has 200 unique integer
%                        labels in one file, not 200 separate binary masks

clear; clc;

% ================= EDIT THESE FOR YOUR SETUP =================
% preprocessedDir: the DPARSF output folder holding your FINAL
% preprocessed 4D files. CONFIRMED from a successful run: this is
% "FunRawARCWF" (A=slice timing, R=realign, C=covariates/nuisance
% regression removed, W=DARTEL-normalized, F=filtered -- no smoothing,
% since Smooth.Timing='OnResults' keeps smoothing off the main time
% series, which is the right choice for ROI-based extraction).
preprocessedDir = 'F:\ADHD200_DPARSF_Final\FunRawARCWF';

% subjectIDs: either hardcode, or read from your subject list file, e.g.:
%   fid = fopen('C:\path\to\SubjectList.txt'); subjectIDs = textscan(fid,'%s'); fclose(fid); subjectIDs = subjectIDs{1};
subjectIDs = {'sub-0001', 'sub-0002'};  % REPLACE with your real list

atlasPath = 'C:\path\to\Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii';  % unzipped .nii, not .gz, to be safe
outputDir = 'C:\path\to\ROISignals_output';
% ================================================================

if ~exist(outputDir, 'dir'), mkdir(outputDir); end
if ~exist(atlasPath, 'file')
    error('Atlas file not found at %s -- check the path.', atlasPath);
end

results = struct('subject', {}, 'status', {}, 'message', {});

for i = 1:numel(subjectIDs)
    sid = subjectIDs{i};

    % Find this subject's preprocessed 4D file. ADJUST this pattern once
    % you've looked at what's actually inside preprocessedDir/<sid>/ --
    % this is a best-guess placeholder.
    d = dir(fullfile(preprocessedDir, sid, '*.nii'));
    if isempty(d)
        d = dir(fullfile(preprocessedDir, sid, '*.nii.gz'));
    end
    if isempty(d)
        warning('No preprocessed file found for %s in %s -- skipping.', ...
            sid, fullfile(preprocessedDir, sid));
        results(end+1) = struct('subject', sid, 'status', 'skipped', 'message', 'file not found'); %#ok<SAGROW>
        continue
    end
    inputPath = fullfile(d(1).folder, d(1).name);
    outputName = fullfile(outputDir, ['ROISignals_' sid]);

    fprintf('[%d/%d] Extracting ROI signals for %s ...\n', i, numel(subjectIDs), sid);
    try
        ROISignals = y_ExtractROISignal(inputPath, {atlasPath}, outputName, '', 1); %#ok<NASGU>
        results(end+1) = struct('subject', sid, 'status', 'ok', 'message', ''); %#ok<SAGROW>
    catch ME
        warning('Failed for %s: %s', sid, ME.message);
        results(end+1) = struct('subject', sid, 'status', 'error', 'message', ME.message); %#ok<SAGROW>
    end
end

fprintf('\nDone. %d ok, %d skipped, %d errored.\n', ...
    sum(strcmp({results.status}, 'ok')), ...
    sum(strcmp({results.status}, 'skipped')), ...
    sum(strcmp({results.status}, 'error')));
fprintf('Check %s for ROISignals_*.mat files.\n', outputDir);

% IMPORTANT: before running this on all 522+156 subjects, run it on ONE
% subject first (set subjectIDs to a single-element cell), then:
%   s = load(fullfile(outputDir, 'ROISignals_sub-0001.mat'));
%   disp(fieldnames(s))       % check the actual variable name saved
%   disp(size(s.(ans{1})))    % should be nTimepoints x 200 -- if it's
%                              % something else, something is misconfigured
%                              % (wrong atlas resolution, wrong input file,
%                              % etc.) -- send me the output and I'll help
%                              % debug before you commit to the full batch.
