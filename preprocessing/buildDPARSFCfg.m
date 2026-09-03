function Cfg = buildDPARSFCfg(workingDir, atlasPath, splitType)
% BUILDDPARSFCFG  Constructs the DPARSFA_run Cfg structure, mapped field
% by field to your paper's Methods section. Field names/defaults verified
% against the official reference: http://rfmri.org/content/configurations-dparsfarun
%
% splitType: 'train' or 'test' -- ONLY affects RemoveFirstTimePoints (4 vs
% 3, per your Methods: "four volumes were removed for training subjects
% and three volumes for testing subjects"). Run this function twice --
% once per split -- and call DPARSFA_run twice, since this parameter
% can't vary within a single run.
%
% ============================================================
% OPEN DECISIONS -- your paper does not fully specify these, and I am
% NOT silently guessing. Read the comments marked "DECISION NEEDED" below
% and confirm/adjust before running on all 678 subjects. Getting these
% wrong wastes real preprocessing time and, more importantly, silently
% changes your results.
% ============================================================

    if nargin < 3, splitType = 'train'; end

    Cfg.DPARSFVersion = 'V5.4'; % update to match your actual installed version if different (check with: DPARSFA then look at the title bar, or `which DPARSFA_run`)
    Cfg.WorkingDir = workingDir;
    Cfg.DataProcessDir = Cfg.WorkingDir;
    Cfg.SubjectID = {};   % populated by runDPARSFPreprocessing.m

    % Suppresses interactive dialogs (e.g. "No co* T1 image is found, use
    % the image without co instead?") that would otherwise block
    % unattended batch processing across hundreds of subjects. When this
    % is off, DPARSF defaults to sensible non-interactive fallbacks for
    % those prompts (e.g. using the uncropped T1 image, matching what
    % IsNeedReorientCropT1Img=0 already implies).
    Cfg.IsAllowGUI = 0;

    % This DPABI version's internal code expects Cfg.ParallelWorkersNumber
    % to exist explicitly (errors with "Unrecognized field name" at
    % DPARSFA_run ~line 1688 if it's missing). Setting to 1 forces
    % DPARSF's own internal parallel logic to use exactly one worker,
    % avoiding any nested-parallelism issues regardless of what MATLAB's
    % own pool auto-creation setting is doing.
    Cfg.ParallelWorkersNumber = 1;

    Cfg.TimePoints = 0;    % 0 = skip checking, allows variable scan lengths
    Cfg.TR = 0;            % 0 = auto-read from NIfTI header (should work
                            % since your data is already proper NIfTI, not
                            % raw DICOM -- TR should be embedded)

    Cfg.IsNeedConvertFunDCM2IMG = 0;   % already NIfTI, not DICOM
    Cfg.IsNeedConvertT1DCM2IMG = 0;    % already NIfTI, not DICOM
    Cfg.IsApplyDownloadedReorientMats = 0;

    % ---- Remove first N volumes (per your Methods, differs by split) ----
    Cfg.IsRemoveFirstTimePoints = 1;
    if strcmpi(splitType, 'train')
        Cfg.RemoveFirstTimePoints = 4;
    else
        Cfg.RemoveFirstTimePoints = 3;
    end

    % ---- Slice timing correction ----
    % DECISION NEEDED: your paper's Methods says "slice-timing correction
    % was applied" but does not state slice order or TR per site.
    % ADHD-200's BIDS release includes a task-rest_bold.json sidecar file
    % per site with a "SliceTiming" array -- THIS is the authoritative
    % source, not a blind interleaved assumption. Check yours:
    %   (open task-rest_bold.json from each site's S3 folder -- you saw
    %   these already when browsing KKI/Peking) and look for
    %   "SliceTiming": [...] -- if present, that list IS your slice
    %   order/timing and should be used directly (DPARSF can read this
    %   from a SliceOrderInfo.tsv if you place one alongside your data --
    %   ask me to write the conversion once you've checked a sidecar file).
    % Left below is DPARSF's naive interleaved-scan default, which may be
    % WRONG for some or all of your 5 sites -- do not treat this as final.
    Cfg.IsSliceTiming = 1;
    Cfg.SliceTiming.SliceNumber = 0;   % 0 = infer + assume interleaved -- VERIFY, see above
    Cfg.SliceTiming.SliceOrder = [];   % leave empty to use the SliceNumber-based default; REPLACE with real per-site order once confirmed from task-rest_bold.json
    Cfg.SliceTiming.ReferenceSlice = 0;

    % ---- Realignment (motion correction) ----
    Cfg.IsRealign = 1;
    Cfg.IsCalVoxelSpecificHeadMotion = 0;   % not needed per your Methods
    Cfg.IsNeedReorientFunImgInteractively = 0;   % disabled -- no GUI popups

    % ---- T1 processing ----
    Cfg.IsNeedReorientCropT1Img = 0;
    Cfg.IsNeedReorientT1ImgInteractively = 0;    % disabled -- no GUI popups
    % DECISION NEEDED: BET (FSL's brain extraction) requires FSL installed
    % separately and is NOT mentioned in your Methods. Defaulting OFF here
    % to avoid an undocumented external dependency -- turn on only if you
    % confirm FSL is installed AND intend to document BET in your Methods.
    Cfg.IsBet = 0;
    % AutoMask requires MATLAB's Image Processing Toolbox (bwlabeln).
    % Originally disabled to avoid that dependency, but a later step in
    % the pipeline (mask gunzip) turned out to depend on its output
    % regardless of this setting -- re-enabled. Install Image Processing
    % Toolbox via Add-Ons if you haven't already.
    Cfg.IsAutoMask = 1;

    Cfg.IsNeedT1CoregisterToFun = 1;
    Cfg.IsNeedReorientInteractivelyAfterCoreg = 0;   % disabled -- no GUI popups

    % ---- Segmentation + Normalization ----
    % UPDATED DECISION: originally defaulted to IsNormalize=2 (direct T1
    % unified segmentation) as the simpler choice, but that pathway
    % REQUIRES T1 images prefixed 'co*' (created only by the cropping/
    % reorientation step, which we deliberately left off) -- without it,
    % DPARSF's internal file search comes back empty and crashes with an
    % index-out-of-bounds error. Switching to DARTEL normalization, which
    % does not have this requirement and was DPABI's own original default.
    % This is a real, documented choice for your revised Methods: "spatial
    % normalization was performed using DARTEL" rather than direct unified
    % segmentation.
    Cfg.IsSegment = 2;               % 2 = new segment
    Cfg.Segment.AffineRegularisationInSegmentation = 'mni';
    Cfg.IsDARTEL = 1;                % ON -- avoids the co* prefix requirement
    Cfg.IsNormalize = 3;             % 3 = DARTEL
    Cfg.Normalize.Timing = 'OnFunctionalData';
    Cfg.Normalize.BoundingBox = [-90 -126 -72; 90 90 108];
    Cfg.Normalize.VoxSize = [3 3 3];   % matches your Methods: "resampled to 3 mm isotropic"

    % ---- Nuisance regression (matches your Methods exactly) ----
    Cfg.IsCovremove = 1;
    Cfg.Covremove.Timing = 'AfterRealign';
    Cfg.Covremove.PolynomialTrend = 1;   % constant + linear trend = "linear detrending"
    Cfg.Covremove.HeadMotion = 1;        % 1 = current-timepoint 6 realign params ONLY
                                          % (your Methods says "six head-motion
                                          % parameters", NOT the Friston 24-param
                                          % model -- do not use HeadMotion=4 here)
    Cfg.Covremove.IsHeadMotionScrubbingRegressors = 0;
    Cfg.Covremove.WM.IsRemove = 1;
    Cfg.Covremove.WM.Mask = 'SPM';
    Cfg.Covremove.WM.MaskThreshold = 0.99;
    Cfg.Covremove.WM.Method = 'Mean';
    Cfg.Covremove.CSF.IsRemove = 1;
    Cfg.Covremove.CSF.Mask = 'SPM';
    Cfg.Covremove.CSF.MaskThreshold = 0.99;
    Cfg.Covremove.CSF.Method = 'Mean';
    Cfg.Covremove.WholeBrain.IsRemove = 1;   % global signal regression -- your Methods
                                              % explicitly includes "global signal"
    Cfg.Covremove.WholeBrain.IsBothWithWithoutGSR = 0;
    Cfg.Covremove.WholeBrain.Mask = 'SPM';
    Cfg.Covremove.WholeBrain.Method = 'Mean';
    Cfg.Covremove.OtherCovariatesROI = [];
    Cfg.Covremove.IsAddMeanBack = 0;

    % ---- Band-pass filter (matches your Methods: 0.01-0.10 Hz) ----
    Cfg.IsFilter = 1;
    Cfg.Filter.Timing = 'AfterNormalize';
    Cfg.Filter.AHighPass_LowCutoff = 0.01;
    Cfg.Filter.ALowPass_HighCutoff = 0.1;
    Cfg.Filter.AAddMeanBack = 'Yes';

    % ---- Smoothing (matches your Methods: 4mm FWHM) ----
    Cfg.IsSmooth = 1;
    Cfg.Smooth.Timing = 'OnResults';
    Cfg.Smooth.FWHM = [4 4 4];

    Cfg.MaskFile = 'Default';
    Cfg.IsWarpMasksIntoIndividualSpace = 0;
    Cfg.IsDetrend = 0;   % detrending already covered by PolynomialTrend above

    % ---- Skip expensive analyses not needed for your pipeline ----
    % (you compute your own static/dynamic ALFF/fALFF separately from the
    % extracted ROI time series -- DPARSF's built-in versions here would
    % just be redundant compute time)
    Cfg.IsCalALFF = 0;
    Cfg.IsScrubbing = 0;
    Cfg.IsCalReHo = 0;
    Cfg.IsCalDegreeCentrality = 0;
    Cfg.IsCalFC = 0;
    Cfg.IsCWAS = 0;
    Cfg.IsNormalizeToSymmetricGroupT1Mean = 0;
    Cfg.IsSmoothBeforeVMHC = 0;
    Cfg.IsCalVMHC = 0;

    % ---- ROI signal extraction: DISABLED here due to a real bug in
    % DPARSFA_run's internal integration (uninitialized MaskROILabel
    % variable in y_ExtractROISignal when called this way, confirmed via
    % your error trace). Preprocessing completes cleanly without this --
    % we extract ROI signals as a SEPARATE step afterward using
    % extractROIsBatch.m, which calls y_ExtractROISignal directly with
    % the correct arguments and does not hit this bug.
    Cfg.IsExtractROISignals = 0;
    Cfg.IsDefineROIInteractively = 0;  % disabled -- no GUI popup

    Cfg.FunctionalSessionNumber = 1;
    Cfg.StartingDirName = 'FunImg';
end
