function Cfg = build_dparsf_cfg(workingDir, sliceOrder, refSlice, nSlices, normMode)
% BUILD_DPARSF_CFG  DPARSFA_run configuration.
%
% Settings:
%   1. Slice timing uses the cohort's actual acquisition order and the slice
%      acquired at mid-TR as reference (from slice_timing), not DPARSF's
%      default interleaved order at every site.
%   2. Four initial volumes are removed for every participant (no split rule).
%   3. DPARSF regresses motion, WM, CSF and trend but not the global signal;
%      process_subject adds a GSR variant, so both are kept.
%   4. Band-pass filtering and smoothing are switched off here: ROI series are
%      extracted unfiltered, so fALFF is defined, and filtering for FC is done
%      afterwards in Python.
%   5. normMode = 'seg' (default; unified segmentation), 'dartel' or 'epi' (EPI-template normalisation,
%      nuisance regression after normalisation), used only as a retry for
%      scans whose DARTEL normalisation leaves regions without signal.

    if nargin < 5, normMode = 'seg'; end
    Cfg.DPARSFVersion = 'V5.4'; % set to the installed DPARSF version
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
    Cfg.TR = 0;            % 0 = read from the NIfTI header

    Cfg.IsNeedConvertFunDCM2IMG = 0;   % already NIfTI, not DICOM
    Cfg.IsNeedConvertT1DCM2IMG = 0;    % already NIfTI, not DICOM
    Cfg.IsApplyDownloadedReorientMats = 0;

    % ---- Remove first four volumes for every participant ----
    Cfg.IsRemoveFirstTimePoints = 1;
    Cfg.RemoveFirstTimePoints = 4;

    % ---- Slice timing correction: cohort-specific order (slice_timing) ----
    Cfg.IsSliceTiming = 1;
    Cfg.SliceTiming.SliceNumber = nSlices;
    Cfg.SliceTiming.SliceOrder = sliceOrder;
    Cfg.SliceTiming.ReferenceSlice = refSlice;

    % ---- Realignment (motion correction) ----
    Cfg.IsRealign = 1;
    Cfg.IsCalVoxelSpecificHeadMotion = 0;   % not used
    Cfg.IsNeedReorientFunImgInteractively = 0;   % disabled -- no GUI popups

    % ---- T1 processing ----
    Cfg.IsNeedReorientCropT1Img = 0;
    Cfg.IsNeedReorientT1ImgInteractively = 0;    % disabled -- no GUI popups
    % No BET (would require FSL).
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
    % Default settings for the 'dartel' mode; 'seg' and 'epi' modes override
    % them at the end of this function.
    Cfg.IsSegment = 2;               % 2 = new segment
    Cfg.Segment.AffineRegularisationInSegmentation = 'mni';
    Cfg.IsDARTEL = 1;                % ON -- avoids the co* prefix requirement
    Cfg.IsNormalize = 3;             % 3 = DARTEL
    Cfg.Normalize.Timing = 'OnFunctionalData';
    Cfg.Normalize.BoundingBox = [-90 -126 -72; 90 90 108];
    Cfg.Normalize.VoxSize = [3 3 3];   % 3 mm isotropic

    % ---- Nuisance regression ----
    Cfg.IsCovremove = 1;
    Cfg.Covremove.Timing = 'AfterRealign';
    Cfg.Covremove.PolynomialTrend = 1;   % constant + linear trend = "linear detrending"
    Cfg.Covremove.HeadMotion = 1;        % 1 = current-timepoint 6 realign params ONLY
                                          % (the 24-parameter model is applied
                                          % afterwards in analysis/motion.py)
    Cfg.Covremove.IsHeadMotionScrubbingRegressors = 0;
    Cfg.Covremove.WM.IsRemove = 1;
    Cfg.Covremove.WM.Mask = 'SPM';
    Cfg.Covremove.WM.MaskThreshold = 0.99;
    Cfg.Covremove.WM.Method = 'Mean';
    Cfg.Covremove.CSF.IsRemove = 1;
    Cfg.Covremove.CSF.Mask = 'SPM';
    Cfg.Covremove.CSF.MaskThreshold = 0.99;
    Cfg.Covremove.CSF.Method = 'Mean';
    % Global signal is NOT regressed by DPARSF: this DPARSF release has no
    % with/without-GSR option, so process_subject derives the GSR variant from
    % the no-GSR output (equivalent to joint regression, Frisch-Waugh-Lovell).
    Cfg.Covremove.WholeBrain.IsRemove = 0;
    Cfg.Covremove.WholeBrain.Mask = 'SPM';
    Cfg.Covremove.WholeBrain.Method = 'Mean';
    Cfg.Covremove.OtherCovariatesROI = [];
    Cfg.Covremove.IsAddMeanBack = 0;

    % ---- Band-pass filter (0.01-0.10 Hz; applied later in Python) ----
    Cfg.IsFilter = 0;   % filtering is done after ROI extraction (keeps fALFF defined)
    Cfg.Filter.Timing = 'AfterNormalize';
    Cfg.Filter.AHighPass_LowCutoff = 0.01;
    Cfg.Filter.ALowPass_HighCutoff = 0.1;
    Cfg.Filter.AAddMeanBack = 'Yes';

    % ---- Smoothing (off) ----
    Cfg.IsSmooth = 0;   % ROI averaging; no smoothing needed
    Cfg.Smooth.Timing = 'OnResults';
    Cfg.Smooth.FWHM = [4 4 4];

    Cfg.MaskFile = 'Default';
    Cfg.IsWarpMasksIntoIndividualSpace = 0;
    Cfg.IsDetrend = 0;   % detrending already covered by PolynomialTrend above

    % ---- DPARSF's own derived measures are not needed: ALFF, fALFF and FC
    % are computed from the extracted ROI series in Python.
    Cfg.IsCalALFF = 0;
    Cfg.IsScrubbing = 0;
    Cfg.IsCalReHo = 0;
    Cfg.IsCalDegreeCentrality = 0;
    Cfg.IsCalFC = 0;
    Cfg.IsCWAS = 0;
    Cfg.IsNormalizeToSymmetricGroupT1Mean = 0;
    Cfg.IsSmoothBeforeVMHC = 0;
    Cfg.IsCalVMHC = 0;

    % ---- ROI signal extraction is done by process_subject, which calls
    % y_ExtractROISignal directly (DPARSFA_run's internal call leaves
    % MaskROILabel uninitialised in this DPARSF release).
    Cfg.IsExtractROISignals = 0;
    Cfg.IsDefineROIInteractively = 0;  % disabled -- no GUI popup

    Cfg.FunctionalSessionNumber = 1;
    Cfg.StartingDirName = 'FunImg';

    % ---- Primary mode: per-participant unified segmentation ----
    % DARTEL run one participant at a time builds its template from that single
    % brain, so its warps are near zero and normalisation reduces to an affine fit.
    % 'seg' therefore stops DPARSF before normalisation: nuisance regression is done
    % in native space (masks from the participant's own segmentation), and
    % process_subject applies the forward deformation from SPM12 unified
    % segmentation (y_*.nii) of the T1 coregistered to the mean EPI.
    % (This DPARSF release warps its nuisance masks into native space only through
    % DARTEL flow fields, so with 'seg' DPARSF also stops before nuisance
    % regression; process_subject applies the same regression model at ROI level.)
    if strcmpi(normMode, 'seg')
        Cfg.IsSegment = 2;
        Cfg.IsDARTEL = 0;
        Cfg.IsNormalize = 0;
        Cfg.IsCovremove = 0;
        Cfg.IsWarpMasksIntoIndividualSpace = 0;
    end

    % ---- Retry mode: EPI-template normalisation ----
    if strcmpi(normMode, 'epi')
        Cfg.IsSegment = 0;
        Cfg.IsDARTEL = 0;
        Cfg.IsNormalize = 1;                       % normalise by EPI template
        Cfg.Covremove.Timing = 'AfterNormalize';   % nuisance masks in MNI space
    end
end
