function outPath = resampleAtlasTo3mm(atlasPath, referenceFunctionalPath)
% RESAMPLEATLASTO3MM  Resamples an atlas/mask file to match the voxel
% grid of your preprocessed functional data, using NEAREST-NEIGHBOR
% interpolation (spm_reslice interp=0) -- essential here because atlas
% values are discrete region labels (1-200 for Schaefer-200), not
% continuous signal. Linear/trilinear interpolation would blend adjacent
% region labels at boundaries into meaningless fractional values.
%
% atlasPath: path to your atlas file, e.g.
%   'C:\Users\ASUS\Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii'
% referenceFunctionalPath: path to ANY one preprocessed functional file
%   at your target resolution, e.g.
%   'F:\ADHD200_DPARSF_Final\FunRawARCWF\KKI_sub-1594156\Filtered_4DVolume.nii,1'
%   (the ',1' selects just the first volume of the 4D file -- spm_reslice
%   only needs it as a spatial reference, not the whole time series)
%
% Output: a new file in the SAME FOLDER as atlasPath, prefixed 'r'
%   (e.g. "rSchaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii")
%   -- USE THIS FILE as your atlasPath in extractROIsBatch.m going forward.

    if ~exist(atlasPath, 'file')
        error('Atlas file not found: %s', atlasPath);
    end

    % Strip any ",1" volume-index suffix if present, for the file-existence check
    refFileOnly = regexprep(referenceFunctionalPath, ',\d+$', '');
    if ~exist(refFileOnly, 'file')
        error('Reference functional file not found: %s', refFileOnly);
    end
    if ~contains(referenceFunctionalPath, ',')
        referenceFunctionalPath = [referenceFunctionalPath ',1'];  % default to first volume
    end

    flags = struct();
    flags.mask = 0;
    flags.mean = 0;
    flags.which = 1;      % reslice images 2:end, keep image 1 (the reference) untouched
    flags.interp = 0;     % 0 = NEAREST NEIGHBOR -- do not change this
    flags.wrap = [0 0 0];
    flags.prefix = 'r';

    P = {referenceFunctionalPath; atlasPath};

    fprintf('Reslicing atlas to match functional data grid (nearest-neighbor)...\n');
    spm_reslice(P, flags);

    [atlasDir, atlasName, atlasExt] = fileparts(atlasPath);
    outPath = fullfile(atlasDir, ['r' atlasName atlasExt]);

    if exist(outPath, 'file')
        fprintf('Done. Resliced atlas saved to: %s\n', outPath);
        V = spm_vol(outPath);
        fprintf('New dimensions: %s (should match your functional data, e.g. 61 73 61)\n', mat2str(V.dim));
    else
        error('Reslice appeared to run but output file not found at expected path: %s', outPath);
    end
end
