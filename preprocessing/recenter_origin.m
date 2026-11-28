function shiftMM = recenter_origin(niiFile)
% RECENTER_ORIGIN  Move the image origin to the brain's centre of mass.
%
% Several ADHD-200 headers place the origin far outside the brain (e.g. a
% NeuroIMAGE T1 has its origin ~17 cm from the brain centre). SPM segmentation
% and normalisation start from the header origin and can fail or converge to
% the wrong solution when it is far from the anterior commissure. This sets the
% world coordinate of the intensity centre of mass to (0, -20, 0) mm, close to
% the AC in MNI space, for every volume of a 3D or 4D NIfTI.
%
% Uses spm_get_space, the same call SPM's "Reorient" uses: only the header
% transform changes, voxel data are untouched. Requires SPM on the path and an
% uncompressed .nii file.

    V = spm_vol(niiFile);
    d = spm_read_vols(V(1));
    d(~isfinite(d)) = 0;
    pos = d(d > 0);
    if isempty(pos), error('recenter_origin: empty image %s', niiFile); end
    d(d < prctile(pos, 20)) = 0;                   % ignore background
    [i, j, k] = ndgrid(1:size(d, 1), 1:size(d, 2), 1:size(d, 3));
    w = d / sum(d(:));
    com = [sum(i(:) .* w(:)); sum(j(:) .* w(:)); sum(k(:) .* w(:)); 1];
    M = V(1).mat;
    world = M * com;
    shift = [0; -20; 0] - world(1:3);
    T = eye(4); T(1:3, 4) = shift;
    for v = 1:numel(V)
        spm_get_space(sprintf('%s,%d', V(v).fname, v), T * V(v).mat);
    end
    shiftMM = norm(shift);
end
