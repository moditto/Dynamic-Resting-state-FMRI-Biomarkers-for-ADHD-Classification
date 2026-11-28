function T = slice_timing(cacheDir)
% SLICE_TIMING  Acquisition slice order for every ADHD-200 cohort used.
%
% Source 1 (preferred): the cohort's BIDS sidecar task-rest[_acq-1]_bold.json in
% the public ADHD-200 BIDS release (field "SliceTiming", seconds per slice).
% Source 2 (fallback): the acquisition table of the ADHD-200 Preprocessed
% release (Bellec et al., NeuroImage 2017): KKI sequential ascending; all other
% cohorts interleaved ascending. For interleaved acquisitions on Siemens scanners
% with an EVEN number of slices (OHSU 36, Peking_3 30) acquisition starts with
% slice 2; with an ODD number (NYU 33, NeuroIMAGE 37, Peking_1/2 33) with slice 1.
%
% Returns a table: cohort, nSlices, order (cell, 1-based acquisition order),
% refSlice (slice acquired at the middle of the TR), source.
% The result is cached in cacheDir/slice_timing_by_cohort.mat and .csv.

    if nargin < 1, cacheDir = pwd; end
    cacheMat = fullfile(cacheDir, 'slice_timing_by_cohort.mat');
    if isfile(cacheMat)
        s = load(cacheMat); T = s.T; return
    end
    cohorts = {'KKI', 'NYU', 'NeuroIMAGE', 'OHSU', 'Peking_1', 'Peking_2', 'Peking_3'};
    nExpected = [47, 33, 37, 36, 33, 33, 30];
    fallbackType = {'seq', 'int', 'int', 'int', 'int', 'int', 'int'};
    base = 'https://fcp-indi.s3.amazonaws.com/data/Projects/ADHD200/RawDataBIDS/';
    names = {'task-rest_bold.json', 'task-rest_acq-1_bold.json'};

    order = cell(numel(cohorts), 1); ref = nan(numel(cohorts), 1); src = cell(numel(cohorts), 1);
    for c = 1:numel(cohorts)
        st = [];
        for k = 1:numel(names)
            try
                js = webread([base cohorts{c} '/' names{k}], weboptions('Timeout', 30, 'ContentType', 'json'));
                if isfield(js, 'SliceTiming') && numel(js.SliceTiming) == nExpected(c)
                    st = js.SliceTiming(:)'; src{c} = ['BIDS sidecar ' names{k}]; break
                end
            catch
            end
        end
        n = nExpected(c);
        if ~isempty(st)
            [~, o] = sort(st);                     % acquisition order from slice times
            order{c} = o;
        else
            if strcmp(fallbackType{c}, 'seq')
                order{c} = 1:n;
            elseif mod(n, 2) == 0
                order{c} = [2:2:n, 1:2:n];         % Siemens, even number of slices
            else
                order{c} = [1:2:n, 2:2:n];
            end
            src{c} = 'Bellec et al. 2017 table';
        end
        ref(c) = order{c}(ceil(n / 2));            % slice acquired at mid-TR
        fprintf('%-11s %2d slices  ref %2d  source: %s\n', cohorts{c}, n, ref(c), src{c});
    end
    T = table(cohorts', nExpected', order, ref, src, ...
        'VariableNames', {'cohort', 'nSlices', 'order', 'refSlice', 'source'});
    save(cacheMat, 'T');
    W = T; W.order = cellfun(@(o) strjoin(string(o), ' '), T.order, 'UniformOutput', false);
    writetable(W, fullfile(cacheDir, 'slice_timing_by_cohort.csv'));
end
