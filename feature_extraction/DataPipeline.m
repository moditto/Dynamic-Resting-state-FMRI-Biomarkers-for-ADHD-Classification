classdef DataPipeline
    % DATAPIPELINE  Synthetic cohort generator + REAL ALFF/fALFF feature
    % extraction math. Static methods, call as DataPipeline.<method>(...).
    %
    % Swap point: once you have real DPARSF ROI time series, replace
    % generateSyntheticCohort() with a loader producing the same outputs
    % (subjectsTable + boldTimeseries), and everything downstream
    % (feature extraction, models, stats) runs unchanged.

    methods (Static)

        function [subjectsTable, boldTimeseries] = generateSyntheticCohort(R, nTimepoints, TR, seed)
            % Builds a synthetic subject table + ROI-wise BOLD time series
            % matching your Table 1 site/diagnosis counts exactly, plus
            % synthetic motion (mean FD) and demographics (age, sex) with
            % a small documented group difference (so confound tests have
            % something real to detect in the demo).
            if nargin < 1, R = 50; end
            if nargin < 2, nTimepoints = 172; end
            if nargin < 3, TR = 2.0; end
            if nargin < 4, seed = 42; end
            rng(seed);

            siteNames = {'NYU','Peking','KKI','NeuroImage','OHSU'};
            % [trainADHD trainTD testADHD testTD]
            siteCounts = [105 90 29 12;
                           61 108 24 27;
                           20  53  3  8;
                           12  16  5 14;
                           24  33  6 28];

            rows = {};
            tsList = {};
            sid = 0;

            for si = 1:numel(siteNames)
                site = siteNames{si};
                counts = siteCounts(si,:);
                splitDefs = {'train', counts(1), counts(2); 'test', counts(3), counts(4)};
                for sp = 1:size(splitDefs,1)
                    split = splitDefs{sp,1};
                    nAdhd = splitDefs{sp,2};
                    nTd   = splitDefs{sp,3};
                    dxDefs = {1, nAdhd; 0, nTd};
                    for dd = 1:size(dxDefs,1)
                        dx = dxDefs{dd,1};
                        n  = dxDefs{dd,2};
                        for k = 1:n
                            sid = sid + 1;
                            if dx == 1
                                age = max(7, min(21, 12.5 + 2.5*randn()));
                                sexP = 0.72; % P(male)
                                fdShapeScale = 0.06;
                            else
                                age = max(7, min(21, 13.0 + 2.5*randn()));
                                sexP = 0.55;
                                fdShapeScale = 0.045;
                            end
                            if rand() < sexP, sex = 'M'; else, sex = 'F'; end
                            meanFD = gamrnd(2.0, fdShapeScale);

                            siteOffsets = containers.Map(siteNames, {0.10,-0.05,0.15,-0.10,0.05});
                            siteOffset = siteOffsets(site);
                            dxEffect = 0.06 * (dx==1);

                            t = (0:nTimepoints-1) * TR;
                            ts = zeros(R, nTimepoints);
                            for r = 1:R
                                freq = 0.01 + 0.09*rand();
                                amp = 1.0 + siteOffset + dxEffect*(1 + 0.3*randn());
                                phase = 2*pi*rand();
                                signal = amp * sin(2*pi*freq*t + phase);
                                noise = 0.8*randn(1, nTimepoints);
                                drift = linspace(0, (rand()-0.5)*0.4, nTimepoints);
                                ts(r,:) = signal + noise + drift;
                            end
                            tsList{end+1} = ts; %#ok<AGROW>
                            rows(end+1,:) = {sprintf('sub-%04d', sid), site, dx, split, age, sex, meanFD}; %#ok<AGROW>
                        end
                    end
                end
            end

            subjectsTable = cell2table(rows, 'VariableNames', ...
                {'subject_id','site','diagnosis','split','age','sex','mean_fd'});
            boldTimeseries = cat(3, tsList{:});          % R x nTimepoints x nSubj
            boldTimeseries = permute(boldTimeseries, [3 1 2]); % nSubj x R x nTimepoints
        end


        function [alff, falff] = computeALFFfALFF(roiTimeseries, TR, band)
            % roiTimeseries: R x nTimepoints
            % ALFF = sqrt(power in [band(1), band(2)] Hz), STANDARDIZED by
            % dividing by the whole-brain (across-ROI) mean ALFF for this
            % subject/window -- standard practice (Zang et al., 2007,
            % "mALFF") needed to remove scanner-gain/coil-sensitivity
            % differences that otherwise dominate cross-subject ALFF
            % comparisons. Without this step, raw ALFF magnitude
            % differences between subjects (unrelated to real neural
            % signal) swamp the region-specific signal -- confirmed via
            % diagnoseROIOrdering.m showing near-uniform ~0.88 correlation
            % across essentially all ROI pairs regardless of distance,
            % the classic signature of a dominant per-subject scale
            % confound.
            % fALFF = band power / total power (already a ratio, inherently
            % far less sensitive to this issue, but standardized too for
            % consistency with standard practice).
            if nargin < 3, band = [0.01 0.10]; end
            [R, n] = size(roiTimeseries);
            freqs = (0:floor(n/2)) / (n*TR);
            centered = roiTimeseries - mean(roiTimeseries, 2);
            F = fft(centered, [], 2);
            halfN = floor(n/2) + 1;
            power = abs(F(:, 1:halfN)).^2;

            bandMask = freqs >= band(1) & freqs <= band(2);
            bandPower = sum(power(:, bandMask), 2);
            totalPower = sum(power, 2);

            alffRaw = sqrt(bandPower);
            wholeBrainMeanALFF = mean(alffRaw);
            if wholeBrainMeanALFF > 0
                alff = alffRaw / wholeBrainMeanALFF;   % standardized ALFF (mALFF)
            else
                alff = alffRaw;
            end

            falffRaw = zeros(R,1);
            nz = totalPower > 0;
            falffRaw(nz) = bandPower(nz) ./ totalPower(nz);
            wholeBrainMeanFALFF = mean(falffRaw);
            if wholeBrainMeanFALFF > 0
                falff = falffRaw / wholeBrainMeanFALFF;
            else
                falff = falffRaw;
            end
        end


        function dynFeat = computeDynamicALFFfALFF(roiTimeseries, TR, windowLen, step, band)
            % Returns dynFeat: T x R x 2  ([...,1]=dALFF, [...,2]=dfALFF)
            % windowLen, step in NUMBER OF VOLUMES -- set to your real L
            % and step (Reviewer 1 #17); defaults below are placeholders.
            if nargin < 5, band = [0.01 0.10]; end
            [R, n] = size(roiTimeseries);
            starts = 1:step:(n - windowLen + 1);
            T = numel(starts);
            dynFeat = zeros(T, R, 2);
            for i = 1:T
                s = starts(i);
                window = roiTimeseries(:, s:s+windowLen-1);
                [a, f] = DataPipeline.computeALFFfALFF(window, TR, band);
                dynFeat(i, :, 1) = a;
                dynFeat(i, :, 2) = f;
            end
        end


        function [staticFeats, dynFeatsCell] = buildFeatureDataset(boldTimeseries, TR, windowLen, step, band)
            % boldTimeseries: nSubj x R x nTimepoints (may be a cell array
            % if subjects have different nTimepoints -- see
            % runFeatureExtraction.m for the real-data usage pattern)
            % staticFeats: nSubj x 2R
            % dynFeatsCell: nSubj x 1 cell array, each cell T_i x R x 2
            % (T_i varies by subject -- no truncation to a common length)
            if nargin < 2, TR = 2.0; end
            if nargin < 3, windowLen = 30; end
            if nargin < 4, step = 5; end
            if nargin < 5, band = [0.01 0.10]; end

            [nSubj, R, ~] = size(boldTimeseries);
            staticFeats = zeros(nSubj, 2*R);
            dynFeatsCell = cell(nSubj, 1);
            for i = 1:nSubj
                roiTs = squeeze(boldTimeseries(i, :, :));
                [a, f] = DataPipeline.computeALFFfALFF(roiTs, TR, band);
                staticFeats(i, :) = [a; f]';
                dynFeatsCell{i} = DataPipeline.computeDynamicALFFfALFF(roiTs, TR, windowLen, step, band);
            end
        end


        function seqCell = formatForCNNSequence(dynFeatsCell)
            % For CNN-LSTM / CNN-TCN (sequenceFoldingLayer expects a cell
            % array, one cell per observation, each R x 1 x 2 x T_i).
            % Input: cell array, one cell per subject, each T_i x R x C
            % (T_i may vary by subject -- variable-length sequences are
            % natively supported by MATLAB's trainNetwork via cell-array
            % input; no truncation/padding needed here).
            nSubj = numel(dynFeatsCell);
            seqCell = cell(nSubj, 1);
            for i = 1:nSubj
                x = dynFeatsCell{i};                     % T_i x R x C
                [T, R, C] = size(x);
                x = permute(x, [2 3 1]);                 % R x C x T_i
                x = reshape(x, [R, 1, C, T]);             % R x 1 x C x T_i
                seqCell{i} = x;
            end
        end


        function seqCell = formatForFlatSequence(dynFeatsCell)
            % For standalone LSTM/TCN (each window flattened to 2R,
            % variable-length sequence of T_i windows): cell array, each
            % cell 2R x T_i.
            nSubj = numel(dynFeatsCell);
            seqCell = cell(nSubj, 1);
            for i = 1:nSubj
                x = dynFeatsCell{i};                     % T_i x R x C
                [T, R, C] = size(x);
                x = reshape(x, [T, R*C])';                 % (R*C) x T_i
                seqCell{i} = x;
            end
        end


        function [imgArray, maxT] = formatForStandaloneCNN(dynFeatsCell, maxT)
            % For the standalone CNN baseline ONLY: this architecture
            % uses imageInputLayer, which requires a FIXED size across
            % the whole batch -- unlike the sequence-based models, it
            % cannot natively handle variable-length input. Shorter
            % subjects are zero-padded (along the time dimension) up to
            % maxT. This is an approximation (zero-padding, not a true
            % mask) specific to this one baseline architecture; document
            % this explicitly if reporting standalone CNN results
            % alongside the sequence-based models, which use each
            % subject's real, unpadded length.
            %
            % If maxT is not supplied, uses the longest sequence present
            % in dynFeatsCell.
            nSubj = numel(dynFeatsCell);
            [~, R, C] = size(dynFeatsCell{1});
            if nargin < 2 || isempty(maxT)
                maxT = max(cellfun(@(x) size(x,1), dynFeatsCell));
            end
            imgArray = zeros(R, maxT, C, nSubj);
            for i = 1:nSubj
                x = dynFeatsCell{i};                     % T_i x R x C
                T_i = size(x, 1);
                xPerm = permute(x, [2 1 3]);              % R x T_i x C
                Tuse = min(T_i, maxT);
                imgArray(:, 1:Tuse, :, i) = xPerm(:, 1:Tuse, :);
                % remaining columns (Tuse+1:maxT) stay zero (padding)
            end
        end

    end
end
