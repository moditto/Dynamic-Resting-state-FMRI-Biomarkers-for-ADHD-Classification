function reorganizeBIDSforDPARSF(bidsRootDirs, outputDir)
% REORGANIZEBIDSFORDPARSF  Walks BIDS-format ADHD-200 folders
% (sub-XXXX/ses-1/func/*.nii.gz and .../anat/*.nii.gz) and copies files
% into the FunRaw/<id>/ and T1Raw/<id>/ structure DPARSF expects.
%
% bidsRootDirs: cell array of site folder paths, e.g.
%   {'C:\Users\ASUS\Downloads\ADHD200\Peking_1', ...
%    'C:\Users\ASUS\Downloads\ADHD200\Peking_2', ...
%    'C:\Users\ASUS\Downloads\ADHD200\NYU'}
%   (pass every site subfolder you downloaded -- one call handles all of them)
% outputDir: where FunRaw/ and T1Raw/ will be created, e.g.
%   'C:\Users\ASUS\Documents\ADHD200_DPARSF_Input'
%
% Subject folders are named <siteFolderName>_<subjectID> in the output,
% e.g. "Peking_1_sub-7591533", so subjects stay traceable to their site
% (needed later for the site column in your subjects table) and so
% identical subject IDs across different site folders never collide.
%
% Files are COPIED, not moved -- your original BIDS download is untouched.

    if nargin < 2
        error('Usage: reorganizeBIDSforDPARSF(bidsRootDirs, outputDir)');
    end
    if ischar(bidsRootDirs) || isstring(bidsRootDirs)
        bidsRootDirs = {char(bidsRootDirs)};
    end

    funOut = fullfile(outputDir, 'FunRaw');
    t1Out = fullfile(outputDir, 'T1Raw');
    if ~exist(funOut, 'dir'), mkdir(funOut); end
    if ~exist(t1Out, 'dir'), mkdir(t1Out); end

    logRows = {};   % {siteFolder, subjectID, funcFound, anatFound, status}

    for r = 1:numel(bidsRootDirs)
        siteDir = bidsRootDirs{r};
        [~, siteName] = fileparts(siteDir);
        if ~exist(siteDir, 'dir')
            warning('Site folder not found, skipping: %s', siteDir);
            continue
        end

        subDirs = dir(fullfile(siteDir, 'sub-*'));
        subDirs = subDirs([subDirs.isdir]);

        for i = 1:numel(subDirs)
            subID = subDirs(i).name;                       % e.g. "sub-7591533"
            subPath = fullfile(siteDir, subID);
            outID = [siteName '_' subID];                  % e.g. "Peking_1_sub-7591533"

            % find ses-*/func and ses-*/anat (usually just ses-1, but
            % handle multiple sessions defensively -- uses the first
            % session found; flag if more than one exists)
            sesDirs = dir(fullfile(subPath, 'ses-*'));
            sesDirs = sesDirs([sesDirs.isdir]);
            if isempty(sesDirs)
                logRows(end+1,:) = {siteName, subID, false, false, 'no ses-* folder found'}; %#ok<AGROW>
                continue
            end
            if numel(sesDirs) > 1
                warning('%s has multiple sessions (%d) -- using the first (%s). Revisit if you need multi-session handling.', ...
                    outID, numel(sesDirs), sesDirs(1).name);
            end
            sesPath = fullfile(subPath, sesDirs(1).name);

            funcSrc = dir(fullfile(sesPath, 'func', '*.nii*'));
            anatSrc = dir(fullfile(sesPath, 'anat', '*.nii*'));

            funcFound = ~isempty(funcSrc);
            anatFound = ~isempty(anatSrc);

            if funcFound
                destDir = fullfile(funOut, outID);
                if ~exist(destDir, 'dir'), mkdir(destDir); end
                for f = 1:numel(funcSrc)
                    copyfile(fullfile(funcSrc(f).folder, funcSrc(f).name), destDir);
                end
            end
            if anatFound
                destDir = fullfile(t1Out, outID);
                if ~exist(destDir, 'dir'), mkdir(destDir); end
                for f = 1:numel(anatSrc)
                    copyfile(fullfile(anatSrc(f).folder, anatSrc(f).name), destDir);
                end
            end

            if funcFound && anatFound
                status = 'ok';
            elseif ~funcFound && ~anatFound
                status = 'missing both func and anat';
            elseif ~funcFound
                status = 'missing func';
            else
                status = 'missing anat';
            end
            logRows(end+1,:) = {siteName, subID, funcFound, anatFound, status}; %#ok<AGROW>
        end
    end

    logT = cell2table(logRows, 'VariableNames', ...
        {'site','subject_id','func_found','anat_found','status'});
    logPath = fullfile(outputDir, 'reorganize_log.csv');
    writetable(logT, logPath);

    nOK = sum(strcmp(logT.status, 'ok'));
    nProblem = height(logT) - nOK;
    fprintf('Done. %d subjects OK, %d with problems (see %s).\n', nOK, nProblem, logPath);
    fprintf('FunRaw: %s\nT1Raw:  %s\n', funOut, t1Out);

    if nProblem > 0
        fprintf('\nSubjects with problems:\n');
        disp(logT(~strcmp(logT.status, 'ok'), :));
    end
end
