function info = checkToolboxes()
% CHECKTOOLBOXES  Reports which toolboxes this pipeline needs are licensed
% and installed, and recommends a code path.
%
% Usage:
%   info = checkToolboxes();

    info = struct();

    % Deep Learning Toolbox (license name is historically 'Neural_Network_Toolbox')
    info.deepLearning = license('test', 'Neural_Network_Toolbox') && ...
                         ~isempty(ver('nnet'));

    % Statistics and Machine Learning Toolbox
    info.statsML = license('test', 'Statistics_Toolbox') && ...
                    ~isempty(ver('stats'));

    % Signal Processing Toolbox (nice-to-have; we use plain fft() so it's
    % not strictly required, but flagging it in case you want pwelch/bandpower)
    info.signalProc = license('test', 'Signal_Toolbox') && ...
                       ~isempty(ver('signal'));

    fprintf('--- Toolbox check ---\n');
    fprintf('Deep Learning Toolbox : %s\n', tf2str(info.deepLearning));
    fprintf('Statistics & ML Toolbox: %s\n', tf2str(info.statsML));
    fprintf('Signal Processing Tbx  : %s (optional, not required)\n', tf2str(info.signalProc));

    if info.deepLearning
        info.recommendedPath = 'full';
        fprintf(['\n=> Full path available: use Models.buildCNNLSTM / buildCNNTCN / etc.\n' ...
                 '   (real architectures matching Figures 1-5)\n']);
    elseif info.statsML
        info.recommendedPath = 'proxy';
        fprintf(['\n=> Deep Learning Toolbox not found. Falling back to Statistics and\n' ...
                 '   Machine Learning Toolbox proxy models (fitcnet / fitcsvm) so the\n' ...
                 '   evaluation methodology (CV, LOSO, CIs, DeLong, McNemar, etc.) can\n' ...
                 '   still be demonstrated end-to-end. Swap in real Models.* builders\n' ...
                 '   once Deep Learning Toolbox is available for the FINAL numbers you\n' ...
                 '   report in the paper.\n']);
    else
        info.recommendedPath = 'none';
        fprintf(['\n=> Neither Deep Learning Toolbox nor Statistics and Machine Learning\n' ...
                 '   Toolbox detected. Feature extraction (DataPipeline.m) will still run\n' ...
                 '   on plain MATLAB, but no classifier can be trained until at least one\n' ...
                 '   of these toolboxes is available. Check with your IT/license admin --\n' ...
                 '   many university MATLAB licenses include these by default.\n']);
    end
end

function s = tf2str(tf)
    if tf
        s = 'AVAILABLE';
    else
        s = 'not found';
    end
end
