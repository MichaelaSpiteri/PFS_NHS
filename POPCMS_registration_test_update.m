%% ------------------------------------------------------------------------
%  SUIT Registration — Only populate empty output folders (op_num = 1)
%  Rewritten with robust candidate discovery & logging (T2-only; no FLAIR/T1)
% -------------------------------------------------------------------------

% --- Paths (edit if needed) ---
addpath('/Users/michaelaspiteri/Documents/MATLAB/spm12');
addpath('/Users/michaelaspiteri/Documents/MATLAB/spm12/toolbox/suit');
addpath('/Users/michaelaspiteri/Documents/MATLAB/NIfTI_20140122');

base_input_dir     = '/Users/michaelaspiteri/Documents/POPCMS/NIFTI_SAMPLE';
base_output_dir    = '/Users/michaelaspiteri/Documents/POPCMS/NIFTI_SAMPLE_REGISTERED_SUIT';
base_byproduct_dir = '/Users/michaelaspiteri/Documents/POPCMS/NIFTI_SAMPLE_BYPRODUCTS_SUIT';

% recurse into subfolders of each scan folder to find NIfTIs?
RECURSIVE_SEARCH_INPUTS = true;

% --- SUIT / SPM setup ---
spm_get_defaults('segment.tpm', ...
  '/Users/michaelaspiteri/Documents/MATLAB/spm12/toolbox/suit/templates/SUIT.nii');
spm('defaults','FMRI'); spm_jobman('initcfg');
spm_get_defaults('cmdline', true);

if ~exist(base_output_dir,'dir'),    mkdir(base_output_dir);    end
if ~exist(base_byproduct_dir,'dir'), mkdir(base_byproduct_dir); end

% --- Log CSV ---
log_csv = fullfile(base_output_dir, 'registration_log.csv');
fid = fopen(log_csv, 'w');
fprintf(fid, 'Folder,InputFile,Stage,Status,Message,OutNifti,ParamMat,Mask\n');

% --- Iterate scan folders that look like CMS###_op_scan and op=1 ---
scan_dirs = dir(base_input_dir);
scan_dirs = scan_dirs([scan_dirs.isdir]);
scan_dirs = scan_dirs(~ismember({scan_dirs.name},{'.','..'}));
pat = '^(CMS\d{3})_(\d+)_(\d+)(?:$|_)'; % allow trailing suffix after scan number

% -------------------------------
% Regex filters (case-insensitive)
% -------------------------------
% Include only *T2 structural* families
include_regexes = { ...
    '(?i)\bt2(_?w)?\b.*\btse\b', ...                                   % generic T2 TSE
    '(?i)\bt2(_?w)?\b.*\b(space|spc|spcr|spcir|vista|cube|frfse|drive)\b', ... % 3D T2 FSE families
    '(?i)\bt2(_?w)?\b.*\b(propeller|blade|multivane|xprop)\b', ...      % PROPELLER/BLADE
    '(?i)\bt2(_?w)?\b.*\btse\b.*\b(tra|ax|sag|cor)\b', ...              % explicit plane + TSE
    '(?i)\btse2?d1(rr2)?\b' ...                                         % GE/Philips TSE shorthand (often T2)
};

% Exclude anything that is not T2 structural
exclude_regexes = { ...
    % T1 / GRE families
    '(?i)\bt1(_?w)?\b|mpr|mprage|tfl3d|fl3d|vibe|ffe|gre|spgr|tfe|st1w|vst1w', ...
    % FLAIR / inversion recovery (requested exclusion)
    '(?i)\b(tirm|tir|flair|dark[-_ ]?fluid)\b', ...
    % Diffusion & derivatives
    '(?i)\b(dwi|diff|ep2?d|resolve|_b0\b|b[0-9]{3,4}\b|adc|tracew|fa)\b', ...
    % CT & utilities / non-diagnostic
    '(?i)\bct\b|_ct\b|localizer|scout|survey|mip\b|mag\b|pha\b|swi\b' ...
};

% Ranked preference among allowed T2 candidates
priority_regexes = { ...
    '(?i)\bt2(_?w)?\b.*\btse\b.*\b(tra|ax)\b', ...                             % 1) axial/tra T2 TSE
    '(?i)\bt2(_?w)?\b.*\b(space|spc|spcr|spcir|vista|cube|frfse|drive)\b', ... % 2) 3D T2
    '(?i)\bt2(_?w)?\b.*\b(propeller|blade|multivane|xprop)\b', ...             % 3) PROPELLER/BLADE
    '(?i)\bt2(_?w)?\b.*\btse\b.*\b(sag|cor)\b', ...                             % 4) sag/cor T2 TSE
    '(?i)\btse2?d1(rr2)?\b' ...                                                 % 5) GE/Philips TSE shorthand
};

% Helpers to test one base filename
is_included = @(bn) any(cellfun(@(rx) ~isempty(regexp(bn, rx, 'once')), include_regexes));
is_excluded = @(bn) any(cellfun(@(rx) ~isempty(regexp(bn, rx, 'once')), exclude_regexes));

for s = 1:numel(scan_dirs)
    folder_name = scan_dirs(s).name;
    tok = regexp(folder_name, pat, 'tokens', 'once');
    if isempty(tok), continue; end
    pid = tok{1}; op_num = tok{2}; scan_num = tok{3};
    if ~strcmp(op_num,'1'), continue; end  % only op_num = 1

    input_folder     = fullfile(base_input_dir, folder_name);
    output_folder    = fullfile(base_output_dir, folder_name);
    byproduct_folder = fullfile(base_byproduct_dir, folder_name);
    if ~exist(output_folder,'dir'),    mkdir(output_folder);    end
    if ~exist(byproduct_folder,'dir'), mkdir(byproduct_folder); end

    % Skip if already populated with registered NIfTIs
    if folder_has_registered_output(output_folder)
        fprintf('Skipping %s (already registered outputs)\n', folder_name);
        fprintf(fid, '%s,,skip,OK,already_registered,,,\n', folder_name);
        continue;
    end

    % ---- discover nii files in this scan folder ----
    if RECURSIVE_SEARCH_INPUTS
        cand = list_nii_recursive(input_folder);
    else
        cand = list_nii(input_folder);
    end

    % de-duplicate .nii + .nii.gz pairs (prefer .nii.gz)
    cand = dedupe_nii_pairs(cand);

    % ---- apply T2-only filtering (regex) ----
    keep = false(size(cand));
    pri  = inf(size(cand));
    for k = 1:numel(cand)
        bn = basename_lower(cand{k});
        if is_included(bn) && ~is_excluded(bn)
            % Guard: if plain GE "se2d1*" (not "tse2d1*"), only keep if 't2' also appears
            if ~isempty(regexp(bn,'(?i)\bse2?d1', 'once')) && isempty(regexp(bn,'(?i)\bt2\b','once'))
                continue; % skip ambiguous plain SE
            end
            keep(k) = true;
            % assign priority rank
            ranks = cellfun(@(rx) ~isempty(regexp(bn, rx, 'once')), priority_regexes);
            if any(ranks)
                pri(k) = find(ranks, 1, 'first');
            else
                pri(k) = numel(priority_regexes) + 1;
            end
        end
    end

    cand = cand(keep);
    pri  = pri(keep);

    % Sort by priority then shorter name (often cleaner)
    if ~isempty(cand)
        [~, ord] = sortrows([pri(:), cellfun(@numel, cand(:))]);
        cand = cand(ord);
        pri  = pri(ord);
    end

    fprintf(' [%s] T2 candidates (post filter, no FLAIR/T1): %d\n', folder_name, numel(cand));
    for ci_dbg = 1:min(4, numel(cand))
        fprintf('    [%d] p=%d  %s\n', ci_dbg, pri(ci_dbg), cand{ci_dbg});
    end

    if isempty(cand)
        fprintf(fid, '%s,,discover,SKIP,no_T2_candidate_after_filter,,,\n', folder_name);
        continue;
    end

    % Try candidates until one succeeds
    registered_ok = false;
    for ci = 1:numel(cand)
        in_path = cand{ci};
        try
            % 1) force single volume (handles .nii.gz)
            [single_path, cleanup_list] = make_single_volume(in_path);
            fprintf(fid, '%s,%s,single_volume,OK,,%s,,\n', folder_name, in_path, single_path);

            % 2) reslice to 1mm iso into BYPRODUCT folder
            [~, n0, ~] = fileparts(single_path); % n0 begins with 'single_'
            res_path = fullfile(byproduct_folder, ['res_' n0 '.nii']);
            reslice_nii(single_path, res_path, [1 1 1]);
            assert(file_exists(res_path), 'reslice_nii produced no file: %s', res_path);
            fprintf(fid, '%s,%s,reslice,OK,,%s,,\n', folder_name, in_path, res_path);

            % 3) SUIT isolate/seg (outputs: c_res_*.nii and c_res_*_pcereb.nii)
            suit_isolate_seg({res_path});
            crop_img = fullfile(byproduct_folder, ['c_' 'res_' n0 '.nii']);
            mask_img = fullfile(byproduct_folder, ['c_' 'res_' n0 '_pcereb.nii']);
            assert(file_exists(crop_img), 'isolate missing crop: %s', crop_img);
            assert(file_exists(mask_img), 'isolate missing mask: %s', mask_img);
            fprintf(fid, '%s,%s,isolate,OK,,,%s,%s\n', folder_name, in_path, '', mask_img);

            % 4) SUIT normalize (produces mc_res_*_snc.mat)
            suit_normalize(crop_img, 'mask', mask_img);
            param_mat = fullfile(byproduct_folder, ['mc_' 'res_' n0 '_snc.mat']);
            assert(file_exists(param_mat), 'normalize missing mat: %s', param_mat);
            fprintf(fid, '%s,%s,normalize,OK,,,%s,%s\n', folder_name, in_path, param_mat, mask_img);

            % 5) SUIT reslice to OUTPUT folder (final registered NIfTI)
            out_nifti = fullfile(output_folder, [n0 '.nii']); % final: single_<orig>.nii
            suit_reslice(res_path, param_mat, 'mask', mask_img, 'outfilename', out_nifti);
            assert(file_exists(out_nifti), 'reslice_out produced no file: %s', out_nifti);
            fprintf(fid, '%s,%s,reslice_out,OK,,%s,%s,%s\n', folder_name, in_path, out_nifti, param_mat, mask_img);

            registered_ok = true;
            % (Optional) cleanup intermediates:
            % for cii = 1:numel(cleanup_list)
            %     if exist(cleanup_list{cii},'file'), delete(cleanup_list{cii}); end
            % end
            break;

        catch ME
            % Log failure for this candidate and try the next one
            fprintf(2, '  FAILED [%s]\n    -> %s\n', in_path, ME.message);
            fprintf(fid, '%s,%s,fail,ERR,%s,,,\n', folder_name, in_path, strrep(ME.message, ',', ';'));
        end
    end

    if ~registered_ok
        fprintf('  No candidate succeeded for %s\n', folder_name);
        fprintf(fid, '%s,,final,SKIP,no_successful_candidate,,,\n', folder_name);
    end
end

fclose(fid);
fprintf('Wrote log to %s\n', log_csv);

%% =======================
%  Local helper functions
%  (MATLAB allows functions after scripts)
%  =======================

function files = list_nii(folder)
    d = dir(folder);
    files = {};
    for k = 1:numel(d)
        if d(k).isdir, continue; end
        fn = d(k).name;
        if endsWith(lower(fn),'.nii') || endsWith(lower(fn),'.nii.gz')
            files{end+1} = fullfile(folder, fn); %#ok<AGROW>
        end
    end
end

function files = list_nii_recursive(folder)
    dd = dir(folder);
    files = {};
    for k = 1:numel(dd)
        if dd(k).isdir
            nm = dd(k).name;
            if strcmp(nm,'.') || strcmp(nm,'..'), continue; end
            subf = fullfile(folder, nm);
            subfiles = list_nii_recursive(subf);
            files = [files, subfiles]; %#ok<AGROW>
        else
            fn = dd(k).name;
            if endsWith(lower(fn),'.nii') || endsWith(lower(fn),'.nii.gz')
                files{end+1} = fullfile(folder, fn); %#ok<AGROW>
            end
        end
    end
end

function out = dedupe_nii_pairs(files_in)
    % collapse .nii/.nii.gz pairs to one entry (prefer .nii.gz)
    map = containers.Map();
    for i = 1:numel(files_in)
        f = files_in{i};
        [p,n,e] = fileparts(f);
        if strcmpi(e,'.gz')
            [~, n2, ~] = fileparts(n);     % strip .nii
            key = fullfile(p, n2);         % base w/out .gz
            if ~isKey(map, key) || endsWith(map(key), '.nii')
                map(key) = f;              % prefer .nii.gz
            end
        else
            key = fullfile(p, n);
            if ~isKey(map, key)
                map(key) = f;
            end
        end
    end
    out = values(map);
end

function base = basename_lower(f)
    [~, name, ext] = fileparts(f);   % for .nii.gz ext='.gz' and name='something.nii'
    if strcmpi(ext,'.gz')
        [~, name2, ext2] = fileparts(name); % name2='something', ext2='.nii'
        base = lower([name2 ext2 '.gz']);   % 'something.nii.gz'
    else
        base = lower([name ext]);           % 'something.nii'
    end
end

function name = basefile(f)
    [~, n, e] = fileparts(f);
    if strcmpi(e,'.gz')
        [~, n2, e2] = fileparts(n);
        name = [n2 e2 '.gz'];   % e.g., '13_tse2d1rs17.nii.gz'
    else
        name = [n e];
    end
end

function tf = folder_has_registered_output(out_folder)
    nii  = dir(fullfile(out_folder,'*.nii'));
    niigz= dir(fullfile(out_folder,'*.nii.gz'));
    tf = (~isempty(nii) || ~isempty(niigz));
end

function [V1_path, cleanup_list] = make_single_volume(in_path)
    cleanup_list = {};
    [p, n, e] = fileparts(in_path);   % .gz → e='.gz', n='file.nii'
    if strcmpi(e,'.gz')
        gunzip(in_path, p);
        in_path = fullfile(p, n);     % now the .nii path
        cleanup_list{end+1} = in_path;
        [p, n, e] = fileparts(in_path);
    end
    assert(strcmpi(e,'.nii'), 'Expected .nii after unzip: %s', in_path);
    V = spm_vol(in_path);
    idx = max(1, round(numel(V)/2));  % pick middle volume (often cleaner than first)
    Y = spm_read_vols(V(idx));
    single_path = fullfile(p, ['single_' n e]);
    V1 = V(idx); V1.fname = single_path;
    spm_write_vol(V1, Y);
    cleanup_list{end+1} = single_path;
    V1_path = single_path;
end

function ok = file_exists(p)
    ok = exist(p,'file') == 2;
end
