import { state } from '../../state/index.js';
import { copyToClipboard, sendGenParamsToWorkflow, showToast } from '../../utils/uiHelpers.js';
import { translate } from '../../utils/i18nHelpers.js';
import { createSelectDropdown } from './SelectDropdown.js';
import { escapeAttribute, escapeHtml } from './utils.js';

const DEFAULT_CUSTOM = {
    steps: 20,
    cfg: 7,
    sampler: 'euler',
    scheduler: 'normal',
};
const FIELDS = ['steps', 'cfg', 'sampler', 'scheduler'];
const TRIGGER_FIELDS = [
    {
        key: 'trigger_words',
        variant: 'positive',
        labelKey: 'positiveTriggerWords',
        labelFallback: 'Positive Trigger Words',
        placeholderKey: 'positiveTriggerWordsPlaceholder',
        placeholderFallback: 'Type positive trigger words and press Enter...',
        addKey: 'addPositiveTriggerWord',
        addFallback: 'Add positive trigger word',
    },
    {
        key: 'negative_trigger_words',
        variant: 'negative',
        labelKey: 'negativeTriggerWords',
        labelFallback: 'Negative Trigger Words',
        placeholderKey: 'negativeTriggerWordsPlaceholder',
        placeholderFallback: 'Type negative trigger words and press Enter...',
        addKey: 'addNegativeTriggerWord',
        addFallback: 'Add negative trigger word',
    },
];
const NUMERIC_FIELDS = new Set(['steps', 'cfg']);
const MAX_WORDS_PER_TRIGGER_GROUP = 500;
const MAX_TRIGGER_WORD_GROUPS = 100;
const TRIGGER_WORD_CLICK_DELAY_MS = 220;
const SAMPLER_OPTIONS = [
    'euler', 'euler_cfg_pp', 'euler_ancestral', 'euler_ancestral_cfg_pp',
    'heun', 'heunpp2', 'exp_heun_2_x0', 'exp_heun_2_x0_sde', 'dpm_2',
    'dpm_2_ancestral', 'lms', 'dpm_fast', 'dpm_adaptive', 'dpmpp_2s_ancestral',
    'dpmpp_2s_ancestral_cfg_pp', 'dpmpp_sde', 'dpmpp_sde_gpu', 'dpmpp_2m',
    'dpmpp_2m_cfg_pp', 'dpmpp_2m_sde', 'dpmpp_2m_sde_gpu', 'dpmpp_2m_sde_heun',
    'dpmpp_2m_sde_heun_gpu', 'dpmpp_3m_sde', 'dpmpp_3m_sde_gpu', 'ddpm', 'lcm',
    'ipndm', 'ipndm_v', 'deis', 'cfgpp_ud10_ab', 'res_multistep',
    'res_multistep_cfg_pp', 'res_multistep_ancestral', 'res_multistep_ancestral_cfg_pp',
    'gradient_estimation', 'gradient_estimation_cfg_pp', 'er_sde', 'seeds_2',
    'seeds_3', 'sa_solver', 'sa_solver_pece', 'ddim', 'uni_pc', 'uni_pc_bh2',
];
const SCHEDULER_OPTIONS = [
    'simple', 'sgm_uniform', 'karras', 'exponential', 'ddim_uniform', 'beta',
    'normal', 'linear_quadratic', 'kl_optimal',
];
const OPTIONS_ENDPOINT = '/api/lm/checkpoints/sampling-preset-options';
const OVERRIDES_ENDPOINT = '/api/lm/checkpoints/sampling-presets/overrides';

/** Installed sampler/scheduler names; falls back to ComfyUI's stock lists. */
let installedOptionsPromise = null;

function loadInstalledOptions() {
    if (!installedOptionsPromise) {
        installedOptionsPromise = (async () => {
            try {
                const response = await fetch(OPTIONS_ENDPOINT);
                const data = await response.json();
                if (response.ok && data?.success !== false) {
                    const samplers = Array.isArray(data.samplers) ? data.samplers : [];
                    const schedulers = Array.isArray(data.schedulers) ? data.schedulers : [];
                    if (samplers.length || schedulers.length) {
                        return {
                            samplers: samplers.length ? samplers : SAMPLER_OPTIONS,
                            schedulers: schedulers.length ? schedulers : SCHEDULER_OPTIONS,
                        };
                    }
                }
            } catch (error) {
                console.error('Failed to load installed sampling options:', error);
            }
            return { samplers: SAMPLER_OPTIONS, schedulers: SCHEDULER_OPTIONS };
        })();
    }
    return installedOptionsPromise;
}

function t(key, fallback, params = {}) {
    return translate(`modals.model.samplingPresets.${key}`, params, fallback);
}

function hasOverride(overrides, field) {
    return Object.prototype.hasOwnProperty.call(overrides || {}, field);
}

function sameValue(field, left, right) {
    if (NUMERIC_FIELDS.has(field)) {
        return Number(left) === Number(right) && left !== '' && right !== '';
    }
    return String(left ?? '') === String(right ?? '');
}

function normalizeTriggerWord(raw) {
    if (typeof raw !== 'string') return '';
    return raw.trim().replace(/\s+/g, ' ');
}

function normalizeTriggerWords(words) {
    if (!Array.isArray(words)) {
        if (typeof words === 'string') {
            const cleaned = normalizeTriggerWord(words);
            return cleaned ? [cleaned] : [];
        }
        return [];
    }
    const result = [];
    const seen = new Set();
    for (const item of words) {
        const cleaned = normalizeTriggerWord(item);
        if (!cleaned || seen.has(cleaned)) continue;
        seen.add(cleaned);
        result.push(cleaned);
    }
    return result;
}

function sameTriggerWords(left, right) {
    const a = normalizeTriggerWords(left);
    const b = normalizeTriggerWords(right);
    if (a.length !== b.length) return false;
    return a.every((word, index) => word === b[index]);
}

function fieldMarkup(field) {
    const labels = {
        steps: t('steps', 'Steps'),
        cfg: t('cfg', 'CFG'),
        sampler: t('sampler', 'Sampler'),
        scheduler: t('scheduler', 'Scheduler'),
    };
    const numeric = field === 'steps' || field === 'cfg';
    const options = field === 'sampler' ? SAMPLER_OPTIONS : SCHEDULER_OPTIONS;
    const control = numeric
        ? `<input type="number" data-sampling-field="${field}"
            ${field === 'steps' ? 'min="1" step="1"' : 'min="0" step="0.1"'}>`
        : `<select data-sampling-field="${field}" aria-label="${escapeAttribute(labels[field])}">
            ${options.map((value) => `<option value="${value}">${value}</option>`).join('')}
        </select>`;
    return `
        <div class="sampling-preset-field">
            <span class="sampling-preset-field-head">
                <span class="sampling-preset-field-label">${labels[field]}</span>
                <button type="button" class="sampling-presets-icon-btn sampling-preset-restore is-hidden"
                    data-restore-field="${field}"
                    title="${escapeAttribute(t('restoreField', 'Restore inferred value'))}"
                    aria-label="${escapeAttribute(t('restoreField', 'Restore inferred value'))}">
                    <i class="fas fa-rotate-left" aria-hidden="true"></i>
                </button>
            </span>
            ${control}
        </div>`;
}

function setFieldValue(control, value, dropdown = null) {
    const normalized = String(value ?? '');
    if (control.tagName === 'SELECT') {
        for (const option of [...control.options]) {
            if (option.dataset.nonStandard) option.remove();
        }
        if (normalized && ![...control.options].some((option) => option.value === normalized)) {
            const option = control.ownerDocument.createElement('option');
            option.value = normalized;
            option.textContent = normalized;
            option.dataset.nonStandard = 'true';
            control.appendChild(option);
        }
    }
    if (dropdown) {
        dropdown.setValue(normalized);
    } else {
        control.value = normalized;
    }
}

function replaceSelectOptions(select, values) {
    if (!select || select.tagName !== 'SELECT' || !values?.length) return;
    const current = select.value;
    const keepNonStandard = [...select.options]
        .filter((option) => option.dataset.nonStandard)
        .map((option) => option.value);
    select.innerHTML = '';
    for (const value of new Set([...values, ...keepNonStandard])) {
        const option = select.ownerDocument.createElement('option');
        option.value = value;
        option.textContent = value;
        select.appendChild(option);
    }
    if (current && ![...select.options].some((option) => option.value === current)) {
        const option = select.ownerDocument.createElement('option');
        option.value = current;
        option.textContent = current;
        option.dataset.nonStandard = 'true';
        select.appendChild(option);
    }
    select.value = current;
}

function triggerFieldMarkup(config) {
    const label = t(config.labelKey, config.labelFallback);
    const placeholder = t(config.placeholderKey, config.placeholderFallback);
    const addLabel = t(config.addKey, config.addFallback);
    return `
            <div class="sampling-preset-trigger-words sampling-preset-trigger-words--${config.variant}" data-trigger-field="${config.key}">
                <span class="sampling-preset-field-head">
                    <span class="sampling-preset-field-label">${label}</span>
                    <button type="button" class="sampling-presets-icon-btn sampling-preset-restore is-hidden"
                        data-restore-field="${config.key}"
                        title="${escapeAttribute(t('restoreField', 'Restore inferred value'))}"
                        aria-label="${escapeAttribute(t('restoreField', 'Restore inferred value'))}">
                        <i class="fas fa-rotate-left" aria-hidden="true"></i>
                    </button>
                </span>
                <div class="sampling-preset-trigger-tags" data-sampling-trigger-tags="${config.key}"></div>
                <div class="sampling-preset-trigger-add">
                    <input type="text" class="sampling-preset-trigger-input" data-sampling-trigger-input="${config.key}"
                        placeholder="${escapeAttribute(placeholder)}"
                        aria-label="${escapeAttribute(label)}"
                        autocomplete="off" data-1p-ignore data-lpignore="true" data-bwignore data-form-type="other">
                    <button type="button" class="sampling-preset-trigger-add-btn" data-sampling-trigger-add="${config.key}"
                        title="${escapeAttribute(addLabel)}"
                        aria-label="${escapeAttribute(addLabel)}">
                        <i class="fas fa-plus" aria-hidden="true"></i>
                    </button>
                </div>
            </div>`;
}

export function renderSamplingPresetSection() {
    return `
        <div class="info-item full-width sampling-presets-section">
            <div class="sampling-presets-header">
                <label>${t('title', 'Sampling Preset')}</label>
                <div class="sampling-presets-header-actions">
                    <div class="sampling-presets-mode" role="group" aria-label="${t('title', 'Sampling Preset')}">
                        <button type="button" data-preset-mode="recommended" aria-pressed="true">${t('recommended', 'Recommended')}</button>
                        <button type="button" data-preset-mode="custom" aria-pressed="false">${t('custom', 'Custom')}</button>
                    </div>
                    <button type="button" class="sampling-presets-icon-btn is-hidden" data-sampling-restore
                        title="${t('restoreAll', 'Restore inferred values')}" aria-label="${t('restoreAll', 'Restore inferred values')}">
                        <i class="fas fa-rotate-left" aria-hidden="true"></i>
                    </button>
                    <button type="button" class="sampling-presets-icon-btn" data-sampling-send
                        title="${t('send', 'Send Preset to Workflow')}" aria-label="${t('send', 'Send Preset to Workflow')}">
                        <i class="fas fa-paper-plane" aria-hidden="true"></i>
                    </button>
                    <button type="button" class="sampling-presets-action-btn" data-sampling-save>
                        <i class="fas fa-pencil-alt" data-sampling-save-icon aria-hidden="true"></i>
                    </button>
                </div>
            </div>
            <div class="sampling-presets-source" data-sampling-source role="status"></div>
            <div class="sampling-presets-fields">${FIELDS.map(fieldMarkup).join('')}</div>
            ${TRIGGER_FIELDS.map(triggerFieldMarkup).join('')}
        </div>`;
}

export function setupSamplingPresetSection(model, { modalId = 'modelModal' } = {}) {
    const root = document.querySelector(`#${modalId} .sampling-presets-section`);
    if (!root) return null;

    const modeButtons = [...root.querySelectorAll('[data-preset-mode]')];
    const source = root.querySelector('[data-sampling-source]');
    const saveButton = root.querySelector('[data-sampling-save]');
    const saveIcon = root.querySelector('[data-sampling-save-icon]');
    const sendButton = root.querySelector('[data-sampling-send]');
    const restoreAllButton = root.querySelector('[data-sampling-restore]');
    const inputs = Object.fromEntries(
        FIELDS.map((field) => [field, root.querySelector(`[data-sampling-field="${field}"]`)]),
    );
    const restoreButtons = Object.fromEntries(
        FIELDS.map((field) => [field, root.querySelector(`[data-restore-field="${field}"]`)]),
    );
    const triggerControls = Object.fromEntries(
        TRIGGER_FIELDS.map(({ key }) => [
            key,
            {
                restoreButton: root.querySelector(`[data-restore-field="${key}"]`),
                tagsContainer: root.querySelector(`[data-sampling-trigger-tags="${key}"]`),
                input: root.querySelector(`[data-sampling-trigger-input="${key}"]`),
                addButton: root.querySelector(`[data-sampling-trigger-add="${key}"]`),
            },
        ]),
    );
    const dropdowns = Object.fromEntries(
        FIELDS
            .filter((field) => inputs[field]?.tagName === 'SELECT')
            .map((field) => [field, createSelectDropdown(inputs[field])])
            .filter(([, dropdown]) => Boolean(dropdown)),
    );
    let selectedMode = 'recommended';
    let recommended = {
        values: {},
        inferred: {},
        overrides: {},
        status: 'no_metadata',
        example_count: 0,
        examples_with_metadata: 0,
    };
    let custom = model.sampling_presets?.custom || null;
    let customDraft = null;
    let recommendedDraft = null;
    let dirty = false;
    let loading = false;
    let saving = false;
    let saveFeedback = null;
    let saveFeedbackTimer = null;
    let loadFailed = false;
    let destroyed = false;
    let editingTrigger = null;
    let copyTimers = new Set();
    let suppressAutoSave = false;

    const clearCopyTimers = () => {
        for (const timer of copyTimers) {
            clearTimeout(timer);
        }
        copyTimers.clear();
    };

    const customValues = () => {
        if (custom && !dirty) return custom;
        if (!customDraft) {
            const base = { ...DEFAULT_CUSTOM, ...(recommended.values || {}), ...(custom || {}) };
            customDraft = {
                ...base,
                trigger_words: normalizeTriggerWords(base.trigger_words),
                negative_trigger_words: normalizeTriggerWords(base.negative_trigger_words),
            };
        }
        return customDraft;
    };

    const recommendedValues = () => ({
        ...(recommended.values || {}),
        ...(recommendedDraft || {}),
    });

    const selectedValues = () => (
        selectedMode === 'recommended' ? recommendedValues() : customValues()
    );

    const currentTriggerWords = (fieldKey) => normalizeTriggerWords(selectedValues()[fieldKey]);

    const persistTriggerWordChange = () => {
        if (suppressAutoSave || saving) return;
        if (selectedMode === 'recommended') {
            void saveOverrides(pendingOverrideChanges());
            return;
        }
        void saveCustom();
    };

    const setTriggerWordsDraft = (fieldKey, nextWords, { autoSave = true } = {}) => {
        const normalized = normalizeTriggerWords(nextWords);
        if (selectedMode === 'recommended') {
            recommendedDraft = { ...(recommendedDraft || {}), [fieldKey]: normalized };
        } else {
            customDraft = { ...customValues(), [fieldKey]: normalized };
        }
        dirty = true;
        resetSaveFeedback();
        render();
        if (autoSave) {
            persistTriggerWordChange();
        }
    };

    const overrideCount = () => Object.keys(recommended.overrides || {}).length;

    const pendingOverrideChanges = () => {
        const values = recommendedValues();
        const inferred = recommended.inferred || {};
        const overrides = recommended.overrides || {};
        const changes = {};
        for (const field of FIELDS) {
            const value = values[field];
            if (value === undefined || value === null || value === '') {
                if (hasOverride(overrides, field)) changes[field] = null;
                continue;
            }
            if (sameValue(field, value, inferred[field])) {
                if (hasOverride(overrides, field)) changes[field] = null;
                continue;
            }
            if (!hasOverride(overrides, field) || !sameValue(field, value, overrides[field])) {
                changes[field] = value;
            }
        }
        for (const { key } of TRIGGER_FIELDS) {
            const currentWords = normalizeTriggerWords(values[key]);
            const inferredWords = normalizeTriggerWords(inferred[key]);
            if (sameTriggerWords(currentWords, inferredWords)) {
                if (hasOverride(overrides, key)) {
                    changes[key] = null;
                }
            } else if (
                !hasOverride(overrides, key)
                || !sameTriggerWords(currentWords, overrides[key])
            ) {
                changes[key] = currentWords;
            }
        }
        return changes;
    };

    const samplingPayloadValues = () => {
        const values = selectedValues();
        const payload = {};
        for (const field of FIELDS) {
            if (values[field] !== undefined) {
                payload[field] = values[field];
            }
        }
        return payload;
    };

    const validateTriggerWord = (word, existingWords, ignoreIndex = -1) => {
        if (word.split(/\s+/).length > MAX_WORDS_PER_TRIGGER_GROUP) {
            showToast('toast.triggerWords.tooLong', {}, 'error', 'Trigger word is too long');
            return false;
        }
        const duplicate = existingWords.some(
            (existing, index) => index !== ignoreIndex && existing === word,
        );
        if (duplicate) {
            showToast('toast.triggerWords.alreadyExists', {}, 'error', 'Trigger word already exists');
            return false;
        }
        return true;
    };

    const commitActiveTriggerEdit = () => {
        const editor = root.querySelector('.sampling-preset-trigger-edit');
        if (editor) {
            editor.dispatchEvent(new FocusEvent('blur'));
        }
    };

    const commitPendingTriggerChanges = () => {
        suppressAutoSave = true;
        try {
            commitActiveTriggerEdit();
            for (const { key } of TRIGGER_FIELDS) {
                const input = triggerControls[key]?.input;
                if (input && normalizeTriggerWord(input.value)) {
                    const added = addTriggerWord(key, input.value, { autoSave: false });
                    if (!added) return false;
                    input.value = '';
                }
            }
            return true;
        } finally {
            suppressAutoSave = false;
        }
    };

    const addTriggerWord = (fieldKey, raw, { autoSave = true } = {}) => {
        if (autoSave && (loading || saving)) return false;
        const word = normalizeTriggerWord(raw);
        if (!word) return false;
        const current = currentTriggerWords(fieldKey);
        if (current.length >= MAX_TRIGGER_WORD_GROUPS) {
            showToast('toast.triggerWords.tooMany', {}, 'error', 'Too many trigger words');
            return false;
        }
        if (!validateTriggerWord(word, current)) return false;
        setTriggerWordsDraft(fieldKey, [...current, word], { autoSave });
        return true;
    };

    const removeTriggerWordAt = (fieldKey, index) => {
        if (loading || saving) return;
        const current = currentTriggerWords(fieldKey);
        if (index < 0 || index >= current.length) return;
        const next = current.filter((_, itemIndex) => itemIndex !== index);
        setTriggerWordsDraft(fieldKey, next);
    };

    const startEditTriggerWord = (fieldKey, tag, index, busy) => {
        if (
            busy
            || loading
            || saving
            || (editingTrigger?.fieldKey === fieldKey && editingTrigger?.index === index)
        ) {
            return;
        }
        commitActiveTriggerEdit();
        editingTrigger = { fieldKey, index };

        const words = currentTriggerWords(fieldKey);
        const originalWord = words[index] ?? '';
        const content = tag.querySelector('.sampling-preset-trigger-content');
        if (!content) {
            editingTrigger = null;
            return;
        }

        const rect = tag.getBoundingClientRect();
        if (rect.width > 0) {
            tag.style.setProperty('--trigger-word-edit-width', `${Math.ceil(rect.width)}px`);
        }
        const editor = tag.ownerDocument.createElement('textarea');
        editor.className = 'sampling-preset-trigger-edit';
        editor.rows = 1;
        editor.value = originalWord;
        editor.setAttribute('aria-label', translate('modals.model.triggerWords.editWord', {}, 'Edit trigger word'));

        let finished = false;
        const finish = (shouldCommit) => {
            if (finished) return;
            finished = true;
            editingTrigger = null;
            const nextWord = normalizeTriggerWord(editor.value);
            if (shouldCommit && nextWord && nextWord !== originalWord) {
                const latest = currentTriggerWords(fieldKey);
                if (validateTriggerWord(nextWord, latest, index)) {
                    const updated = [...latest];
                    updated[index] = nextWord;
                    setTriggerWordsDraft(fieldKey, updated);
                    return;
                }
            }
            if (!destroyed && root.isConnected) render();
        };

        editor.addEventListener('click', (event) => event.stopPropagation());
        editor.addEventListener('keydown', (event) => {
            if (event.key === 'Enter') {
                event.preventDefault();
                finish(true);
            } else if (event.key === 'Escape') {
                event.preventDefault();
                finish(false);
            }
        });
        editor.addEventListener('blur', () => finish(true));

        tag.classList.add('is-editing');
        content.style.display = 'none';
        content.after(editor);
        editor.focus();
        editor.select();
    };

    const renderTriggerTags = (fieldKey, words, busy) => {
        const container = triggerControls[fieldKey]?.tagsContainer;
        if (!container) return;
        // Leave an active inline editor alone until commit/cancel.
        if (
            editingTrigger?.fieldKey === fieldKey
            && container.querySelector('.sampling-preset-trigger-edit')
        ) {
            return;
        }
        container.innerHTML = words.map((word, index) => `
            <div class="sampling-preset-trigger-tag" data-trigger-field="${fieldKey}" data-trigger-index="${index}" data-word="${escapeAttribute(word)}"
                title="${escapeAttribute(translate('modals.model.triggerWords.copyOrEditWord', {}, 'Click to copy, double-click to edit'))}">
                <span class="sampling-preset-trigger-content">${escapeHtml(word)}</span>
                <span class="sampling-preset-trigger-copy" aria-hidden="true">
                    <i class="fas fa-copy"></i>
                </span>
                <button type="button" class="sampling-preset-trigger-remove" data-remove-trigger-field="${fieldKey}" data-remove-trigger-index="${index}"
                    title="${escapeAttribute(translate('modals.model.triggerWords.deleteWord', {}, 'Delete trigger word'))}"
                    aria-label="${escapeAttribute(translate('modals.model.triggerWords.deleteWord', {}, 'Delete trigger word'))}"
                    ${busy ? 'disabled' : ''}>
                    <i class="fas fa-times" aria-hidden="true"></i>
                </button>
            </div>`).join('');

        for (const tag of container.querySelectorAll('.sampling-preset-trigger-tag')) {
            const index = Number(tag.dataset.triggerIndex);
            const word = tag.dataset.word || '';
            const removeBtn = tag.querySelector('[data-remove-trigger-index]');
            if (removeBtn) {
                removeBtn.addEventListener('click', (event) => {
                    event.stopPropagation();
                    if (busy) return;
                    removeTriggerWordAt(fieldKey, index);
                });
            }

            let pendingCopy = null;
            tag.addEventListener('click', (event) => {
                if (event.target.closest('.sampling-preset-trigger-remove') || event.target.closest('.sampling-preset-trigger-edit')) {
                    return;
                }
                if (pendingCopy) {
                    clearTimeout(pendingCopy);
                    copyTimers.delete(pendingCopy);
                }
                pendingCopy = setTimeout(() => {
                    copyTimers.delete(pendingCopy);
                    pendingCopy = null;
                    void copyToClipboard(word, 'Trigger word copied');
                }, TRIGGER_WORD_CLICK_DELAY_MS);
                copyTimers.add(pendingCopy);
            });
            tag.addEventListener('dblclick', (event) => {
                if (event.target.closest('.sampling-preset-trigger-remove') || event.target.closest('.sampling-preset-trigger-edit')) {
                    return;
                }
                event.preventDefault();
                event.stopPropagation();
                if (pendingCopy) {
                    clearTimeout(pendingCopy);
                    copyTimers.delete(pendingCopy);
                    pendingCopy = null;
                }
                startEditTriggerWord(fieldKey, tag, index, busy);
            });
        }
    };

    const recommendedStatusText = () => {
        if (loadFailed) return t('loadFailed', 'Failed to load sampling presets');
        const count = recommended.examples_with_metadata || 0;
        let text;
        if (recommended.status === 'available') {
            text = t('inferred', 'Inferred from sampling metadata in {count} example images', { count });
        } else if (recommended.status === 'partial') {
            text = t('inferredPartial', 'Partially inferred from {count} example images; some fields are unavailable', { count });
        } else if (recommended.status === 'no_examples') {
            text = t('noExamples', 'No example images are available for this model');
        } else if (recommended.status === 'no_sampling_metadata') {
            text = t('noSamplingMetadata', 'Example images do not contain sampling parameters');
        } else {
            text = t('noMetadata', 'No model metadata is available to infer a recommended preset');
        }
        if (overrideCount()) {
            text = `${text} · ${t('editedFields', 'Edited fields: {count}', { count: overrideCount() })}`;
        }
        return text;
    };

    const resetSaveFeedback = () => {
        clearTimeout(saveFeedbackTimer);
        saveFeedbackTimer = null;
        saveFeedback = null;
    };

    const showSaveFeedback = (feedback) => {
        resetSaveFeedback();
        saveFeedback = feedback;
        render();
        saveFeedbackTimer = setTimeout(() => {
            saveFeedback = null;
            saveFeedbackTimer = null;
            if (!destroyed && root.isConnected) render();
        }, feedback === 'success' ? 1800 : 2500);
    };

    const syncModelPresets = () => {
        model.sampling_presets = {
            ...(model.sampling_presets || {}),
            overrides: recommended.overrides || {},
        };
        state.virtualScroller?.updateSingleItem?.(model.file_path, {
            sampling_presets: model.sampling_presets,
        });
    };

    const render = () => {
        const isRecommended = selectedMode === 'recommended';
        const busy = loading || saving;
        const values = selectedValues();
        const overrides = recommended.overrides || {};
        const inferred = recommended.inferred || {};

        for (const button of modeButtons) {
            const active = button.dataset.presetMode === selectedMode;
            button.classList.toggle('is-active', active);
            button.setAttribute('aria-pressed', String(active));
        }

        for (const field of FIELDS) {
            // Leave the focused control alone so typing a decimal is not rewritten.
            if (document.activeElement !== inputs[field]) {
                setFieldValue(inputs[field], values[field], dropdowns[field]);
            }
            inputs[field].classList.remove('is-hidden');
            dropdowns[field]?.element.classList.remove('is-hidden');
            if (dropdowns[field]) {
                dropdowns[field].setDisabled(busy);
            } else {
                inputs[field].disabled = busy;
            }

            const overridden = isRecommended && hasOverride(overrides, field);
            const restore = restoreButtons[field];
            restore.classList.toggle('is-hidden', !overridden);
            restore.disabled = busy;
            if (overridden) {
                const previous = inferred[field];
                const label = previous === undefined || previous === null || previous === ''
                    ? t('restoreField', 'Restore inferred value')
                    : t('restoreFieldValue', 'Restore inferred value: {value}', { value: previous });
                restore.title = label;
                restore.setAttribute('aria-label', label);
            }
        }

        clearCopyTimers();
        for (const { key } of TRIGGER_FIELDS) {
            const controls = triggerControls[key];
            renderTriggerTags(key, normalizeTriggerWords(values[key]), busy);
            if (controls.input) controls.input.disabled = busy;
            if (controls.addButton) controls.addButton.disabled = busy;
            if (controls.restoreButton) {
                const triggerOverridden = isRecommended && hasOverride(overrides, key);
                controls.restoreButton.classList.toggle('is-hidden', !triggerOverridden);
                controls.restoreButton.disabled = busy;
                if (triggerOverridden) {
                    const previousWords = normalizeTriggerWords(inferred[key]);
                    const label = previousWords.length
                        ? t('restoreFieldValue', 'Restore inferred value: {value}', { value: previousWords.join(', ') })
                        : t('restoreField', 'Restore inferred value');
                    controls.restoreButton.title = label;
                    controls.restoreButton.setAttribute('aria-label', label);
                }
            }
        }

        source.textContent = isRecommended
            ? recommendedStatusText()
            : custom
                ? t('customSaved', 'Saved in this model\'s metadata')
                : t('customNew', 'Create your own settings for this model');
        source.dataset.status = isRecommended ? recommended.status : 'custom';
        source.title = source.textContent;

        restoreAllButton.classList.toggle('is-hidden', !isRecommended || !overrideCount());
        restoreAllButton.disabled = busy;

        const hasPendingInput = TRIGGER_FIELDS.some(
            ({ key }) => Boolean(triggerControls[key].input && normalizeTriggerWord(triggerControls[key].input.value)),
        );
        const recommendedDirty = isRecommended && (Object.keys(pendingOverrideChanges()).length > 0 || hasPendingInput);
        const isDirty = isRecommended ? recommendedDirty : (dirty || hasPendingInput || !custom);
        saveButton.disabled = busy || !isDirty;
        saveButton.dataset.dirty = (!busy && !saveFeedback && isDirty) ? 'true' : 'false';
        let actionLabel;
        let actionIcon;
        if (saving) {
            actionLabel = t('saving', 'Saving...');
            actionIcon = 'fa-spinner fa-spin';
        } else if (saveFeedback === 'success') {
            actionLabel = isRecommended
                ? t('savedRecommended', 'Recommended settings saved')
                : t('saved', 'Custom preset saved');
            actionIcon = 'fa-check';
        } else if (saveFeedback === 'error') {
            actionLabel = isRecommended
                ? t('saveRecommendedFailed', 'Failed to save recommended settings')
                : t('saveFailed', 'Failed to save custom preset');
            actionIcon = 'fa-triangle-exclamation';
        } else if (isRecommended) {
            actionLabel = t('saveRecommended', 'Save recommended settings');
            actionIcon = 'fa-save';
        } else {
            actionLabel = custom ? t('update', 'Update') : t('saveCustom', 'Save');
            actionIcon = 'fa-save';
        }
        saveIcon.className = `fas ${actionIcon}`;
        saveButton.dataset.state = saving ? 'saving' : saveFeedback || 'idle';
        saveButton.title = actionLabel;
        saveButton.setAttribute('aria-label', actionLabel);

        const hasValues = FIELDS.some((field) => values[field] !== undefined && values[field] !== null && values[field] !== '');
        const standalone = Boolean(state.global?.settings?.standalone_mode);
        sendButton.disabled = busy || standalone || !hasValues;
        sendButton.title = standalone
            ? t('sendStandalone', 'Cannot interact with ComfyUI in standalone mode')
            : hasValues
                ? t('send', 'Send Preset to Workflow')
                : t('sendEmpty', 'No sampling parameters to send');
    };

    const load = async () => {
        loading = true;
        loadFailed = false;
        render();
        try {
            const response = await fetch(
                `/api/lm/checkpoints/sampling-presets?file_path=${encodeURIComponent(model.file_path)}`,
            );
            const data = await response.json();
            if (!response.ok || data.success === false) {
                throw new Error(data.error || t('loadFailed', 'Failed to load sampling presets'));
            }
            if (!root.isConnected) return;
            recommended = data.recommended || recommended;
            recommended.inferred = recommended.inferred || { ...recommended.values };
            recommended.overrides = recommended.overrides || {};
            custom = data.custom || null;
            customDraft = null;
            recommendedDraft = null;
            dirty = false;
        } catch (error) {
            console.error('Failed to load sampling presets:', error);
            loadFailed = true;
            showToast('modals.model.samplingPresets.loadFailed', {}, 'error', 'Failed to load sampling presets');
        } finally {
            loading = false;
            if (!destroyed && root.isConnected) render();
        }
    };

    const applyInstalledOptions = async () => {
        const options = await loadInstalledOptions();
        for (const field of FIELDS) {
            const select = inputs[field];
            if (select?.tagName !== 'SELECT') continue;
            replaceSelectOptions(select, field === 'sampler' ? options.samplers : options.schedulers);
            dropdowns[field]?.refresh?.();
        }
        if (!destroyed && root.isConnected) render();
    };

    const saveCustom = async () => {
        if (!commitPendingTriggerChanges()) return;
        const raw = customValues();
        const preset = {};
        for (const field of FIELDS) {
            preset[field] = raw[field];
        }
        for (const { key } of TRIGGER_FIELDS) {
            const triggerWords = normalizeTriggerWords(raw[key]);
            if (triggerWords.length > 0) {
                preset[key] = triggerWords;
            }
        }
        resetSaveFeedback();
        saving = true;
        render();
        try {
            const response = await fetch('/api/lm/checkpoints/sampling-presets/custom', {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ file_path: model.file_path, preset }),
            });
            const data = await response.json();
            if (!response.ok || data.success === false) {
                throw new Error(data.error || t('saveFailed', 'Failed to save custom preset'));
            }
            custom = data.custom;
            customDraft = null;
            dirty = false;
            model.sampling_presets = {
                ...(model.sampling_presets || {}),
                custom,
            };
            state.virtualScroller?.updateSingleItem?.(model.file_path, {
                sampling_presets: model.sampling_presets,
            });
            showSaveFeedback('success');
        } catch (error) {
            console.error('Failed to save custom sampling preset:', error);
            showSaveFeedback('error');
            showToast('modals.model.samplingPresets.saveFailed', {}, 'error', 'Failed to save custom preset');
        } finally {
            saving = false;
            if (!destroyed && root.isConnected) render();
        }
    };

    const saveOverrides = async (changes, { reset = false } = {}) => {
        if (saving) return;
        if (!reset && (!changes || Object.keys(changes).length === 0)) return;
        resetSaveFeedback();
        saving = true;
        render();
        try {
            const response = await fetch(OVERRIDES_ENDPOINT, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    file_path: model.file_path,
                    ...(reset ? { reset: true } : { overrides: changes }),
                }),
            });
            const data = await response.json();
            if (!response.ok || data.success === false) {
                throw new Error(data.error || t('saveRecommendedFailed', 'Failed to save recommended settings'));
            }
            recommended = data.recommended || recommended;
            recommended.inferred = recommended.inferred || {};
            recommended.overrides = recommended.overrides || {};
            recommendedDraft = null;
            dirty = false;
            syncModelPresets();
            showSaveFeedback('success');
        } catch (error) {
            console.error('Failed to save recommended sampling settings:', error);
            showSaveFeedback('error');
            showToast(
                'modals.model.samplingPresets.saveRecommendedFailed',
                {},
                'error',
                'Failed to save recommended settings',
            );
        } finally {
            saving = false;
            if (!destroyed && root.isConnected) render();
        }
    };

    for (const button of modeButtons) {
        button.addEventListener('click', () => {
            selectedMode = button.dataset.presetMode;
            dirty = false;
            customDraft = null;
            recommendedDraft = null;
            resetSaveFeedback();
            render();
        });
    }

    for (const field of FIELDS) {
        const eventName = NUMERIC_FIELDS.has(field) ? 'input' : 'change';
        inputs[field].addEventListener(eventName, () => {
            const value = NUMERIC_FIELDS.has(field)
                ? Number(inputs[field].value)
                : inputs[field].value;
            if (selectedMode === 'recommended') {
                recommendedDraft = { ...(recommendedDraft || {}), [field]: value };
            } else {
                const values = { ...customValues() };
                values[field] = value;
                customDraft = values;
            }
            dirty = true;
            resetSaveFeedback();
            render();
        });
    }

    for (const field of FIELDS) {
        restoreButtons[field].addEventListener('click', () => {
            if (saving) return;
            void saveOverrides({ [field]: null });
        });
    }

    for (const { key } of TRIGGER_FIELDS) {
        const controls = triggerControls[key];
        if (controls.restoreButton) {
            controls.restoreButton.addEventListener('click', () => {
                if (saving) return;
                void saveOverrides({ [key]: null });
            });
        }
        if (controls.input) {
            controls.input.addEventListener('keydown', (event) => {
                if (event.key === 'Enter') {
                    event.preventDefault();
                    if (saving) return;
                    if (addTriggerWord(key, controls.input.value)) {
                        controls.input.value = '';
                    }
                }
            });
            controls.input.addEventListener('input', () => {
                if (!destroyed && root.isConnected) render();
            });
        }
        if (controls.addButton) {
            controls.addButton.addEventListener('click', () => {
                if (saving || !controls.input) return;
                if (addTriggerWord(key, controls.input.value)) {
                    controls.input.value = '';
                    controls.input.focus();
                }
            });
        }
    }

    restoreAllButton.addEventListener('click', () => {
        if (saving) return;
        void saveOverrides(null, { reset: true });
    });

    saveButton.addEventListener('click', () => {
        if (selectedMode === 'recommended') {
            if (!commitPendingTriggerChanges()) return;
            void saveOverrides(pendingOverrideChanges());
            return;
        }
        void saveCustom();
    });

    sendButton.addEventListener('click', async () => {
        await sendGenParamsToWorkflow(samplingPayloadValues());
    });

    render();
    void applyInstalledOptions();
    void load();
    return {
        load,
        render,
        selectedValues,
        destroy: () => {
            destroyed = true;
            clearTimeout(saveFeedbackTimer);
            saveFeedbackTimer = null;
            clearCopyTimers();
            for (const dropdown of Object.values(dropdowns)) {
                dropdown?.destroy?.();
            }
        },
    };
}
