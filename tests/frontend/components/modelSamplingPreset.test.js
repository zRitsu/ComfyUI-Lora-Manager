import { beforeEach, describe, expect, it, vi } from 'vitest';

const {
  MODULE,
  APP_MODULE,
  API_MODULE,
  UTILS_MODULE,
  app,
  api,
  registerExtension,
} = vi.hoisted(() => ({
  MODULE: new URL('../../../web/comfyui/model_sampling_preset.js', import.meta.url).pathname,
  APP_MODULE: new URL('../../../scripts/app.js', import.meta.url).pathname,
  API_MODULE: new URL('../../../scripts/api.js', import.meta.url).pathname,
  UTILS_MODULE: new URL('../../../web/comfyui/utils.js', import.meta.url).pathname,
  app: { extensionManager: { toast: { add: vi.fn() } }, graph: {} },
  api: { fetchApi: vi.fn(), addEventListener: vi.fn(), dispatchEvent: vi.fn() },
  registerExtension: vi.fn(),
}));

vi.mock(APP_MODULE, () => ({ app: { ...app, registerExtension } }));
vi.mock(API_MODULE, () => ({ api }));
vi.mock(UTILS_MODULE, () => ({
  getAllGraphNodes: vi.fn(() => globalThis.__samplingNodes || []),
  getConnectedTriggerToggleNodes: vi.fn(() => globalThis.__connectedToggleNodes || []),
  getLinkFromGraph: vi.fn((graph, linkId) => graph?.links?.[linkId] || null),
  getNodeReference: vi.fn((node) => node ? { node_id: node.id, graph_id: node.graph?.id ?? 'root' } : null),
  getWidgetByName: vi.fn((node, name) => node.widgets?.find((widget) => widget.name === name) || null),
}));

function widget(name, value, options = {}) {
  return { name, value, callback: null, options };
}

function makeGraph() {
  const loader = {
    id: 1,
    comfyClass: 'Checkpoint Loader (LoraManager)',
    inputs: [],
    widgets: [widget('ckpt_name', 'folder/model.safetensors')],
  };
  const sampling = {
    id: 2,
    comfyClass: 'Model Sampling Preset (LoraManager)',
    inputs: [{ name: 'model', type: 'MODEL', link: 99 }],
    widgets: [
      widget('preset', 'recommended'),
      widget('steps', 20),
      widget('cfg', 7),
      widget('sampler_name', 'euler', { values: ['euler', 'er_sde', 'dpmpp_2m'] }),
      widget('scheduler', 'normal', { values: ['normal', 'beta'] }),
      widget('positive_trigger_words', ''),
      widget('negative_trigger_words', ''),
    ],
    addWidget: vi.fn(() => ({ serialize: true })),
    setDirtyCanvas: vi.fn(),
  };
  const graph = {
    links: { 99: { origin_id: 1 } },
    getNodeById: (id) => id === 1 ? loader : sampling,
  };
  loader.graph = graph;
  sampling.graph = graph;
  globalThis.__samplingNodes = [{ node: sampling, graph }];
  return { loader, sampling, graph };
}

describe('model sampling preset frontend', () => {
  let extension;
  let registeredExtension;
  let resolveSourceModelName;
  let applySelectedPreset;

  beforeEach(async () => {
    registeredExtension ||= registerExtension.mock.calls[0]?.[0];
    vi.clearAllMocks();
    delete globalThis.__samplingNodes;
    delete globalThis.__connectedToggleNodes;
    ({ resolveSourceModelName, applySelectedPreset } = await import(MODULE));
    registeredExtension ||= registerExtension.mock.calls[0]?.[0];
    extension = registeredExtension;
  });

  it('resolves the model name from the upstream loader widget', () => {
    const { sampling } = makeGraph();
    expect(resolveSourceModelName(sampling)).toBe('folder/model.safetensors');
  });

  it('does not treat a randomized loader selection as a fixed model', () => {
    const { loader, sampling } = makeGraph();
    loader.widgets.push(widget('control_after_generate', 'randomize'));
    expect(resolveSourceModelName(sampling)).toBe('');
  });

  it('fills available fields from the selected recommended preset', async () => {
    const { sampling } = makeGraph();
    api.fetchApi.mockResolvedValue({
      ok: true,
      json: async () => ({
        success: true,
        recommended: { values: { steps: 8, cfg: 1 } },
        custom: null,
      }),
    });

    await applySelectedPreset(sampling);

    expect(sampling.widgets.find((item) => item.name === 'steps').value).toBe(8);
    expect(sampling.widgets.find((item) => item.name === 'cfg').value).toBe(1);
    expect(sampling.widgets.find((item) => item.name === 'sampler_name').value).toBe('euler');
    expect(sampling.widgets.find((item) => item.name === 'scheduler').value).toBe('normal');
  });

  it('mirrors executed values only while a dynamic preset is selected', () => {
    const { sampling } = makeGraph();
    extension.setup();
    const listener = api.addEventListener.mock.calls.find(
      ([name]) => name === 'lm_model_sampling_preset'
    )[1];
    const event = {
      detail: {
        id: 2,
        file_path: '/models/folder/model.safetensors',
        model_name: 'folder/model.safetensors',
        values: { steps: 8, cfg: 1, sampler_name: 'er_sde', scheduler: 'beta' },
      },
    };

    listener(event);
    expect(sampling.widgets.find((item) => item.name === 'steps').value).toBe(8);
    expect(sampling.__lmLastSamplingExecution.file_path).toBe('/models/folder/model.safetensors');

    sampling.widgets.find((item) => item.name === 'preset').value = 'manual';
    sampling.widgets.find((item) => item.name === 'steps').value = 12;
    listener(event);
    expect(sampling.widgets.find((item) => item.name === 'steps').value).toBe(12);
  });

  it('shows immediate busy feedback and a temporary Saved label without a success toast', async () => {
    const { sampling } = makeGraph();
    function NodeType() {}
    extension.beforeRegisterNodeDef(NodeType, { name: sampling.comfyClass });
    NodeType.prototype.onNodeCreated.call(sampling);
    sampling.widgets.find((item) => item.name === 'preset').value = 'custom';
    const saveCallback = sampling.addWidget.mock.calls[0][3];
    let resolveRequest;
    api.fetchApi.mockReturnValue(new Promise((resolve) => { resolveRequest = resolve; }));

    saveCallback();
    expect(sampling.__lmSamplingSaveButton.label).toBe('Saving…');
    expect(sampling.__lmSamplingSaveButton.disabled).toBe(true);
    expect(sampling.__lmSamplingSaveButton.options.disabled).toBe(true);

    resolveRequest({
      ok: true,
      json: async () => ({ success: true, name: 'folder/model.safetensors' }),
    });
    await vi.waitFor(() => expect(sampling.__lmSamplingSaveButton.label).toBe('✓ Saved'));
    expect(app.extensionManager.toast.add).not.toHaveBeenCalled();
    sampling.onRemoved();
  });

  it('shows Save Failed and keeps the detailed error toast on failure', async () => {
    const { sampling } = makeGraph();
    function NodeType() {}
    extension.beforeRegisterNodeDef(NodeType, { name: sampling.comfyClass });
    NodeType.prototype.onNodeCreated.call(sampling);
    sampling.widgets.find((item) => item.name === 'preset').value = 'custom';
    const saveCallback = sampling.addWidget.mock.calls[0][3];
    api.fetchApi.mockResolvedValue({
      ok: false,
      json: async () => ({ success: false, error: 'Model is ambiguous' }),
    });

    saveCallback();

    await vi.waitFor(() => expect(sampling.__lmSamplingSaveButton.label).toBe('Save Failed'));
    expect(app.extensionManager.toast.add).toHaveBeenCalledWith(expect.objectContaining({
      severity: 'error',
      detail: 'Model is ambiguous',
    }));
    sampling.onRemoved();
  });

  it('keeps save-button pointer events from bubbling into node selection', () => {
    const { sampling } = makeGraph();
    function NodeType() {}
    extension.beforeRegisterNodeDef(NodeType, { name: sampling.comfyClass });
    NodeType.prototype.onNodeCreated.call(sampling);
    const saveButton = sampling.__lmSamplingSaveButton;
    const event = { preventDefault: vi.fn(), stopPropagation: vi.fn() };
    const canvas = { setDirty: vi.fn(), processSelect: vi.fn() };
    const pointer = {};

    saveButton.options.onPointerdown(event);
    expect(event.stopPropagation).toHaveBeenCalledTimes(1);
    expect(saveButton.onPointerDown(pointer, sampling, canvas)).toBe(true);

    saveButton.disabled = true;
    pointer.onClick(event);
    expect(event.preventDefault).toHaveBeenCalledTimes(1);
    expect(event.stopPropagation).toHaveBeenCalledTimes(2);
    expect(canvas.processSelect).not.toHaveBeenCalled();
    expect(api.fetchApi).not.toHaveBeenCalled();
    sampling.onRemoved();
  });

  it('stores a recommended edit as an override instead of switching preset mode', async () => {
    vi.useFakeTimers();
    const { sampling } = makeGraph();
    function NodeType() {}
    extension.beforeRegisterNodeDef(NodeType, { name: sampling.comfyClass });
    NodeType.prototype.onNodeCreated.call(sampling);
    api.fetchApi.mockResolvedValue({
      ok: true,
      json: async () => ({
        success: true,
        recommended: { overrides: { steps: 25 } },
        custom: null,
      }),
    });

    const steps = sampling.widgets.find((item) => item.name === 'steps');
    steps.callback(25);
    const cfg = sampling.widgets.find((item) => item.name === 'cfg');
    cfg.callback(2.5);
    expect(sampling.widgets.find((item) => item.name === 'preset').value).toBe('recommended');

    await vi.advanceTimersByTimeAsync(600);

    const [url, options] = api.fetchApi.mock.calls[0];
    expect(url).toBe('/api/lm/checkpoints/sampling-presets/overrides');
    expect(options.method).toBe('PUT');
    expect(JSON.parse(options.body)).toEqual({
      name: 'folder/model.safetensors',
      overrides: { steps: 25, cfg: 2.5 },
    });
    expect(sampling.__lmSamplingOverrides).toEqual({ steps: 25, cfg: 2.5 });
    expect(sampling.__lmSamplingSaveButton.label).toBe('✓ Updated');
    expect(sampling.__lmSamplingSaveButton.disabled).toBe(true);

    await vi.advanceTimersByTimeAsync(1800);
    expect(sampling.__lmSamplingSaveButton.label).toBe('Restore recommended');
    expect(sampling.__lmSamplingSaveButton.disabled).toBe(false);
    sampling.onRemoved();
    vi.useRealTimers();
  });

  it('keeps the widget values and reports a model without a recommendation', async () => {
    const { sampling } = makeGraph();
    function NodeType() {}
    extension.beforeRegisterNodeDef(NodeType, { name: sampling.comfyClass });
    NodeType.prototype.onNodeCreated.call(sampling);
    api.fetchApi.mockResolvedValue({
      ok: true,
      json: async () => ({
        success: true,
        recommended: { values: {}, overrides: {} },
        custom: null,
      }),
    });

    await applySelectedPreset(sampling);

    expect(sampling.widgets.find((item) => item.name === 'steps').value).toBe(20);
    expect(sampling.__lmSamplingStatusWidget.value).toContain(
      'No recommended sampling preset',
    );
    sampling.onRemoved();
  });

  it('never writes an uninstalled sampler into the widget', async () => {
    const { sampling } = makeGraph();
    function NodeType() {}
    extension.beforeRegisterNodeDef(NodeType, { name: sampling.comfyClass });
    NodeType.prototype.onNodeCreated.call(sampling);
    api.fetchApi.mockResolvedValue({
      ok: true,
      json: async () => ({
        success: true,
        recommended: {
          values: { steps: 8, sampler: 'multistep/res_3m', scheduler: 'res_3m' },
        },
        custom: null,
      }),
    });

    await applySelectedPreset(sampling);

    expect(sampling.widgets.find((item) => item.name === 'sampler_name').value).toBe('euler');
    expect(sampling.widgets.find((item) => item.name === 'scheduler').value).toBe('normal');
    const status = sampling.__lmSamplingStatusWidget.value;
    expect(status).toContain('multistep/res_3m');
    expect(status).toContain('not installed');
    expect(status.startsWith('⚠')).toBe(true);
    sampling.onRemoved();
  });

  it('resolves a category alias when the unprefixed sampler is installed', async () => {
    const { sampling } = makeGraph();
    sampling.widgets
      .find((item) => item.name === 'sampler_name')
      .options.values.push('res_3m');
    function NodeType() {}
    extension.beforeRegisterNodeDef(NodeType, { name: sampling.comfyClass });
    NodeType.prototype.onNodeCreated.call(sampling);
    api.fetchApi.mockResolvedValue({
      ok: true,
      json: async () => ({
        success: true,
        recommended: {
          values: { steps: 8, sampler: 'multistep/res_3m', scheduler: 'normal' },
        },
        custom: null,
      }),
    });

    await applySelectedPreset(sampling);

    expect(sampling.widgets.find((item) => item.name === 'sampler_name').value).toBe('res_3m');
    const status = sampling.__lmSamplingStatusWidget.value;
    expect(status).toContain('→ res_3m');
    sampling.onRemoved();
  });

  it('keeps an uninstalled current value instead of guessing the first option', async () => {
    const { sampling } = makeGraph();
    sampling.widgets.find((item) => item.name === 'sampler_name').value = 'bogus';
    function NodeType() {}
    extension.beforeRegisterNodeDef(NodeType, { name: sampling.comfyClass });
    NodeType.prototype.onNodeCreated.call(sampling);
    api.fetchApi.mockResolvedValue({
      ok: true,
      json: async () => ({
        success: true,
        recommended: { values: { sampler: 'multistep/res_3m' } },
        custom: null,
      }),
    });

    await applySelectedPreset(sampling);

    expect(sampling.widgets.find((item) => item.name === 'sampler_name').value).toBe('bogus');
    const status = sampling.__lmSamplingStatusWidget.value;
    expect(status).toContain('kept bogus');
    sampling.onRemoved();
  });

  it('offers Restore recommended while overrides exist', async () => {
    const { sampling } = makeGraph();
    function NodeType() {}
    extension.beforeRegisterNodeDef(NodeType, { name: sampling.comfyClass });
    NodeType.prototype.onNodeCreated.call(sampling);
    api.fetchApi.mockResolvedValue({
      ok: true,
      json: async () => ({
        success: true,
        recommended: {
          values: { steps: 25, cfg: 1, sampler: 'euler', scheduler: 'normal' },
          overrides: { steps: 25 },
        },
        custom: null,
      }),
    });

    await applySelectedPreset(sampling);
    const button = sampling.__lmSamplingSaveButton;
    expect(button.label).toBe('Restore recommended');
    expect(button.disabled).toBe(false);

    const saveCallback = sampling.addWidget.mock.calls[0][3];
    saveCallback();
    await vi.waitFor(() => expect(api.fetchApi).toHaveBeenCalledTimes(2));
    const [url, options] = api.fetchApi.mock.calls[1];
    expect(url).toBe('/api/lm/checkpoints/sampling-presets/overrides');
    expect(JSON.parse(options.body)).toMatchObject({ reset: true });
    sampling.onRemoved();
  });

  it('applies, clears, and syncs positive and negative trigger words independently to connected TriggerWord Toggle nodes', async () => {
    const { sampling, graph } = makeGraph();
    const posToggle = { id: 10, comfyClass: 'TriggerWord Toggle (LoraManager)', graph: { id: 'root' } };
    const negToggle = { id: 11, comfyClass: 'TriggerWord Toggle (LoraManager)', graph: { id: 'root' } };
    sampling.outputs = [
      { name: 'steps', links: [] },
      { name: 'cfg', links: [] },
      { name: 'sampler_name', links: [] },
      { name: 'scheduler', links: [] },
      { name: 'positive_trigger_words', links: [201] },
      { name: 'negative_trigger_words', links: [202] },
    ];
    graph.links[201] = { target_id: 10 };
    graph.links[202] = { target_id: 11 };
    const baseGetNode = graph.getNodeById;
    graph.getNodeById = (id) => {
      if (id === 10) return posToggle;
      if (id === 11) return negToggle;
      return baseGetNode(id);
    };

    function NodeType() {}
    extension.beforeRegisterNodeDef(NodeType, { name: sampling.comfyClass });
    NodeType.prototype.onNodeCreated.call(sampling);

    api.fetchApi.mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        success: true,
        recommended: {
          values: {
            steps: 8,
            cfg: 1,
            trigger_words: ['masterpiece', 'anime'],
            negative_trigger_words: ['low quality', 'blurry'],
          },
          overrides: {},
        },
        custom: null,
      }),
    });
    await applySelectedPreset(sampling);
    expect(sampling.widgets.find((item) => item.name === 'positive_trigger_words').value).toBe('masterpiece, anime');
    expect(sampling.widgets.find((item) => item.name === 'negative_trigger_words').value).toBe('low quality, blurry');
    expect(api.dispatchEvent).toHaveBeenCalledTimes(2);
    expect(api.dispatchEvent.mock.calls[0][0].detail).toEqual({
      id: 10,
      graph_id: 'root',
      message: 'masterpiece, anime',
      groups: ['masterpiece', 'anime'],
    });
    expect(api.dispatchEvent.mock.calls[1][0].detail).toEqual({
      id: 11,
      graph_id: 'root',
      message: 'low quality, blurry',
      groups: ['low quality', 'blurry'],
    });

    // Switching to a model with no trigger words clears previously mirrored values
    const { loader } = { loader: sampling.graph.getNodeById(1) };
    loader.widgets.find((item) => item.name === 'ckpt_name').value = 'folder/model_b.safetensors';
    api.fetchApi.mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        success: true,
        recommended: { values: { steps: 12 }, overrides: {} },
        custom: null,
      }),
    });
    await applySelectedPreset(sampling);
    expect(sampling.widgets.find((item) => item.name === 'positive_trigger_words').value).toBe('');
    expect(sampling.widgets.find((item) => item.name === 'negative_trigger_words').value).toBe('');
    expect(api.dispatchEvent).toHaveBeenCalledTimes(4);
    expect(api.dispatchEvent.mock.calls[2][0].detail.message).toBe('');
    expect(api.dispatchEvent.mock.calls[3][0].detail.message).toBe('');
    sampling.onRemoved();
  });

  it('preserves user-entered trigger words when initial model has no trigger metadata', async () => {
    const { sampling } = makeGraph();
    sampling.widgets.find((item) => item.name === 'positive_trigger_words').value = 'my prompt';
    sampling.widgets.find((item) => item.name === 'negative_trigger_words').value = 'my neg';
    api.fetchApi.mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        success: true,
        recommended: { values: { steps: 12 }, overrides: {} },
        custom: null,
      }),
    });

    await applySelectedPreset(sampling);
    expect(sampling.widgets.find((item) => item.name === 'positive_trigger_words').value).toBe('my prompt');
    expect(sampling.widgets.find((item) => item.name === 'negative_trigger_words').value).toBe('my neg');
  });

  it('hooks multiline inputEl events, flushes overrides on blur, and protects pending edits from mirror events', async () => {
    vi.useFakeTimers();
    const { sampling } = makeGraph();
    const listeners = {};
    const inputEl = {
      value: '',
      addEventListener: vi.fn((name, fn) => { listeners[name] = fn; }),
      removeEventListener: vi.fn(),
    };
    const posWidget = sampling.widgets.find((item) => item.name === 'positive_trigger_words');
    posWidget.inputEl = inputEl;

    function NodeType() {}
    extension.beforeRegisterNodeDef(NodeType, { name: sampling.comfyClass });
    NodeType.prototype.onNodeCreated.call(sampling);
    extension.setup();
    const wsListener = api.addEventListener.mock.calls.find(
      ([name]) => name === 'lm_model_sampling_preset',
    )[1];

    // User types into textarea; pending override protects against stale WS mirror
    inputEl.value = 'typed trigger';
    listeners.input();
    wsListener({
      detail: {
        id: 2,
        preset: 'recommended',
        model_name: 'folder/model.safetensors',
        values: { steps: 8, positive_trigger_words: '' },
      },
    });
    expect(posWidget.value).toBe('typed trigger');
    expect(inputEl.value).toBe('typed trigger');
    expect(sampling.widgets.find((item) => item.name === 'steps').value).toBe(8);

    // Blur flushes override immediately without waiting 600ms
    api.fetchApi.mockResolvedValue({
      ok: true,
      json: async () => ({
        success: true,
        recommended: { overrides: { trigger_words: ['typed trigger'] } },
        custom: null,
      }),
    });
    listeners.blur();
    await Promise.resolve();
    expect(api.fetchApi).toHaveBeenCalledTimes(1);
    const [url, opts] = api.fetchApi.mock.calls[0];
    expect(url).toBe('/api/lm/checkpoints/sampling-presets/overrides');
    expect(JSON.parse(opts.body)).toEqual({
      name: 'folder/model.safetensors',
      overrides: { trigger_words: ['typed trigger'] },
    });

    // In custom mode, typing switches to manual so edits are kept
    sampling.widgets.find((item) => item.name === 'preset').value = 'custom';
    inputEl.value = 'custom draft';
    listeners.input();
    expect(sampling.widgets.find((item) => item.name === 'preset').value).toBe('manual');

    sampling.onRemoved();
    expect(inputEl.removeEventListener).toHaveBeenCalledTimes(3);
    vi.useRealTimers();
  });

  it('saves positive and negative trigger word overrides (including clearing to []) and custom preset', async () => {
    vi.useFakeTimers();
    const { sampling } = makeGraph();
    function NodeType() {}
    extension.beforeRegisterNodeDef(NodeType, { name: sampling.comfyClass });
    NodeType.prototype.onNodeCreated.call(sampling);
    api.fetchApi.mockResolvedValue({
      ok: true,
      json: async () => ({
        success: true,
        recommended: { overrides: { trigger_words: [], negative_trigger_words: ['blurry'] } },
        custom: null,
      }),
    });

    const posWidget = sampling.widgets.find((item) => item.name === 'positive_trigger_words');
    const negWidget = sampling.widgets.find((item) => item.name === 'negative_trigger_words');
    posWidget.callback('');
    negWidget.callback('blurry');
    await vi.advanceTimersByTimeAsync(600);
    const [overrideUrl, overrideOpts] = api.fetchApi.mock.calls[0];
    expect(overrideUrl).toBe('/api/lm/checkpoints/sampling-presets/overrides');
    expect(JSON.parse(overrideOpts.body)).toEqual({
      name: 'folder/model.safetensors',
      overrides: { trigger_words: [], negative_trigger_words: ['blurry'] },
    });

    // Save custom preset with both positive and negative trigger words
    sampling.widgets.find((item) => item.name === 'preset').value = 'custom';
    posWidget.value = 'my custom pos';
    negWidget.value = 'my custom neg';
    const saveCallback = sampling.addWidget.mock.calls[0][3];
    saveCallback();
    await vi.advanceTimersByTimeAsync(50);
    const [customUrl, customOpts] = api.fetchApi.mock.calls[1];
    expect(customUrl).toBe('/api/lm/checkpoints/sampling-presets/custom');
    expect(JSON.parse(customOpts.body).preset.trigger_words).toEqual(['my custom pos']);
    expect(JSON.parse(customOpts.body).preset.negative_trigger_words).toEqual(['my custom neg']);
    sampling.onRemoved();
    vi.useRealTimers();
  });

  it('refreshes matching nodes on lm_sampling_preset_changed while skipping manual, unrelated, and busy nodes', async () => {
    const { sampling } = makeGraph();
    extension.setup();
    const changedListener = api.addEventListener.mock.calls.find(
      ([name]) => name === 'lm_sampling_preset_changed',
    )[1];

    // Matching node refreshes and clears removed trigger words
    sampling.widgets.find((item) => item.name === 'positive_trigger_words').value = 'old pos';
    api.fetchApi.mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        success: true,
        recommended: {
          values: {
            steps: 12,
            cfg: 2,
            sampler: 'er_sde',
            scheduler: 'beta',
            negative_trigger_words: ['from web ui'],
          },
          overrides: { steps: 12 },
        },
        custom: null,
      }),
    });
    changedListener({
      detail: {
        name: 'folder\\model.safetensors',
        file_path: '/models/folder/model.safetensors',
      },
    });
    await vi.waitFor(() => {
      expect(sampling.widgets.find((item) => item.name === 'steps').value).toBe(12);
    });
    expect(sampling.widgets.find((item) => item.name === 'positive_trigger_words').value).toBe('');
    expect(sampling.widgets.find((item) => item.name === 'negative_trigger_words').value).toBe('from web ui');

    // Different model is ignored
    api.fetchApi.mockClear();
    changedListener({
      detail: { name: 'folder/other.safetensors', file_path: '/models/folder/other.safetensors' },
    });
    expect(api.fetchApi).not.toHaveBeenCalled();

    // Node with local override in flight or queued timer is ignored
    sampling.__lmSamplingOverrideInFlight = 1;
    changedListener({
      detail: { name: 'folder/model.safetensors', file_path: '/models/folder/model.safetensors' },
    });
    expect(api.fetchApi).not.toHaveBeenCalled();
    sampling.__lmSamplingOverrideInFlight = 0;

    sampling.__lmSamplingOverrideTimer = 123;
    changedListener({
      detail: { name: 'folder/model.safetensors', file_path: '/models/folder/model.safetensors' },
    });
    expect(api.fetchApi).not.toHaveBeenCalled();
    sampling.__lmSamplingOverrideTimer = null;

    // Manual mode is ignored
    sampling.widgets.find((item) => item.name === 'preset').value = 'manual';
    changedListener({
      detail: { name: 'folder/model.safetensors', file_path: '/models/folder/model.safetensors' },
    });
    expect(api.fetchApi).not.toHaveBeenCalled();
  });
});
