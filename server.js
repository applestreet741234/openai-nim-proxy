const express = require('express');
const cors = require('cors');
const axios = require('axios');
var fs = require('fs');
var path = require('path');
var app = express();
var PORT = process.env.PORT || 3000;

var NIM_API_BASE = process.env.NIM_API_BASE || 'https://integrate.api.nvidia.com/v1';
var NIM_API_KEY = process.env.NIM_API_KEY;
var OPENROUTER_API_BASE = (process.env.OPENROUTER_API_BASE || 'https://openrouter.ai/api/v1').replace(/\/+$/, '');
var OPENROUTER_API_KEY = process.env.OPENROUTER_API_KEY;
var UNOROUTER_API_BASE = (process.env.UNOROUTER_API_BASE || 'https://api.unorouter.com/v1').replace(/\/+$/, '');
var UNOROUTER_API_KEY = process.env.UNOROUTER_API_KEY;
var UNOROUTER_DEFAULT_MODEL = String(process.env.UNOROUTER_MODEL || '').trim();
var UNOROUTER_MODEL_MAPPING = parseJsonObject(
    process.env.UNOROUTER_MODEL_MAPPING,
    'UNOROUTER_MODEL_MAPPING'
);
var OPENROUTER_DEFAULT_MODEL = String(process.env.OPENROUTER_MODEL || '').trim();
var OPENROUTER_MODEL_MAPPING = parseJsonObject(
    process.env.OPENROUTER_MODEL_MAPPING,
    'OPENROUTER_MODEL_MAPPING'
);
var OPENROUTER_SITE_URL = String(process.env.OPENROUTER_SITE_URL || '').trim();
var OPENROUTER_APP_NAME = String(process.env.OPENROUTER_APP_NAME || '').trim();
var SHOW_REASONING = process.env.SHOW_REASONING === 'true';
var ENABLE_THINKING_MODE = process.env.ENABLE_THINKING_MODE === 'true';
var THINKING_MODE_CONFIGURED = process.env.ENABLE_THINKING_MODE !== undefined;
var REASONING_EFFORT = normalizeReasoningEffort(process.env.REASONING_EFFORT, 'medium');
var REASONING_BUDGET = parsePositiveInteger(process.env.REASONING_BUDGET);
var REQUEST_TIMEOUT = parseInt(process.env.REQUEST_TIMEOUT || '600000', 10);
var MAX_TEMPERATURE = 2.0;
var MAX_MAX_TOKENS = 128000;

var PRESETS_DIR = path.join(__dirname, 'presets');

var THINK_OPEN = '\u003Cthink\u003E';
var THINK_CLOSE = '\u003C/think\u003E';

function loadPreset(presetName) {
    var filePath = path.join(PRESETS_DIR, presetName + '.json');
    try {
        var raw = fs.readFileSync(filePath, 'utf8');
        return JSON.parse(raw);
    } catch (err) {
        console.warn('Could not load preset "' + presetName + '": ' + err.message);
        return null;
    }
}

var PRESET_FRANKENSTEIN = loadPreset('frankenstein');
var PRESET_FRANKIMSTEIN = loadPreset('frankimstein');
var PRESET_FREAKYDEEPY = loadPreset('freakydeepy');
var FF5_REGEX = loadPreset('ff5-regex') || [];

var MODEL_MAPPING = {
    'minimaxai/minimax-m3.1-flash': 'minimaxai/minimax-m3.1-flash',
    'qwen/qwen4-35b-a3b': 'qwen/qwen4-35b-a3b',
    'z-ai/glm-5.3-flash': 'z-ai/glm-5.3-flash',
    'stepfun-ai/step-5-preview': 'stepfun-ai/step-5-preview',
    'nvidia/nemotron-3.5-super-vl-120b-a12b': 'nvidia/nemotron-3.5-super-vl-120b-a12b',
    'thinkingmachines/inkling-2-small': 'thinkingmachines/inkling-2-small',
    'nvidia/nemotron-3-ultra-550b-a55b': 'nvidia/nemotron-3-ultra-550b-a55b',
    'moonshotai/kimi-k3.1-pro': 'moonshotai/kimi-k3.1-pro'
};

function parseJsonObject(value, label) {
    if (!value) return {};
    try {
        var parsed = JSON.parse(value);
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed;
    } catch (err) {
        console.warn('Could not parse ' + label + ': ' + err.message);
        return {};
    }
    console.warn(label + ' must be a JSON object; ignoring it');
    return {};
}

function detectProvider(req, requestedModel) {
    var requestPath = req && req.path ? req.path : '';
    if (requestPath.indexOf('/unorouter/') !== -1) return 'unorouter';
    if (requestPath.indexOf('/openrouter/') !== -1) return 'openrouter';
    if (requestedModel && Object.prototype.hasOwnProperty.call(UNOROUTER_MODEL_MAPPING, requestedModel)) {
        return 'unorouter';
    }
    return 'nim';
}

function isRawNimRoute(req) {
    return req.path === '/raw/v1/chat/completions' || req.path === '/janitor/raw/v1/chat/completions';
}

function resolveUnoRouterModel(requestedModel, options) {
    options = options || {};
    var mapping = options.mapping || UNOROUTER_MODEL_MAPPING;
    var defaultModel = options.defaultModel !== undefined
        ? String(options.defaultModel || '').trim()
        : UNOROUTER_DEFAULT_MODEL;
    var requested = String(requestedModel || '').trim();
    if (requested && Object.prototype.hasOwnProperty.call(mapping, requested)) {
        return String(mapping[requested] || '').trim();
    }
    if (requested.indexOf('/') !== -1) return requested;
    return defaultModel || requested;
}

function resolveOpenRouterModel(requestedModel, options) {
    options = options || {};
    var mapping = options.mapping || OPENROUTER_MODEL_MAPPING;
    var defaultModel = options.defaultModel !== undefined
        ? String(options.defaultModel || '').trim()
        : OPENROUTER_DEFAULT_MODEL;
    var requested = String(requestedModel || '').trim();

    if (requested && Object.prototype.hasOwnProperty.call(mapping, requested)) {
        return String(mapping[requested] || '').trim();
    }

    if (requested.indexOf('/') !== -1) return requested;
    return defaultModel || requested;
}

function isKimiModel(nimModelId) {
    if (!nimModelId) return false;
    var lower = nimModelId.toLowerCase();
    return lower.indexOf('moonshotai') !== -1 || lower.indexOf('kimi') !== -1;
}

function isDeepSeekModel(nimModelId) {
    if (!nimModelId) return false;
    return nimModelId.toLowerCase().indexOf('deepseek') !== -1;
}

function isInklingModel(nimModelId) {
    if (!nimModelId) return false;
    var lower = nimModelId.toLowerCase();
    return lower.indexOf('thinkingmachines') !== -1 || lower.indexOf('inkling') !== -1;
}

function isGlm53Model(nimModelId) {
    if (!nimModelId) return false;
    return /glm[-_]?5[._-]3/i.test(String(nimModelId));
}

function normalizeReasoningEffort(value, fallback) {
    var normalized = String(value || '').trim().toLowerCase();
    var allowed = ['none', 'low', 'medium', 'high', 'xhigh', 'max'];
    if (allowed.indexOf(normalized) !== -1) return normalized;
    return fallback || 'high';
}

function parsePositiveInteger(value) {
    if (value === undefined || value === null || value === '') return undefined;
    var parsed = parseInt(value, 10);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : undefined;
}

function optionalBoolean(value) {
    if (value === true || value === 'true' || value === 1 || value === '1') return true;
    if (value === false || value === 'false' || value === 0 || value === '0') return false;
    return undefined;
}

function getThinkingProfile(nimModelId) {
    var lower = String(nimModelId || '').toLowerCase();

    if (isInklingModel(lower)) return 'inkling';
    if (lower.indexOf('deepseek-v4') !== -1) return 'deepseek-v4';
    if (lower.indexOf('deepseek') !== -1) return 'native-reasoning';
    if (isGlm53Model(lower)) return 'glm-5.3';
    if (lower.indexOf('glm') !== -1) return 'enable-thinking';
    if (lower.indexOf('kimi-k3') !== -1) return 'kimi-k3';
    if (isKimiModel(lower)) return 'thinking';
    if (lower.indexOf('qwen') !== -1 || lower.indexOf('qwq') !== -1) return 'qwen';
    if (lower.indexOf('nemotron') !== -1) return 'nemotron';
    if (lower.indexOf('mistral-large-4') !== -1) return 'mistral-large-4';
    if (lower.indexOf('minimax') !== -1) return 'native-reasoning';
    if (lower.indexOf('reasoning') !== -1 || /(?:^|[/_-])r1(?:$|[/_-])/.test(lower)) {
        return 'native-reasoning';
    }
    return 'none';
}

function copySafeChatTemplateKwargs(source) {
    if (!source || typeof source !== 'object' || Array.isArray(source)) return {};
    var safeKeys = [
        'thinking',
        'enable_thinking',
        'reasoning_effort',
        'clear_thinking',
        'preserve_thinking',
        'force_nonempty_content',
        'medium_effort'
    ];
    var result = {};
    safeKeys.forEach(function(key) {
        if (source[key] !== undefined) result[key] = source[key];
    });
    return result;
}

function buildThinkingConfig(nimModelId, requestBody, defaults) {
    requestBody = requestBody || {};
    defaults = defaults || {};

    var profile = getThinkingProfile(nimModelId);
    var extraBody = requestBody.extra_body && typeof requestBody.extra_body === 'object'
        ? requestBody.extra_body
        : {};
    var clientKwargs = Object.assign(
        {},
        copySafeChatTemplateKwargs(extraBody.chat_template_kwargs),
        copySafeChatTemplateKwargs(requestBody.chat_template_kwargs)
    );

    var enabled = defaults.enabled !== undefined
        ? !!defaults.enabled
        : ENABLE_THINKING_MODE;
    var requestedEnabled = optionalBoolean(requestBody.thinking);
    if (requestedEnabled === undefined) requestedEnabled = optionalBoolean(requestBody.enable_thinking);
    if (requestedEnabled === undefined) requestedEnabled = optionalBoolean(clientKwargs.thinking);
    if (requestedEnabled === undefined) requestedEnabled = optionalBoolean(clientKwargs.enable_thinking);
    if (requestedEnabled !== undefined) enabled = requestedEnabled;

    var effort = normalizeReasoningEffort(
        requestBody.reasoning_effort !== undefined
            ? requestBody.reasoning_effort
            : (extraBody.reasoning_effort !== undefined
                ? extraBody.reasoning_effort
                : clientKwargs.reasoning_effort),
        defaults.effort || REASONING_EFFORT
    );
    var budget = parsePositiveInteger(
        requestBody.reasoning_budget !== undefined
            ? requestBody.reasoning_budget
            : extraBody.reasoning_budget
    );
    if (budget === undefined) {
        budget = defaults.budget !== undefined ? defaults.budget : REASONING_BUDGET;
    }

    var kwargs = clientKwargs;
    var topLevel = {};

    if (profile === 'deepseek-v4') {
        delete kwargs.enable_thinking;
        kwargs.thinking = enabled;
        if (enabled) kwargs.reasoning_effort = effort === 'xhigh' ? 'max' : effort;
        else delete kwargs.reasoning_effort;
    } else if (profile === 'glm-5.3') {
        enabled = true;
        delete kwargs.enable_thinking;
        delete kwargs.thinking;
        delete kwargs.reasoning_effort;

        var glmEffort = effort;
        if (glmEffort === 'none' || glmEffort === 'medium') glmEffort = 'low';
        if (glmEffort === 'xhigh') glmEffort = 'max';
        topLevel.reasoning_effort = glmEffort;
        effort = glmEffort;

        if (kwargs.clear_thinking === undefined) kwargs.clear_thinking = true;
    } else if (profile === 'enable-thinking') {
        delete kwargs.thinking;
        delete kwargs.reasoning_effort;
        kwargs.enable_thinking = enabled;
    } else if (profile === 'kimi-k3') {
        enabled = true;
        delete kwargs.thinking;
        delete kwargs.enable_thinking;
        delete kwargs.reasoning_effort;

        var kimiEffort = effort;
        if (kimiEffort === 'xhigh') kimiEffort = 'max';
        if (kimiEffort === 'medium') kimiEffort = 'high';
        if (kimiEffort === 'none') kimiEffort = 'low';
        topLevel.reasoning_effort = kimiEffort;
        effort = kimiEffort;
    } else if (profile === 'thinking') {
        delete kwargs.enable_thinking;
        delete kwargs.reasoning_effort;
        kwargs.thinking = enabled;
    } else if (profile === 'qwen') {
        delete kwargs.thinking;
        delete kwargs.reasoning_effort;
        kwargs.enable_thinking = enabled;
        if (enabled) topLevel.reasoning_effort = effort;
    } else if (profile === 'nemotron') {
        delete kwargs.thinking;
        delete kwargs.reasoning_effort;
        kwargs.enable_thinking = enabled;
        if (enabled && budget !== undefined) topLevel.reasoning_budget = budget;
    } else if (profile === 'inkling') {
        delete kwargs.thinking;
        delete kwargs.enable_thinking;
        kwargs.reasoning_effort = enabled ? effort : 'none';
    } else if (profile === 'mistral-large-4') {
        delete kwargs.thinking;
        delete kwargs.enable_thinking;
        delete kwargs.reasoning_effort;

        var explicitMistralEffort = requestBody.reasoning_effort !== undefined
            ? requestBody.reasoning_effort
            : (extraBody.reasoning_effort !== undefined
                ? extraBody.reasoning_effort
                : clientKwargs.reasoning_effort);
        var mistralEffort = explicitMistralEffort !== undefined
            ? normalizeReasoningEffort(explicitMistralEffort, effort)
            : (enabled ? effort : 'none');

        if (mistralEffort === 'xhigh' || mistralEffort === 'max') mistralEffort = 'high';
        topLevel.reasoning_effort = mistralEffort;
        enabled = mistralEffort !== 'none';
        effort = mistralEffort;
    }

    if (Object.keys(kwargs).length === 0) kwargs = undefined;

    return {
        profile: profile,
        enabled: enabled,
        effort: effort,
        chat_template_kwargs: kwargs,
        top_level: topLevel
    };
}

function applyThinkingConfig(nimRequest, nimModelId, requestBody, defaults) {
    var config = buildThinkingConfig(nimModelId, requestBody, defaults);
    if (config.chat_template_kwargs) {
        nimRequest.chat_template_kwargs = config.chat_template_kwargs;
    }
    Object.keys(config.top_level).forEach(function(key) {
        nimRequest[key] = config.top_level[key];
    });
    if (config.profile === 'glm-5.3') {
        delete nimRequest.enable_thinking;
        delete nimRequest.thinking;
    }
    return config;
}

module.exports = app;
module.exports._test = {
    getThinkingProfile: getThinkingProfile,
    buildThinkingConfig: buildThinkingConfig,
    applyThinkingConfig: applyThinkingConfig,
    isRawNimRoute: isRawNimRoute
};
