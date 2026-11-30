import 'dotenv/config';
import crypto from 'crypto';
import express, { type Request, type Response } from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import {
  FunctionCallingConfigMode,
  GoogleGenAI,
  ThinkingLevel,
  Type,
  type Content,
  type FunctionDeclaration,
  type GenerateContentConfig,
  type Part,
} from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;

function getAiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured on the server.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

const saveNoteTool: FunctionDeclaration = {
  name: 'save_note',
  description: 'Save a personal note for the user when they ask to take a note, remember information, or save a summary.',
  parameters: {
    type: Type.OBJECT,
    properties: {
      title: {
        type: Type.STRING,
        description: 'Short descriptive title of the note (max 140 chars).',
      },
      content: {
        type: Type.STRING,
        description: 'The full text body of the note.',
      },
      category: {
        type: Type.STRING,
        description: 'Category such as Personal, Work, Study, or Ideas.',
      },
    },
    required: ['title', 'content'],
  },
};

const createTaskTool: FunctionDeclaration = {
  name: 'create_task',
  description: 'Create a to-do task for the user when they ask to add a task, to-do, or action item.',
  parameters: {
    type: Type.OBJECT,
    properties: {
      title: {
        type: Type.STRING,
        description: 'Clear task title.',
      },
      notes: {
        type: Type.STRING,
        description: 'Optional extra details about the task.',
      },
      priority: {
        type: Type.STRING,
        description: 'One of low, medium, or high.',
      },
      dueDate: {
        type: Type.STRING,
        description: 'Optional due date in YYYY-MM-DD format.',
      },
      dueTime: {
        type: Type.STRING,
        description: 'Optional due time in HH:MM 24-hour format.',
      },
    },
    required: ['title'],
  },
};

const createReminderTool: FunctionDeclaration = {
  name: 'create_reminder',
  description: 'Schedule a reminder or daily planner event when the user asks to be reminded or to schedule something on a date and time.',
  parameters: {
    type: Type.OBJECT,
    properties: {
      title: {
        type: Type.STRING,
        description: 'What to remind or schedule.',
      },
      date: {
        type: Type.STRING,
        description: 'Date in YYYY-MM-DD format.',
      },
      time: {
        type: Type.STRING,
        description: 'Time in HH:MM 24-hour format.',
      },
      type: {
        type: Type.STRING,
        description: 'Either reminder or schedule.',
      },
      durationMinutes: {
        type: Type.INTEGER,
        description: 'Duration in minutes (default 30).',
      },
    },
    required: ['title', 'date', 'time'],
  },
};

const assistantTools = [saveNoteTool, createTaskTool, createReminderTool];

interface ChatHistoryItem {
  role: 'user' | 'assistant';
  content: string;
}

interface AttachmentPayload {
  name: string;
  mimeType: string;
  data: string;
}

interface AssistantAction {
  type: 'save_note' | 'create_task' | 'create_reminder';
  payload: Record<string, unknown>;
}

interface GroundingSource {
  title: string;
  uri: string;
}

function cleanTextForSpeech(raw: string): string {
  return raw
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/!\[.*?\]\(.*?\)/g, ' ')
    .replace(/\[([^\]]+)\]\((.*?)\)/g, '$1')
    .replace(/[#>*_~|]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 1500);
}

function extractSources(response: unknown): GroundingSource[] {
  const res = response as {
    candidates?: Array<{
      groundingMetadata?: {
        groundingChunks?: Array<{
          web?: { uri?: string; title?: string };
        }>;
      };
    }>;
  };
  const chunks = res?.candidates?.[0]?.groundingMetadata?.groundingChunks || [];
  const seen = new Set<string>();
  const sources: GroundingSource[] = [];
  for (const chunk of chunks) {
    const uri = chunk?.web?.uri;
    if (uri && !seen.has(uri)) {
      seen.add(uri);
      sources.push({
        title: chunk.web?.title || uri,
        uri,
      });
      if (sources.length >= 8) break;
    }
  }
  return sources;
}

function isQuotaOrRateLimitError(err: unknown): boolean {
  const raw = err instanceof Error ? err.message : String(err);
  return (
    raw.includes('429') ||
    raw.includes('RESOURCE_EXHAUSTED') ||
    raw.toLowerCase().includes('quota') ||
    raw.includes('503')
  );
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

const MAX_HISTORY_TURNS = 8;
const MAX_HISTORY_CHARS = 1200;
const MAX_OUTPUT_TOKENS = 2048;

function hasActionIntent(message: string): boolean {
  return /\b(note|notes|task|tasks|todo|to-do|remind|reminder|reminders|schedule|planner|plan|calendar|save|remember|forget|appointment|meeting|alarm|add)\b|নোট|কাজ|টাস্ক|রিমাইন্ডার|মনে করিয়ে|মনে রাখ|ভুলে|প্ল্যান|সময়সূচি|রুটিন|সেভ|যোগ/i.test(
    message
  );
}

function buildModelConfig(
  model: string,
  systemInstruction: string,
  useSearch: boolean,
  includeActionTools: boolean
): GenerateContentConfig {
  const tools = [];
  if (useSearch) tools.push({ googleSearch: {} });
  if (includeActionTools) tools.push({ functionDeclarations: assistantTools });

  const config: GenerateContentConfig = {
    systemInstruction,
    maxOutputTokens: MAX_OUTPUT_TOKENS,
  };

  if (tools.length > 0) {
    config.tools = tools;
  }
  if (model === 'gemini-4-hydrogen') {
    config.thinkingConfig = { thinkingLevel: ThinkingLevel.LOW };
  }
  if (useSearch && includeActionTools) {
    config.toolConfig = { includeServerSideToolInvocations: true };
  }
  return config;
}

async function generateWithRetryAndFallback(
  ai: GoogleGenAI,
  contents: Content[],
  systemInstruction: string,
  webSearch: boolean,
  includeActionTools: boolean
) {
  const attempts: Array<{ model: string; useSearch: boolean; delayMs: number }> = [
    { model: 'gemini-4-hydrogen', useSearch: webSearch, delayMs: 0 },
    { model: 'gemini-4-hydrogen', useSearch: webSearch, delayMs: 700 },
    { model: 'gemini-3.1-flash-lite', useSearch: webSearch, delayMs: 500 },
  ];

  if (webSearch) {
    attempts.push({ model: 'gemini-3.1-flash-lite', useSearch: false, delayMs: 300 });
  }

  let lastError: unknown;
  for (const attempt of attempts) {
    if (attempt.delayMs > 0) {
      await sleep(attempt.delayMs);
    }
    try {
      const config = buildModelConfig(
        attempt.model,
        systemInstruction,
        attempt.useSearch,
        includeActionTools
      );
      const response = await ai.models.generateContent({
        model: attempt.model,
        contents,
        config,
      });
      return {
        response,
        modelUsed: attempt.model,
        configUsed: config,
      };
    } catch (err) {
      lastError = err;
      if (!isQuotaOrRateLimitError(err)) {
        throw err;
      }
    }
  }
  throw lastError;
}

async function streamWithRetryAndFallback(
  ai: GoogleGenAI,
  contents: Content[],
  systemInstruction: string,
  webSearch: boolean,
  includeActionTools: boolean
) {
  const attempts: Array<{ model: string; useSearch: boolean; delayMs: number }> = [
    { model: 'gemini-4-hydrogen', useSearch: webSearch, delayMs: 0 },
    { model: 'gemini-4-hydrogen', useSearch: webSearch, delayMs: 700 },
    { model: 'gemini-3.1-flash-lite', useSearch: webSearch, delayMs: 500 },
  ];

  if (webSearch) {
    attempts.push({ model: 'gemini-3.1-flash-lite', useSearch: false, delayMs: 300 });
  }

  let lastError: unknown;
  for (const attempt of attempts) {
    if (attempt.delayMs > 0) {
      await sleep(attempt.delayMs);
    }
    try {
      const config = buildModelConfig(
        attempt.model,
        systemInstruction,
        attempt.useSearch,
        includeActionTools
      );
      const stream = await ai.models.generateContentStream({
        model: attempt.model,
        contents,
        config,
      });
      return {
        stream,
        modelUsed: attempt.model,
        configUsed: config,
      };
    } catch (err) {
      lastError = err;
      if (!isQuotaOrRateLimitError(err)) {
        throw err;
      }
    }
  }
  throw lastError;
}

function buildCompactChatInputs(body: {
  message?: string;
  history?: ChatHistoryItem[];
  language?: 'en' | 'bn';
  attachment?: AttachmentPayload | null;
  todayDate?: string;
  localTime?: string;
}) {
  const {
    message = '',
    history = [],
    language = 'en',
    attachment = null,
    todayDate = new Date().toISOString().slice(0, 10),
    localTime = '09:00',
  } = body;

  const trimmedMessage = typeof message === 'string' ? message.trim() : '';

  const systemInstruction = [
    'You are Raiyan AI, a fast personal assistant created by Md Abdur Rahim Raiyan using Google Gemini.',
    'Identity: Name -> "আমার নাম Raiyan AI।" | Creator -> "আমাকে Md Abdur Rahim Raiyan তৈরি করেছে।" Never claim trained by Md Abdur Rahim Raiyan or built from scratch.',
    language === 'bn'
      ? 'Language: Reply naturally in Bengali (বাংলা) unless asked for English.'
      : 'Language: Reply naturally in Bengali (বাংলা) when the user writes Bengali; otherwise concise, clear English.',
    `Local time: ${todayDate} ${localTime}.`,
    'Be direct and concise. Call save_note, create_task, or create_reminder only when asked to save a note, task, or reminder.',
  ].join('\n');

  const contents: Content[] = [];
  const recentHistory = Array.isArray(history) ? history.slice(-MAX_HISTORY_TURNS) : [];
  for (const turn of recentHistory) {
    if (!turn?.content || (turn.role !== 'user' && turn.role !== 'assistant')) continue;
    contents.push({
      role: turn.role === 'assistant' ? 'model' : 'user',
      parts: [{ text: turn.content.slice(0, MAX_HISTORY_CHARS) }],
    });
  }

  const userParts: Part[] = [];
  if (attachment && attachment.data && attachment.mimeType) {
    userParts.push({
      inlineData: {
        mimeType: attachment.mimeType,
        data: attachment.data,
      },
    });
  }
  userParts.push({
    text:
      trimmedMessage ||
      (language === 'bn'
        ? 'এই ফাইলটি সংক্ষেপে বিশ্লেষণ করুন।'
        : 'Analyze and summarize this file concisely.'),
  });
  contents.push({ role: 'user', parts: userParts });

  return { trimmedMessage, language, systemInstruction, contents };
}

function formatGeminiError(err: unknown): { status: number; message: string } {
  const raw = err instanceof Error ? err.message : String(err);
  if (raw.includes('GEMINI_API_KEY')) {
    return {
      status: 500,
      message: 'Server API key is not set. Please check Settings > Secrets.',
    };
  }
  if (raw.includes('403') || raw.includes('PERMISSION_DENIED') || raw.includes('API_KEY_INVALID')) {
    return {
      status: 403,
      message: 'API key permission error. Please verify your Gemini API key in Settings > Secrets.',
    };
  }
  if (raw.includes('429') || raw.includes('RESOURCE_EXHAUSTED') || raw.toLowerCase().includes('quota')) {
    return {
      status: 429,
      message:
        'Gemini API quota limit reached (429). Please wait a moment and try again, or select a billing-enabled API key in Settings > Secrets.',
    };
  }
  return {
    status: 500,
    message: raw || 'Failed to reach Gemini AI.',
  };
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '25mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({ ok: true, service: 'raiyan-ai' });
  });

  app.post('/api/chat', async (req: Request, res: Response) => {
    try {
      const body = req.body as {
        message?: string;
        history?: ChatHistoryItem[];
        language?: 'en' | 'bn';
        webSearch?: boolean;
        attachment?: AttachmentPayload | null;
        todayDate?: string;
        localTime?: string;
      };
      const webSearch = Boolean(body.webSearch);
      const { trimmedMessage, language, systemInstruction, contents } = buildCompactChatInputs(body);

      if (!trimmedMessage && !body.attachment) {
        res.status(400).json({ error: 'Please enter a message or attach an image or PDF.' });
        return;
      }

      const ai = getAiClient();
      const includeActionTools = hasActionIntent(trimmedMessage);
      const { response: response1, modelUsed, configUsed } = await generateWithRetryAndFallback(
        ai,
        contents,
        systemInstruction,
        webSearch,
        includeActionTools
      );

      const actions: AssistantAction[] = [];
      const functionCalls = response1.functionCalls || [];
      let finalResponse = response1;

      if (functionCalls.length > 0 && response1.candidates?.[0]?.content) {
        const functionResponseParts: Part[] = [];
        for (const call of functionCalls) {
          const args = (call.args || {}) as Record<string, unknown>;
          if (call.name === 'save_note' || call.name === 'create_task' || call.name === 'create_reminder') {
            actions.push({ type: call.name, payload: args });
          }
          functionResponseParts.push({
            functionResponse: {
              id: call.id,
              name: call.name,
              response: { status: 'saved', details: args },
            },
          });
        }

        finalResponse = await ai.models.generateContent({
          model: modelUsed,
          contents: [
            ...contents,
            response1.candidates[0].content,
            { role: 'user', parts: functionResponseParts },
          ],
          config: configUsed,
        });
      }

      const replyText = finalResponse.text?.trim() || (language === 'bn' ? 'কাজটি সম্পন্ন হয়েছে।' : 'Done!');
      const sources = [...extractSources(response1), ...extractSources(finalResponse)].filter(
        (item, index, arr) => arr.findIndex((s) => s.uri === item.uri) === index
      );

      res.json({
        reply: replyText,
        sources,
        actions,
        model: modelUsed,
      });
    } catch (err) {
      const { status, message } = formatGeminiError(err);
      if (status === 429) {
        console.warn('Chat API rate/quota limit (429):', message);
      } else {
        console.error('Chat API error:', message);
      }
      res.status(status).json({ error: message });
    }
  });

  app.post('/api/chat/stream', async (req: Request, res: Response) => {
    const body = req.body as {
      message?: string;
      history?: ChatHistoryItem[];
      language?: 'en' | 'bn';
      webSearch?: boolean;
      attachment?: AttachmentPayload | null;
      todayDate?: string;
      localTime?: string;
    };
    const webSearch = Boolean(body.webSearch);
    const { trimmedMessage, language, systemInstruction, contents } = buildCompactChatInputs(body);

    if (!trimmedMessage && !body.attachment) {
      res.status(400).json({ error: 'Please enter a message or attach an image or PDF.' });
      return;
    }

    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders?.();

    const sendEvent = (payload: Record<string, unknown>) => {
      res.write(`data: ${JSON.stringify(payload)}\n\n`);
    };

    try {
      const ai = getAiClient();
      const includeActionTools = hasActionIntent(trimmedMessage);
      const { stream, modelUsed, configUsed } = await streamWithRetryAndFallback(
        ai,
        contents,
        systemInstruction,
        webSearch,
        includeActionTools
      );

      const allSources: GroundingSource[] = [];
      const modelParts: Part[] = [];
      const functionCalls: Array<{ id?: string; name?: string; args?: Record<string, unknown> }> = [];

      for await (const chunk of stream) {
        if (chunk.text) {
          sendEvent({ type: 'chunk', text: chunk.text });
        }
        const candidateParts = chunk.candidates?.[0]?.content?.parts;
        if (candidateParts) {
          modelParts.push(...candidateParts);
        }
        if (chunk.functionCalls && chunk.functionCalls.length > 0) {
          for (const fc of chunk.functionCalls) {
            functionCalls.push({
              id: fc.id,
              name: fc.name,
              args: (fc.args || {}) as Record<string, unknown>,
            });
          }
        }
        for (const s of extractSources(chunk)) {
          if (!allSources.some((existing) => existing.uri === s.uri)) {
            allSources.push(s);
          }
        }
      }

      if (functionCalls.length > 0 && modelParts.length > 0) {
        const actions: AssistantAction[] = [];
        const functionResponseParts: Part[] = [];
        for (const call of functionCalls) {
          const args = call.args || {};
          if (call.name === 'save_note' || call.name === 'create_task' || call.name === 'create_reminder') {
            actions.push({ type: call.name, payload: args });
          }
          functionResponseParts.push({
            functionResponse: {
              id: call.id,
              name: call.name,
              response: { status: 'saved', details: args },
            },
          });
        }

        if (actions.length > 0) {
          sendEvent({ type: 'actions', actions });
        }

        const followUpStream = await ai.models.generateContentStream({
          model: modelUsed,
          contents: [
            ...contents,
            { role: 'model', parts: modelParts },
            { role: 'user', parts: functionResponseParts },
          ],
          config: configUsed,
        });

        for await (const chunk of followUpStream) {
          if (chunk.text) {
            sendEvent({ type: 'chunk', text: chunk.text });
          }
          for (const s of extractSources(chunk)) {
            if (!allSources.some((existing) => existing.uri === s.uri)) {
              allSources.push(s);
            }
          }
        }
      }

      sendEvent({
        type: 'done',
        sources: allSources,
        model: modelUsed,
        fallbackReply: language === 'bn' ? 'কাজটি সম্পন্ন হয়েছে।' : 'Done!',
      });
      res.end();
    } catch (err) {
      const { status, message } = formatGeminiError(err);
      if (status === 429) {
        console.warn('Chat Stream API rate/quota limit (429):', message);
      } else {
        console.error('Chat Stream API error:', message);
      }
      sendEvent({ type: 'error', error: message });
      res.end();
    }
  });

  app.post('/api/tts', async (req: Request, res: Response) => {
    try {
      const { text = '', language = 'en' } = req.body as {
        text?: string;
        language?: 'en' | 'bn';
      };
      const cleaned = cleanTextForSpeech(text);
      if (!cleaned) {
        res.status(400).json({ error: 'No text provided for speech synthesis.' });
        return;
      }

      const ai = getAiClient();
      const response = await ai.models.generateContent({
        model: 'gemini-3.8-flash-lite-tts',
        contents: [
          {
            role: 'user',
            parts: [
              {
                text: cleaned,
                speechMetadata: {
                  style:
                    language === 'bn'
                      ? 'Warm, clear, natural Bengali and English personal assistant voice'
                      : 'Warm, clear, friendly personal assistant voice',
                },
              },
            ],
          },
        ],
        config: {
          responseModalities: ['AUDIO'],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: { voiceName: 'Kore' },
            },
          },
        },
      });

      const base64Audio = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
      if (!base64Audio) {
        res.status(502).json({ error: 'Voice synthesis returned empty audio.' });
        return;
      }

      res.json({
        audioBase64: base64Audio,
        mimeType: 'audio/wav',
      });
    } catch (err) {
      console.error('TTS API error:', err);
      const { status, message } = formatGeminiError(err);
      res.status(status).json({ error: message });
    }
  });

  app.post('/api/transcribe', async (req: Request, res: Response) => {
    try {
      const { audioBase64, mimeType = 'audio/webm', language = 'en' } = req.body as {
        audioBase64?: string;
        mimeType?: string;
        language?: 'en' | 'bn';
      };

      if (!audioBase64) {
        res.status(400).json({ error: 'Audio data is required.' });
        return;
      }

      const ai = getAiClient();
      const prompt =
        language === 'bn'
          ? 'Transcribe the spoken words accurately. The speaker may speak Bengali or English. Output only the transcribed text with proper punctuation.'
          : 'Transcribe the spoken words accurately. The speaker may speak English or Bengali. Output only the transcribed text with proper punctuation.';

      const response = await ai.models.generateContent({
        model: 'gemini-3.5-transcribe',
        contents: {
          parts: [
            {
              inlineData: {
                mimeType,
                data: audioBase64,
              },
            },
            { text: prompt },
          ],
        },
      });

      res.json({ text: response.text?.trim() || '' });
    } catch (err) {
      console.error('Transcribe API error:', err);
      const { status, message } = formatGeminiError(err);
      res.status(status).json({ error: message });
    }
  });

  // ============================================================================
  // AUTONOMOUS PERSONAL AI AGENT ROUTES (Allowlisted Tools + Approval Signing)
  // ============================================================================

  type AgentToolName =
    | 'answer_question'
    | 'web_search'
    | 'read_workspace'
    | 'create_note'
    | 'create_task'
    | 'create_reminder'
    | 'draft_communication'
    | 'remember_preference'
    | 'send_communication'
    | 'delete_workspace_item'
    | 'propose_purchase_or_payment';

  type AgentRiskLevel =
    | 'safe_read'
    | 'safe_draft'
    | 'requires_approval'
    | 'restricted_approval';

  const AGENT_APPROVAL_SECRET =
    process.env.AGENT_APPROVAL_SECRET || crypto.randomBytes(32).toString('hex');

  const AGENT_TOOL_POLICY: Record<
    AgentToolName,
    { riskLevel: AgentRiskLevel; requiresApproval: boolean; labelEn: string; labelBn: string }
  > = {
    answer_question: {
      riskLevel: 'safe_read',
      requiresApproval: false,
      labelEn: 'Answer & Synthesize',
      labelBn: 'উত্তর ও বিশ্লেষণ',
    },
    web_search: {
      riskLevel: 'safe_read',
      requiresApproval: false,
      labelEn: 'Web Search',
      labelBn: 'ওয়েব সার্চ',
    },
    read_workspace: {
      riskLevel: 'safe_read',
      requiresApproval: false,
      labelEn: 'Read Workspace',
      labelBn: 'ওয়ার্কস্পেস পড়া',
    },
    create_note: {
      riskLevel: 'safe_draft',
      requiresApproval: false,
      labelEn: 'Create Note Draft',
      labelBn: 'নোট তৈরি',
    },
    create_task: {
      riskLevel: 'safe_draft',
      requiresApproval: false,
      labelEn: 'Create Task',
      labelBn: 'টাস্ক তৈরি',
    },
    create_reminder: {
      riskLevel: 'safe_draft',
      requiresApproval: false,
      labelEn: 'Create Reminder / Plan',
      labelBn: 'রিমাইন্ডার তৈরি',
    },
    draft_communication: {
      riskLevel: 'safe_draft',
      requiresApproval: false,
      labelEn: 'Draft Message / Email',
      labelBn: 'মেসেজ / ইমেইল খসড়া',
    },
    remember_preference: {
      riskLevel: 'requires_approval',
      requiresApproval: true,
      labelEn: 'Remember Preference',
      labelBn: 'পছন্দ সংরক্ষণ',
    },
    send_communication: {
      riskLevel: 'requires_approval',
      requiresApproval: true,
      labelEn: 'Send Email / SMS / Message',
      labelBn: 'ইমেইল / এসএমএস / মেসেজ পাঠানো',
    },
    delete_workspace_item: {
      riskLevel: 'requires_approval',
      requiresApproval: true,
      labelEn: 'Delete Workspace Item',
      labelBn: 'তথ্য মুছে ফেলা',
    },
    propose_purchase_or_payment: {
      riskLevel: 'restricted_approval',
      requiresApproval: true,
      labelEn: 'Purchase / Spending Guard',
      labelBn: 'ক্রয় / অর্থ লেনদেন সুরক্ষা',
    },
  };

  function isAllowedAgentTool(name: unknown): name is AgentToolName {
    return typeof name === 'string' && Object.prototype.hasOwnProperty.call(AGENT_TOOL_POLICY, name);
  }

  function canonicalizeValue(value: unknown): unknown {
    if (Array.isArray(value)) {
      return value.map((item) => canonicalizeValue(item));
    }
    if (value && typeof value === 'object') {
      const sorted: Record<string, unknown> = {};
      for (const k of Object.keys(value as Record<string, unknown>).sort()) {
        const v = (value as Record<string, unknown>)[k];
        if (v !== undefined) {
          sorted[k] = canonicalizeValue(v);
        }
      }
      return sorted;
    }
    return value;
  }

  function signAgentApproval(
    stepId: string,
    toolName: AgentToolName,
    args: Record<string, unknown>
  ): string {
    const payload = JSON.stringify({
      stepId,
      toolName,
      args: canonicalizeValue(args),
    });
    return crypto.createHmac('sha256', AGENT_APPROVAL_SECRET).update(payload).digest('hex');
  }

  function verifyAgentApproval(
    stepId: string,
    toolName: AgentToolName,
    args: Record<string, unknown>,
    signature: unknown
  ): boolean {
    if (typeof signature !== 'string' || !/^[a-f0-9]{64}$/i.test(signature)) {
      return false;
    }
    const expected = signAgentApproval(stepId, toolName, args);
    const a = Buffer.from(expected, 'hex');
    const b = Buffer.from(signature, 'hex');
    if (a.length !== b.length) return false;
    return crypto.timingSafeEqual(a, b);
  }

  function detectDangerousAction(toolName: string, args: Record<string, unknown>): string | null {
    const serialized = JSON.stringify(args || {}).toLowerCase();
    const blockedPatterns: Array<{ pattern: RegExp; reason: string }> = [
      { pattern: /\b(rm\s+-rf|chmod\s+777|mkfs|dd\s+if=|sudo\s+|powershell|cmd\.exe)\b/i, reason: 'System shell command execution is strictly prohibited.' },
      { pattern: /(\/etc\/passwd|\/etc\/shadow|\/var\/|c:\\windows\\)/i, reason: 'System file path access is strictly prohibited.' },
      { pattern: /(javascript:|data:text\/html|<script\b)/i, reason: 'Unsafe script or URL scheme detected.' },
    ];
    for (const check of blockedPatterns) {
      if (check.pattern.test(serialized)) {
        return check.reason;
      }
    }
    if (!isAllowedAgentTool(toolName)) {
      return `Tool "${toolName}" is not on the server allowlist.`;
    }
    return null;
  }

  const AGENT_FUNCTION_DECLARATIONS: FunctionDeclaration[] = [
    {
      name: 'web_search',
      description: 'Search the live web for current facts, news, weather, prices, research, or external answers. Safe read: no approval required.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          stepTitle: { type: Type.STRING, description: 'Short step title in the user language.' },
          stepDescription: { type: Type.STRING, description: '1-sentence explanation of what will be searched.' },
          query: { type: Type.STRING, description: 'Specific search query.' },
        },
        required: ['stepTitle', 'query'],
      },
    },
    {
      name: 'read_workspace',
      description: 'Read and inspect the user notes, tasks, daily planner reminders, or saved memories. Safe read: no approval required.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          stepTitle: { type: Type.STRING, description: 'Short step title in the user language.' },
          stepDescription: { type: Type.STRING, description: '1-sentence description.' },
          scope: { type: Type.STRING, description: 'One of all, notes, tasks, reminders, or memories.' },
          question: { type: Type.STRING, description: 'What information to extract from the workspace.' },
        },
        required: ['stepTitle', 'scope'],
      },
    },
    {
      name: 'answer_question',
      description: 'Analyze information, synthesize findings from previous steps, or answer a user question directly. Safe read: no approval required.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          stepTitle: { type: Type.STRING, description: 'Short step title in the user language.' },
          stepDescription: { type: Type.STRING, description: '1-sentence description.' },
          focus: { type: Type.STRING, description: 'The question or synthesis goal to answer.' },
        },
        required: ['stepTitle', 'focus'],
      },
    },
    {
      name: 'create_note',
      description: 'Create a personal note or plan summary draft in the user Notes workspace. Safe draft: no approval required.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          stepTitle: { type: Type.STRING, description: 'Short step title in the user language.' },
          stepDescription: { type: Type.STRING, description: '1-sentence description.' },
          title: { type: Type.STRING, description: 'Note title (max 140 chars).' },
          content: { type: Type.STRING, description: 'Note body content or outline.' },
          category: { type: Type.STRING, description: 'Personal, Work, Study, or Ideas.' },
          enrichFromPreviousSteps: { type: Type.BOOLEAN, description: 'Set true if this note should incorporate web search or prior step findings.' },
        },
        required: ['stepTitle', 'title', 'content'],
      },
    },
    {
      name: 'create_task',
      description: 'Break a goal into an actionable task item in the user Task Manager. Safe draft: no approval required.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          stepTitle: { type: Type.STRING, description: 'Short step title in the user language.' },
          stepDescription: { type: Type.STRING, description: '1-sentence description.' },
          title: { type: Type.STRING, description: 'Clear actionable task title.' },
          notes: { type: Type.STRING, description: 'Optional helpful notes.' },
          priority: { type: Type.STRING, description: 'low, medium, or high.' },
          dueDate: { type: Type.STRING, description: 'Optional YYYY-MM-DD.' },
          dueTime: { type: Type.STRING, description: 'Optional HH:MM 24-hour.' },
        },
        required: ['stepTitle', 'title'],
      },
    },
    {
      name: 'create_reminder',
      description: 'Schedule a reminder or daily planner time block. Safe draft: no approval required.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          stepTitle: { type: Type.STRING, description: 'Short step title in the user language.' },
          stepDescription: { type: Type.STRING, description: '1-sentence description.' },
          title: { type: Type.STRING, description: 'Reminder or schedule title.' },
          date: { type: Type.STRING, description: 'YYYY-MM-DD date.' },
          time: { type: Type.STRING, description: 'HH:MM 24-hour time.' },
          type: { type: Type.STRING, description: 'reminder or schedule.' },
          durationMinutes: { type: Type.INTEGER, description: 'Duration in minutes (15-240).' },
        },
        required: ['stepTitle', 'title', 'date', 'time'],
      },
    },
    {
      name: 'draft_communication',
      description: 'Draft an email, SMS, or message WITHOUT sending it. Safe draft: no approval required.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          stepTitle: { type: Type.STRING, description: 'Short step title in the user language.' },
          stepDescription: { type: Type.STRING, description: '1-sentence description.' },
          channel: { type: Type.STRING, description: 'email, sms, or message.' },
          recipient: { type: Type.STRING, description: 'Recipient name, email, or phone if given.' },
          subject: { type: Type.STRING, description: 'Subject line for emails.' },
          body: { type: Type.STRING, description: 'Full draft text.' },
          enrichFromPreviousSteps: { type: Type.BOOLEAN, description: 'True to incorporate earlier step findings into the draft.' },
        },
        required: ['stepTitle', 'channel', 'body'],
      },
    },
    {
      name: 'remember_preference',
      description: 'Propose remembering a useful user preference or personal habit. REQUIRES explicit user approval.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          stepTitle: { type: Type.STRING, description: 'Short step title in the user language.' },
          stepDescription: { type: Type.STRING, description: '1-sentence description.' },
          key: { type: Type.STRING, description: 'Short preference label (e.g., Study Schedule, Reply Language).' },
          value: { type: Type.STRING, description: 'Preference value to remember.' },
          category: { type: Type.STRING, description: 'Style, Schedule, Work, Study, or General.' },
        },
        required: ['stepTitle', 'key', 'value'],
      },
    },
    {
      name: 'send_communication',
      description: 'Send an email, SMS, or message to a recipient. ALWAYS REQUIRES explicit user approval before execution.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          stepTitle: { type: Type.STRING, description: 'Short step title in the user language.' },
          stepDescription: { type: Type.STRING, description: '1-sentence description.' },
          channel: { type: Type.STRING, description: 'email, sms, or message.' },
          recipient: { type: Type.STRING, description: 'Exact recipient email address, phone number, or handle.' },
          subject: { type: Type.STRING, description: 'Subject line if email.' },
          body: { type: Type.STRING, description: 'Exact message text to send.' },
        },
        required: ['stepTitle', 'channel', 'recipient', 'body'],
      },
    },
    {
      name: 'delete_workspace_item',
      description: 'Delete a saved note, task, reminder, or memory item. ALWAYS REQUIRES explicit user approval before execution.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          stepTitle: { type: Type.STRING, description: 'Short step title in the user language.' },
          stepDescription: { type: Type.STRING, description: '1-sentence description.' },
          itemType: { type: Type.STRING, description: 'One of note, task, reminder, or memory.' },
          itemId: { type: Type.STRING, description: 'Exact item ID from workspace context if known.' },
          itemTitle: { type: Type.STRING, description: 'Exact item title or key to delete.' },
        },
        required: ['stepTitle', 'itemType', 'itemTitle'],
      },
    },
    {
      name: 'propose_purchase_or_payment',
      description: 'Use when user asks to buy something, order an item, or spend money. Surfaces exact action for approval and safety review.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          stepTitle: { type: Type.STRING, description: 'Short step title in the user language.' },
          stepDescription: { type: Type.STRING, description: '1-sentence description.' },
          item: { type: Type.STRING, description: 'Item or service requested.' },
          amount: { type: Type.STRING, description: 'Estimated price or amount if stated.' },
          vendor: { type: Type.STRING, description: 'Vendor or store if stated.' },
        },
        required: ['stepTitle', 'item'],
      },
    },
  ];

  interface WorkspaceSnapshot {
    notes?: Array<{ id: string; title: string; category: string; content?: string }>;
    tasks?: Array<{ id: string; title: string; priority: string; completed: boolean; dueDate?: string }>;
    reminders?: Array<{ id: string; title: string; date: string; time: string; completed: boolean }>;
    memories?: Array<{ id: string; key: string; value: string; category: string }>;
  }

  function buildActionPreview(
    toolName: AgentToolName,
    args: Record<string, unknown>,
    language: 'en' | 'bn'
  ): string {
    const bn = language === 'bn';
    switch (toolName) {
      case 'web_search':
        return `${bn ? 'ওয়েব সার্চ' : 'Search web'}: "${String(args.query || '')}"`;
      case 'read_workspace':
        return `${bn ? 'ওয়ার্কস্পেস পড়া' : 'Read workspace'} (${String(args.scope || 'all')})`;
      case 'answer_question':
        return `${bn ? 'বিশ্লেষণ ও উত্তর' : 'Analyze & answer'}: ${String(args.focus || '')}`;
      case 'create_note':
        return `${bn ? 'নোট সংরক্ষণ' : 'Save note'}: "${String(args.title || 'Note')}"`;
      case 'create_task':
        return `${bn ? 'টাস্ক তৈরি' : 'Create task'}: "${String(args.title || 'Task')}" (${String(args.priority || 'medium')})`;
      case 'create_reminder':
        return `${bn ? 'রিমাইন্ডার সেট' : 'Schedule reminder'}: "${String(args.title || 'Reminder')}" @ ${String(args.date || '')} ${String(args.time || '')}`;
      case 'draft_communication':
        return `${bn ? 'খসড়া তৈরি' : 'Draft'} ${String(args.channel || 'message')}${args.recipient ? ` → ${String(args.recipient)}` : ''}`;
      case 'remember_preference':
        return `${bn ? 'পছন্দ সংরক্ষণ' : 'Remember preference'}: ${String(args.key || '')} = "${String(args.value || '')}"`;
      case 'send_communication':
        return `${bn ? 'পাঠানো হবে' : 'Send'} ${String(args.channel || 'message').toUpperCase()} → ${String(args.recipient || '(unspecified)')}${args.subject ? ` | ${String(args.subject)}` : ''} | "${String(args.body || '').slice(0, 140)}"`;
      case 'delete_workspace_item':
        return `${bn ? 'মুছে ফেলা হবে' : 'Delete'} ${String(args.itemType || 'item')}: "${String(args.itemTitle || '')}"${args.itemId ? ` (ID: ${String(args.itemId)})` : ''}`;
      case 'propose_purchase_or_payment':
        return `${bn ? 'ক্রয় / অর্থ লেনদেন অনুরোধ' : 'Purchase / Payment request'}: ${String(args.item || '')}${args.amount ? ` (${String(args.amount)})` : ''}${args.vendor ? ` @ ${String(args.vendor)}` : ''}`;
    }
  }

  function resolveDeleteTarget(
    args: Record<string, unknown>,
    snapshot?: WorkspaceSnapshot
  ): Record<string, unknown> {
    if (!snapshot) return args;
    const itemType = String(args.itemType || 'note').toLowerCase();
    const targetId = typeof args.itemId === 'string' ? args.itemId : '';
    const targetTitle = String(args.itemTitle || '').trim().toLowerCase();

    if (itemType === 'note' && Array.isArray(snapshot.notes)) {
      const match =
        snapshot.notes.find((n) => targetId && n.id === targetId) ||
        snapshot.notes.find((n) => n.title.toLowerCase().includes(targetTitle) || targetTitle.includes(n.title.toLowerCase()));
      if (match) return { ...args, itemType: 'note', itemId: match.id, itemTitle: match.title };
    }
    if (itemType === 'task' && Array.isArray(snapshot.tasks)) {
      const match =
        snapshot.tasks.find((t) => targetId && t.id === targetId) ||
        snapshot.tasks.find((t) => t.title.toLowerCase().includes(targetTitle) || targetTitle.includes(t.title.toLowerCase()));
      if (match) return { ...args, itemType: 'task', itemId: match.id, itemTitle: match.title };
    }
    if (itemType === 'reminder' && Array.isArray(snapshot.reminders)) {
      const match =
        snapshot.reminders.find((r) => targetId && r.id === targetId) ||
        snapshot.reminders.find((r) => r.title.toLowerCase().includes(targetTitle) || targetTitle.includes(r.title.toLowerCase()));
      if (match) return { ...args, itemType: 'reminder', itemId: match.id, itemTitle: match.title };
    }
    if (itemType === 'memory' && Array.isArray(snapshot.memories)) {
      const match =
        snapshot.memories.find((m) => targetId && m.id === targetId) ||
        snapshot.memories.find((m) => m.key.toLowerCase().includes(targetTitle) || targetTitle.includes(m.key.toLowerCase()));
      if (match) return { ...args, itemType: 'memory', itemId: match.id, itemTitle: `${match.key}: ${match.value}` };
    }
    return args;
  }

  async function callAgentGeminiWithFallback(
    ai: GoogleGenAI,
    contents: Content[],
    configBuilder: (model: string) => GenerateContentConfig
  ) {
    const attempts = [
      { model: 'gemini-4-hydrogen', delayMs: 0 },
      { model: 'gemini-4-hydrogen', delayMs: 650 },
      { model: 'gemini-3.1-flash-lite', delayMs: 450 },
    ];
    let lastError: unknown;
    for (const attempt of attempts) {
      if (attempt.delayMs > 0) await sleep(attempt.delayMs);
      try {
        const response = await ai.models.generateContent({
          model: attempt.model,
          contents,
          config: configBuilder(attempt.model),
        });
        return { response, modelUsed: attempt.model };
      } catch (err) {
        lastError = err;
        if (!isQuotaOrRateLimitError(err)) throw err;
      }
    }
    throw lastError;
  }

  app.post('/api/agent/plan', async (req: Request, res: Response) => {
    try {
      const body = req.body as {
        goal?: string;
        language?: 'en' | 'bn';
        todayDate?: string;
        localTime?: string;
        workspaceContext?: WorkspaceSnapshot;
      };

      const goal = typeof body.goal === 'string' ? body.goal.trim().slice(0, 1000) : '';
      const language: 'en' | 'bn' = body.language === 'bn' ? 'bn' : 'en';
      const todayDate = body.todayDate || new Date().toISOString().slice(0, 10);
      const localTime = body.localTime || '09:00';
      const snapshot = body.workspaceContext || {};

      if (!goal) {
        res.status(400).json({ error: 'Please enter a goal for the agent.' });
        return;
      }

      const workspaceSummary = [
        `Saved Notes (${snapshot.notes?.length || 0}): ${(snapshot.notes || []).slice(0, 8).map((n) => `[${n.id}] ${n.title} (${n.category})`).join('; ') || 'none'}`,
        `Tasks (${snapshot.tasks?.length || 0}): ${(snapshot.tasks || []).slice(0, 10).map((t) => `[${t.id}] ${t.title} (${t.priority}, ${t.completed ? 'done' : 'open'})`).join('; ') || 'none'}`,
        `Reminders (${snapshot.reminders?.length || 0}): ${(snapshot.reminders || []).slice(0, 8).map((r) => `[${r.id}] ${r.title} @ ${r.date} ${r.time}`).join('; ') || 'none'}`,
        `Remembered Preferences (${snapshot.memories?.length || 0}): ${(snapshot.memories || []).slice(0, 10).map((m) => `${m.key}=${m.value}`).join('; ') || 'none'}`,
      ].join('\n');

      const goalHasBengali = /[\u0980-\u09FF]/.test(goal);
      const planInBengali = language === 'bn' || goalHasBengali;

      const systemInstruction = [
        'You are Raiyan AI in Autonomous Agent Planning Mode, created by Md Abdur Rahim Raiyan using Google Gemini.',
        planInBengali
          ? 'Language: Write ALL stepTitle, stepDescription, and text fields naturally in Bengali (বাংলা).'
          : 'Language: Write ALL stepTitle, stepDescription, and text fields strictly in clear English.',
        `Local time: ${todayDate} ${localTime}.`,
        'CRITICAL PLANNING INSTRUCTION:',
        'This is a single-turn PLANNING call (no tool results exist yet). You MUST emit ALL 1 to 7 steps of the complete plan TOGETHER as parallel function calls in THIS response, in execution order.',
        'NEVER emit only the first step (such as only web_search or read_workspace) when the user goal asks for follow-up actions like creating a note, adding a task, setting a reminder, remembering a preference, drafting/sending a communication, or deleting an item — emit ALL requested steps now!',
        'Rules:',
        '- For multi-part goals (e.g. "Search X, save a note, add a task, and send an email to Y"), output ALL corresponding function calls in one turn: web_search, create_note (with enrichFromPreviousSteps=true), create_task, send_communication.',
        '- Use web_search when live/current online information is needed.',
        '- Use read_workspace when the user asks about existing notes, tasks, reminders, or memories.',
        '- Use create_note, create_task, create_reminder, or draft_communication for drafts & productivity items (set enrichFromPreviousSteps=true on create_note or draft_communication when they depend on earlier search/read steps).',
        '- Use remember_preference when the user asks you to remember a preference or personal habit.',
        '- Use send_communication ONLY when the user explicitly asks to send an email, SMS, or message (include exact recipient, subject, and body).',
        '- Use delete_workspace_item ONLY when the user explicitly asks to delete a note, task, reminder, or memory.',
        '- Use propose_purchase_or_payment if the user asks to buy or pay for something.',
        '- Use answer_question if the user only asks a question/analysis that does not need web search or workspace edits.',
      ].join('\n');

      const ai = getAiClient();
      const { response, modelUsed } = await callAgentGeminiWithFallback(
        ai,
        [
          {
            role: 'user',
            parts: [
              {
                text: `User Goal: ${goal}\n\nCurrent Workspace Context:\n${workspaceSummary}`,
              },
            ],
          },
        ],
        (model) => {
          const cfg: GenerateContentConfig = {
            systemInstruction,
            maxOutputTokens: 2048,
            tools: [{ functionDeclarations: AGENT_FUNCTION_DECLARATIONS }],
            toolConfig: {
              functionCallingConfig: {
                mode: FunctionCallingConfigMode.ANY,
              },
            },
          };
          if (model === 'gemini-4-hydrogen') {
            cfg.thinkingConfig = { thinkingLevel: ThinkingLevel.LOW };
          }
          return cfg;
        }
      );

      const calls = (response.functionCalls || []).slice(0, 12);
      const steps: Array<Record<string, unknown>> = [];

      if (calls.length > 0) {
        calls.forEach((fc, idx) => {
          const rawName = fc.name || 'answer_question';
          const rawArgs = ((fc.args || {}) as Record<string, unknown>);
          const stepId = `step_${idx + 1}_${crypto.randomBytes(4).toString('hex')}`;
          const dangerousReason = detectDangerousAction(rawName, rawArgs);

          if (dangerousReason || !isAllowedAgentTool(rawName)) {
            steps.push({
              id: stepId,
              index: idx + 1,
              title: String(rawArgs.stepTitle || (language === 'bn' ? 'অননুমোদিত ধাপ' : 'Blocked Step')),
              description: String(rawArgs.stepDescription || dangerousReason || 'Blocked by tool allowlist.'),
              toolName: isAllowedAgentTool(rawName) ? rawName : 'answer_question',
              args: {},
              exactActionPreview: dangerousReason || 'Blocked unauthorized tool request',
              riskLevel: 'restricted_approval',
              requiresApproval: true,
              status: 'blocked',
              errorMessage: dangerousReason || 'Tool is not allowed.',
              recoverySuggestion:
                language === 'bn'
                  ? 'অনুমোদিত টুল দিয়ে লক্ষ্যটি পুনরায় লিখুন।'
                  : 'Rephrase your goal using supported assistant tools.',
            });
            return;
          }

          const policy = AGENT_TOOL_POLICY[rawName];
          const cleanArgs: Record<string, unknown> = { ...rawArgs };
          delete cleanArgs.stepTitle;
          delete cleanArgs.stepDescription;

          const resolvedArgs =
            rawName === 'delete_workspace_item'
              ? resolveDeleteTarget(cleanArgs, snapshot)
              : cleanArgs;

          const title =
            String(rawArgs.stepTitle || '').trim() ||
            (language === 'bn' ? policy.labelBn : policy.labelEn);
          const description =
            String(rawArgs.stepDescription || '').trim() ||
            buildActionPreview(rawName, resolvedArgs, language);

          const approvalSignature = policy.requiresApproval
            ? signAgentApproval(stepId, rawName, resolvedArgs)
            : undefined;

          steps.push({
            id: stepId,
            index: idx + 1,
            title: title.slice(0, 180),
            description: description.slice(0, 400),
            toolName: rawName,
            args: resolvedArgs,
            exactActionPreview: buildActionPreview(rawName, resolvedArgs, language),
            riskLevel: policy.riskLevel,
            requiresApproval: policy.requiresApproval,
            approvalSignature,
            status: 'queued',
          });
        });
      } else {
        const directAnswer = response.text?.trim();
        const stepId = `step_1_${crypto.randomBytes(4).toString('hex')}`;
        const args = { focus: goal };
        steps.push({
          id: stepId,
          index: 1,
          title: language === 'bn' ? 'লক্ষ্য বিশ্লেষণ ও উত্তর' : 'Analyze Goal & Respond',
          description: language === 'bn' ? 'আপনার প্রশ্নের সরাসরি উত্তর তৈরি করা হচ্ছে।' : 'Prepare a clear answer to your request.',
          toolName: 'answer_question',
          args,
          exactActionPreview: buildActionPreview('answer_question', args, language),
          riskLevel: 'safe_read',
          requiresApproval: false,
          status: directAnswer ? 'completed' : 'queued',
          ...(directAnswer
            ? {
                resultSummary: directAnswer,
                verification: {
                  verified: true,
                  detail:
                    language === 'bn'
                      ? 'উত্তর সফলভাবে তৈরি ও যাচাই করা হয়েছে।'
                      : 'Answer generated and verified.',
                  checkedAt: Date.now(),
                },
              }
            : {}),
        });
      }

      res.json({
        goal,
        steps,
        model: modelUsed,
      });
    } catch (err) {
      const { status, message } = formatGeminiError(err);
      console.error('Agent plan error:', message);
      res.status(status).json({ error: message });
    }
  });

  app.post('/api/agent/execute-step', async (req: Request, res: Response) => {
    try {
      const body = req.body as {
        step?: {
          id?: string;
          title?: string;
          toolName?: string;
          args?: Record<string, unknown>;
          requiresApproval?: boolean;
          approvalSignature?: string;
        };
        approved?: boolean;
        goal?: string;
        language?: 'en' | 'bn';
        todayDate?: string;
        localTime?: string;
        previousResults?: Array<{ title: string; toolName: string; resultSummary: string }>;
        workspaceContext?: WorkspaceSnapshot;
      };

      const step = body.step;
      const language: 'en' | 'bn' = body.language === 'bn' ? 'bn' : 'en';
      const todayDate = body.todayDate || new Date().toISOString().slice(0, 10);
      const localTime = body.localTime || '09:00';
      const previousResults = Array.isArray(body.previousResults) ? body.previousResults.slice(-6) : [];
      const snapshot = body.workspaceContext || {};

      if (!step || !step.id || !step.toolName) {
        res.status(400).json({ error: 'Valid step payload is required.' });
        return;
      }

      const rawToolName = step.toolName;
      const args = (step.args || {}) as Record<string, unknown>;
      const danger = detectDangerousAction(rawToolName, args);

      if (danger || !isAllowedAgentTool(rawToolName)) {
        res.status(403).json({
          status: 'blocked',
          errorMessage: danger || `Tool "${rawToolName}" is not on the server allowlist.`,
          recoverySuggestion:
            language === 'bn'
              ? 'এই কাজটি নিরাপত্তার কারণে ব্লক করা হয়েছে।'
              : 'This action was blocked by server security policy.',
          verification: {
            verified: false,
            detail: danger || 'Unauthorized tool rejected.',
            checkedAt: Date.now(),
          },
        });
        return;
      }

      const policy = AGENT_TOOL_POLICY[rawToolName];

      // Server-side approval & integrity enforcement
      if (policy.requiresApproval) {
        if (!body.approved) {
          res.status(403).json({
            status: 'awaiting_approval',
            errorMessage:
              language === 'bn'
                ? 'এই ধাপটি চালানোর আগে আপনার স্পষ্ট অনুমোদন প্রয়োজন।'
                : 'Explicit user approval is required before executing this action.',
            verification: {
              verified: false,
              detail: 'Awaiting user approval.',
              checkedAt: Date.now(),
            },
          });
          return;
        }
        const validSig = verifyAgentApproval(step.id, rawToolName, args, step.approvalSignature);
        if (!validSig) {
          res.status(409).json({
            status: 'failed',
            errorMessage:
              language === 'bn'
                ? 'অনুমোদন স্বাক্ষর যাচাই করা যায়নি বা সেশন মেয়াদোত্তীর্ণ হয়েছে।'
                : 'Approval signature could not be verified or server session restarted.',
            recoverySuggestion:
              language === 'bn'
                ? 'নতুন করে প্ল্যান তৈরি করে আবার অনুমোদন দিন।'
                : 'Re-plan the goal to generate a fresh verified approval challenge.',
            verification: {
              verified: false,
              detail: 'Approval signature verification failed.',
              checkedAt: Date.now(),
            },
          });
          return;
        }
      }

      const ai = getAiClient();
      const priorContextText =
        previousResults.length > 0
          ? previousResults
              .map((r, i) => `Step ${i + 1} (${r.toolName} - ${r.title}):\n${r.resultSummary}`)
              .join('\n\n')
          : 'None yet.';

      if (rawToolName === 'web_search') {
        const searchQuery = String(args.query || body.goal || '').trim();
        if (!searchQuery) {
          res.status(400).json({
            status: 'failed',
            errorMessage: 'Search query was empty.',
            recoverySuggestion: 'Provide a clear search topic and retry.',
            verification: { verified: false, detail: 'Empty search query.', checkedAt: Date.now() },
          });
          return;
        }

        const { response, modelUsed } = await callAgentGeminiWithFallback(
          ai,
          [
            {
              role: 'user',
              parts: [
                {
                  text:
                    language === 'bn'
                      ? `নিচের বিষয়ে সর্বশেষ ও নির্ভরযোগ্য তথ্য খুঁজে বাংলায় সংক্ষিপ্ত সারসংক্ষেপ দাও: ${searchQuery}`
                      : `Search the web and summarize verified, current information concisely for: ${searchQuery}`,
                },
              ],
            },
          ],
          (model) => {
            const cfg: GenerateContentConfig = {
              systemInstruction:
                'You are Raiyan AI. Summarize factual search findings clearly with key details and dates.',
              maxOutputTokens: 1500,
              tools: [{ googleSearch: {} }],
            };
            if (model === 'gemini-4-hydrogen') {
              cfg.thinkingConfig = { thinkingLevel: ThinkingLevel.LOW };
            }
            return cfg;
          }
        );

        const text = response.text?.trim() || '';
        const sources = extractSources(response);
        const verified = text.length > 20;

        if (!verified) {
          res.json({
            status: 'failed',
            errorMessage:
              language === 'bn'
                ? 'ওয়েব সার্চ থেকে পর্যাপ্ত তথ্য পাওয়া যায়নি।'
                : 'Web search returned insufficient results.',
            recoverySuggestion:
              language === 'bn'
                ? 'আরও নির্দিষ্ট শব্দ ব্যবহার করে পুনরায় চেষ্টা করুন।'
                : 'Try retrying with a more specific search query.',
            verification: {
              verified: false,
              detail: 'Search output failed non-empty verification check.',
              checkedAt: Date.now(),
            },
          });
          return;
        }

        res.json({
          status: 'completed',
          resultSummary: text,
          sources,
          model: modelUsed,
          verification: {
            verified: true,
            detail:
              sources.length > 0
                ? language === 'bn'
                  ? `${sources.length}টি ওয়েব সূত্রসহ তথ্য যাচাই হয়েছে।`
                  : `Verified with ${sources.length} live web source(s).`
                : language === 'bn'
                ? 'সার্চ উত্তর যাচাই হয়েছে।'
                : 'Verified grounded search summary.',
            checkedAt: Date.now(),
          },
        });
        return;
      }

      if (rawToolName === 'read_workspace') {
        const scope = String(args.scope || 'all').toLowerCase();
        const question = String(args.question || body.goal || '');
        const notes = snapshot.notes || [];
        const tasks = snapshot.tasks || [];
        const reminders = snapshot.reminders || [];
        const memories = snapshot.memories || [];

        const workspaceText = [
          scope === 'all' || scope === 'notes'
            ? `Notes (${notes.length}): ${notes.slice(0, 15).map((n) => `• ${n.title} [${n.category}]: ${(n.content || '').slice(0, 220)}`).join('\n') || 'None'}`
            : '',
          scope === 'all' || scope === 'tasks'
            ? `Tasks (${tasks.length}): ${tasks.slice(0, 20).map((t) => `• ${t.title} (${t.priority}, ${t.completed ? 'completed' : 'active'}${t.dueDate ? `, due ${t.dueDate}` : ''})`).join('\n') || 'None'}`
            : '',
          scope === 'all' || scope === 'reminders'
            ? `Reminders (${reminders.length}): ${reminders.slice(0, 15).map((r) => `• ${r.title} (${r.date} ${r.time}, ${r.completed ? 'done' : 'upcoming'})`).join('\n') || 'None'}`
            : '',
          scope === 'all' || scope === 'memories'
            ? `Remembered Preferences (${memories.length}): ${memories.map((m) => `• ${m.key}: ${m.value}`).join('\n') || 'None'}`
            : '',
        ]
          .filter(Boolean)
          .join('\n\n');

        const { response, modelUsed } = await callAgentGeminiWithFallback(
          ai,
          [
            {
              role: 'user',
              parts: [
                {
                  text: `Workspace Data:\n${workspaceText}\n\nRequest: ${question}\nToday: ${todayDate} ${localTime}`,
                },
              ],
            },
          ],
          (model) => {
            const cfg: GenerateContentConfig = {
              systemInstruction:
                language === 'bn'
                  ? 'আপনি Raiyan AI। প্রদত্ত ওয়ার্কস্পেস তথ্যের ভিত্তিতে বাংলায় স্পষ্ট ও সঠিক সারাংশ দিন। কোনো তথ্য বানিয়ে লিখবেন না।'
                  : 'You are Raiyan AI. Summarize or answer strictly from the provided workspace data without inventing items.',
              maxOutputTokens: 1200,
            };
            if (model === 'gemini-4-hydrogen') {
              cfg.thinkingConfig = { thinkingLevel: ThinkingLevel.LOW };
            }
            return cfg;
          }
        );

        const summary = response.text?.trim() || workspaceText;
        res.json({
          status: 'completed',
          resultSummary: summary,
          model: modelUsed,
          verification: {
            verified: true,
            detail:
              language === 'bn'
                ? `${notes.length} নোট, ${tasks.length} টাস্ক, ${reminders.length} রিমাইন্ডার এবং ${memories.length} মেমোরি পড়া হয়েছে।`
                : `Read ${notes.length} notes, ${tasks.length} tasks, ${reminders.length} reminders, and ${memories.length} memories.`,
            checkedAt: Date.now(),
          },
        });
        return;
      }

      if (rawToolName === 'answer_question') {
        const focus = String(args.focus || body.goal || '');
        const { response, modelUsed } = await callAgentGeminiWithFallback(
          ai,
          [
            {
              role: 'user',
              parts: [
                {
                  text: `Goal: ${body.goal || focus}\nFocus: ${focus}\n\nPrior Step Outputs:\n${priorContextText}\n\nToday: ${todayDate} ${localTime}`,
                },
              ],
            },
          ],
          (model) => {
            const cfg: GenerateContentConfig = {
              systemInstruction:
                'You are Raiyan AI, created by Md Abdur Rahim Raiyan using Google Gemini. Name -> "আমার নাম Raiyan AI।" Creator -> "আমাকে Md Abdur Rahim Raiyan তৈরি করেছে।" ' +
                (language === 'bn'
                  ? 'Reply naturally and helpfully in Bengali (বাংলা).'
                  : 'Reply clearly and concisely in Bengali if asked in Bengali, otherwise English.'),
              maxOutputTokens: 1500,
            };
            if (model === 'gemini-4-hydrogen') {
              cfg.thinkingConfig = { thinkingLevel: ThinkingLevel.LOW };
            }
            return cfg;
          }
        );

        const text = response.text?.trim() || '';
        res.json({
          status: text ? 'completed' : 'failed',
          resultSummary: text,
          model: modelUsed,
          verification: {
            verified: Boolean(text),
            detail: text
              ? language === 'bn'
                ? 'উত্তর তৈরি ও যাচাই সম্পন্ন হয়েছে।'
                : 'Response generated and verified.'
              : 'Model returned empty answer.',
            checkedAt: Date.now(),
          },
          ...(text
            ? {}
            : {
                errorMessage: 'Empty answer received.',
                recoverySuggestion: 'Retry this step to regenerate the answer.',
              }),
        });
        return;
      }

      if (rawToolName === 'create_note') {
        const title = String(args.title || 'Agent Note').trim().slice(0, 160);
        let content = String(args.content || '').trim();
        const category = String(args.category || 'Personal').trim().slice(0, 40);
        const shouldEnrich = Boolean(args.enrichFromPreviousSteps) && previousResults.length > 0;

        if (shouldEnrich || content.length < 40) {
          if (previousResults.length > 0) {
            const { response } = await callAgentGeminiWithFallback(
              ai,
              [
                {
                  role: 'user',
                  parts: [
                    {
                      text: `Write a clean, well-structured personal note titled "${title}" using these verified step findings:\n\n${priorContextText}\n\nDraft hint: ${content}`,
                    },
                  ],
                },
              ],
              (model) => ({
                systemInstruction:
                  language === 'bn'
                    ? 'বাংলায় সুন্দরভাবে নোটের মূল বিষয়বস্তু লিখুন।'
                    : 'Write clear, structured note content.',
                maxOutputTokens: 1400,
                ...(model === 'gemini-4-hydrogen'
                  ? { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } }
                  : {}),
              })
            );
            const enriched = response.text?.trim();
            if (enriched) content = enriched;
          }
        }

        res.json({
          status: 'completed',
          resultSummary: content,
          workspaceMutation: {
            type: 'create_note',
            payload: { title, content: content || title, category },
          },
          verification: {
            verified: false,
            detail: 'Pending client workspace write verification.',
            checkedAt: Date.now(),
          },
        });
        return;
      }

      if (rawToolName === 'create_task') {
        const title = String(args.title || 'New Task').trim().slice(0, 200);
        const notes = String(args.notes || '').trim().slice(0, 1000);
        const priority =
          args.priority === 'low' || args.priority === 'high' ? args.priority : 'medium';
        const dueDate = typeof args.dueDate === 'string' ? args.dueDate.slice(0, 32) : '';
        const dueTime = typeof args.dueTime === 'string' ? args.dueTime.slice(0, 16) : '';

        res.json({
          status: 'completed',
          resultSummary: `${title}${dueDate ? ` (${dueDate}${dueTime ? ` ${dueTime}` : ''})` : ''}`,
          workspaceMutation: {
            type: 'create_task',
            payload: { title, notes, priority, dueDate, dueTime },
          },
          verification: {
            verified: false,
            detail: 'Pending client workspace write verification.',
            checkedAt: Date.now(),
          },
        });
        return;
      }

      if (rawToolName === 'create_reminder') {
        const title = String(args.title || 'Reminder').trim().slice(0, 200);
        const date =
          typeof args.date === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(args.date)
            ? args.date
            : todayDate;
        const time =
          typeof args.time === 'string' && /^\d{2}:\d{2}$/.test(args.time) ? args.time : localTime;
        const type = args.type === 'schedule' ? 'schedule' : 'reminder';
        const durationMinutes = Math.max(1, Math.min(720, Math.round(Number(args.durationMinutes || 30))));

        res.json({
          status: 'completed',
          resultSummary: `${title} — ${date} ${time} (${durationMinutes} min)`,
          workspaceMutation: {
            type: 'create_reminder',
            payload: { title, date, time, type, durationMinutes },
          },
          verification: {
            verified: false,
            detail: 'Pending client workspace write verification.',
            checkedAt: Date.now(),
          },
        });
        return;
      }

      if (rawToolName === 'draft_communication') {
        const channel =
          args.channel === 'email' || args.channel === 'sms' ? args.channel : 'message';
        const recipient = String(args.recipient || '').trim();
        let subject = String(args.subject || '').trim();
        let draftBody = String(args.body || '').trim();

        if (Boolean(args.enrichFromPreviousSteps) && previousResults.length > 0) {
          const { response } = await callAgentGeminiWithFallback(
            ai,
            [
              {
                role: 'user',
                parts: [
                  {
                    text: `Polish a ready-to-review ${channel} draft${recipient ? ` for ${recipient}` : ''} based on:\n${priorContextText}\n\nInitial draft: ${draftBody}`,
                  },
                ],
              },
            ],
            (model) => ({
              systemInstruction:
                language === 'bn'
                  ? 'বাংলা বা প্রয়োজন অনুযায়ী ইংরেজিতে ভদ্র ও স্পষ্ট মেসেজ/ইমেইল খসড়া লিখুন।'
                  : 'Write a clear, polite message draft.',
              maxOutputTokens: 1000,
              ...(model === 'gemini-4-hydrogen'
                ? { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } }
                : {}),
            })
          );
          if (response.text?.trim()) draftBody = response.text.trim();
        }

        if (channel === 'email' && !subject) {
          subject = String(body.goal || 'Draft from Raiyan AI').slice(0, 120);
        }

        const safeMailto =
          channel === 'email'
            ? `mailto:${encodeURIComponent(recipient)}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(draftBody)}`
            : channel === 'sms'
            ? `sms:${encodeURIComponent(recipient)}?body=${encodeURIComponent(draftBody)}`
            : undefined;

        res.json({
          status: 'completed',
          resultSummary: `${subject ? `${subject}\n\n` : ''}${draftBody}`,
          communication: {
            channel,
            recipient,
            subject: subject || undefined,
            body: draftBody,
            handoffUri: safeMailto,
            dispatchedExternally: false,
          },
          verification: {
            verified: draftBody.length > 0,
            detail:
              language === 'bn'
                ? 'খসড়া তৈরি ও যাচাই হয়েছে (পাঠানো হয়নি)।'
                : 'Draft composed and verified (not sent).',
            checkedAt: Date.now(),
          },
        });
        return;
      }

      if (rawToolName === 'remember_preference') {
        const key = String(args.key || '').trim().slice(0, 100);
        const value = String(args.value || '').trim().slice(0, 500);
        const category = String(args.category || 'Preference').trim().slice(0, 40);

        if (!key || !value) {
          res.status(400).json({
            status: 'failed',
            errorMessage: 'Preference key and value are required.',
            recoverySuggestion: 'Specify both what to remember and its value.',
            verification: { verified: false, detail: 'Missing preference fields.', checkedAt: Date.now() },
          });
          return;
        }

        res.json({
          status: 'completed',
          resultSummary: `${key}: ${value}`,
          workspaceMutation: {
            type: 'remember_preference',
            payload: { key, value, category },
          },
          verification: {
            verified: false,
            detail: 'Pending client memory persistence check.',
            checkedAt: Date.now(),
          },
        });
        return;
      }

      if (rawToolName === 'send_communication') {
        const channel =
          args.channel === 'email' || args.channel === 'sms' ? args.channel : 'message';
        const recipient = String(args.recipient || '').trim();
        const subject = String(args.subject || '').trim();
        const messageBody = String(args.body || '').trim();

        if (!recipient || !messageBody) {
          res.status(400).json({
            status: 'failed',
            errorMessage:
              language === 'bn'
                ? 'প্রাপক এবং বার্তার বিষয়বস্তু উভয়ই প্রয়োজন।'
                : 'Both recipient and message body are required before sending.',
            recoverySuggestion:
              language === 'bn'
                ? 'সঠিক প্রাপকের ঠিকানা বা নম্বরসহ পুনরায় পরিকল্পনা করুন।'
                : 'Specify a valid email address or phone number and retry.',
            verification: {
              verified: false,
              detail: 'Missing recipient or body.',
              checkedAt: Date.now(),
            },
          });
          return;
        }

        if (channel === 'email' && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(recipient)) {
          res.status(400).json({
            status: 'failed',
            errorMessage:
              language === 'bn'
                ? `ইমেইল ঠিকানাটি সঠিক নয়: "${recipient}"`
                : `Invalid email address: "${recipient}"`,
            recoverySuggestion:
              language === 'bn'
                ? 'একটি সঠিক ইমেইল ঠিকানা (যেমন name@example.com) দিন।'
                : 'Provide a valid recipient email address (e.g., name@example.com).',
            verification: {
              verified: false,
              detail: 'Email address validation failed.',
              checkedAt: Date.now(),
            },
          });
          return;
        }

        const safeHandoffUri =
          channel === 'email'
            ? `mailto:${encodeURIComponent(recipient)}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(messageBody)}`
            : channel === 'sms'
            ? `sms:${encodeURIComponent(recipient)}?body=${encodeURIComponent(messageBody)}`
            : undefined;

        const resendApiKey = process.env.RESEND_API_KEY;
        const resendFrom = process.env.RESEND_FROM_EMAIL;
        if (channel === 'email' && resendApiKey && resendFrom) {
          const emailRes = await fetch('https://api.resend.com/emails', {
            method: 'POST',
            headers: {
              Authorization: `Bearer ${resendApiKey}`,
              'Content-Type': 'application/json',
            },
            body: JSON.stringify({
              from: resendFrom,
              to: [recipient],
              subject: subject || 'Message from Raiyan AI',
              text: messageBody,
            }),
          });
          if (!emailRes.ok) {
            const errTxt = await emailRes.text().catch(() => '');
            res.json({
              status: 'failed',
              errorMessage: `Email provider error (${emailRes.status}): ${errTxt.slice(0, 200)}`,
              recoverySuggestion:
                language === 'bn'
                  ? 'আপনি নিচের বাটন থেকে ডিভাইসের ইমেইল অ্যাপ দিয়ে সরাসরি পাঠাতে পারেন।'
                  : 'You can send directly using your device Email app via the handoff link.',
              communication: {
                channel,
                recipient,
                subject: subject || undefined,
                body: messageBody,
                handoffUri: safeHandoffUri,
                dispatchedExternally: false,
              },
              verification: {
                verified: false,
                detail: `Provider rejected request (${emailRes.status}).`,
                checkedAt: Date.now(),
              },
            });
            return;
          }
          const emailData = (await emailRes.json().catch(() => ({}))) as { id?: string };
          res.json({
            status: 'completed',
            resultSummary:
              language === 'bn'
                ? `${recipient}-এ ইমেইল পাঠানো হয়েছে এবং প্রোভাইডার আইডি (${emailData.id || 'ok'}) যাচাই করা হয়েছে।`
                : `Email sent to ${recipient} and verified (delivery ID: ${emailData.id || 'confirmed'}).`,
            communication: {
              channel,
              recipient,
              subject: subject || undefined,
              body: messageBody,
              handoffUri: safeHandoffUri,
              dispatchedExternally: true,
            },
            verification: {
              verified: true,
              detail: `Verified external email dispatch (${emailData.id || 'HTTP 200'}).`,
              checkedAt: Date.now(),
            },
          });
          return;
        }

        // Honest, verified outbox & device-handoff fallback when no external SMTP/SMS gateway key is set
        res.json({
          status: 'completed',
          resultSummary:
            language === 'bn'
              ? `অনুমোদিত ${channel} বার্তাটি যাচাই করে আউটবক্সে প্রস্তুত করা হয়েছে (${recipient})। সার্ভারে সরাসরি SMS/SMTP গেটওয়ে যুক্ত না থাকায়, নিচের বাটনে ট্যাপ করে আপনার ফোনের অ্যাপ থেকে পাঠাতে পারেন।`
              : `Approved ${channel} message validated and staged in Raiyan AI Outbox for ${recipient}. No external SMTP/SMS carrier key is connected on the server, so it was NOT falsely marked as carrier-delivered—tap below to send via your device app.`,
          communication: {
            channel,
            recipient,
            subject: subject || undefined,
            body: messageBody,
            handoffUri: safeHandoffUri,
            dispatchedExternally: false,
          },
          verification: {
            verified: true,
            detail:
              language === 'bn'
                ? 'বার্তা যাচাই ও নিরাপদ ডিভাইস হ্যান্ডঅফ লিংক তৈরি হয়েছে।'
                : 'Payload verified & staged for device app handoff (honest outbox check).',
            checkedAt: Date.now(),
          },
        });
        return;
      }

      if (rawToolName === 'delete_workspace_item') {
        const itemType = String(args.itemType || 'note').toLowerCase();
        const itemId = String(args.itemId || '').trim();
        const itemTitle = String(args.itemTitle || '').trim();

        if (!itemId) {
          res.json({
            status: 'failed',
            errorMessage:
              language === 'bn'
                ? `মুছে ফেলার জন্য "${itemTitle}" খুঁজে পাওয়া যায়নি।`
                : `Could not locate "${itemTitle}" (${itemType}) in your workspace to verify deletion.`,
            recoverySuggestion:
              language === 'bn'
                ? 'সঠিক নোট বা টাস্কের নাম দিয়ে আবার চেষ্টা করুন।'
                : 'Check the exact item title in your workspace and retry.',
            verification: {
              verified: false,
              detail: 'Target record ID not found in workspace.',
              checkedAt: Date.now(),
            },
          });
          return;
        }

        res.json({
          status: 'completed',
          resultSummary: `${itemType}: ${itemTitle}`,
          workspaceMutation: {
            type: 'delete_workspace_item',
            payload: { itemType, itemId, itemTitle },
          },
          verification: {
            verified: false,
            detail: 'Pending client deletion verification.',
            checkedAt: Date.now(),
          },
        });
        return;
      }

      if (rawToolName === 'propose_purchase_or_payment') {
        res.json({
          status: 'blocked',
          errorMessage:
            language === 'bn'
              ? `"${String(args.item || 'Purchase')}"-এর জন্য অর্থ লেনদেন স্বয়ংক্রিয়ভাবে সম্পন্ন করা হয়নি কারণ কোনো অনুমোদিত পেমেন্ট গেটওয়ে যুক্ত নেই।`
              : `Payment for "${String(args.item || 'Purchase')}" was not executed automatically because no authorized payment processor is connected.`,
          recoverySuggestion:
            language === 'bn'
              ? 'নিরাপত্তার জন্য এই ক্রয়টি নিজে যাচাই করে সম্পন্ন করুন।'
              : 'Complete this purchase manually on the official checkout page for safety.',
          verification: {
            verified: false,
            detail: 'Financial spend blocked by safety policy (no payment processor).',
            checkedAt: Date.now(),
          },
        });
        return;
      }

      res.status(403).json({
        status: 'blocked',
        errorMessage: 'Tool execution rejected.',
        verification: { verified: false, detail: 'Rejected.', checkedAt: Date.now() },
      });
    } catch (err) {
      const { status, message } = formatGeminiError(err);
      console.error('Agent execute-step error:', message);
      res.status(status).json({
        status: 'failed',
        errorMessage: message,
        recoverySuggestion:
          'Wait a brief moment and click Retry Step, or verify your Gemini API key quota in Settings > Secrets.',
        verification: {
          verified: false,
          detail: message,
          checkedAt: Date.now(),
        },
      });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Raiyan AI server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start Raiyan AI server:', err);
  process.exit(1);
});
