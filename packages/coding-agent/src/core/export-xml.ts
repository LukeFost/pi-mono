import type { AgentState } from "@mariozechner/pi-agent-core";
import type { AssistantMessage, Message, ToolResultMessage, UserMessage } from "@mariozechner/pi-ai";
import { APP_NAME, VERSION } from "../config.js";
import type { SessionManager } from "./session-manager.js";

// ============================================================================
// Types (reused from export-html.ts pattern)
// ============================================================================

interface MessageEvent {
	type: "message";
	message: Message;
	timestamp?: number;
}

interface ModelChangeEvent {
	type: "model_change";
	provider: string;
	modelId: string;
	timestamp?: number;
}

interface CompactionEvent {
	type: "compaction";
	timestamp: string;
	summary: string;
	tokensBefore: number;
}

type SessionEvent = MessageEvent | ModelChangeEvent | CompactionEvent;

interface ParsedSessionData {
	sessionId: string;
	timestamp: string;
	systemPrompt?: string;
	modelsUsed: Set<string>;
	messages: Message[];
	toolResultsMap: Map<string, ToolResultMessage>;
	sessionEvents: SessionEvent[];
	tokenStats: { input: number; output: number; cacheRead: number; cacheWrite: number };
	costStats: { input: number; output: number; cacheRead: number; cacheWrite: number };
	tools?: { name: string; description: string }[];
	contextWindow?: number;
}

// ============================================================================
// XML Escaping
// ============================================================================

function escapeXml(text: string): string {
	return text
		.replace(/&/g, "&amp;")
		.replace(/</g, "&lt;")
		.replace(/>/g, "&gt;")
		.replace(/"/g, "&quot;")
		.replace(/'/g, "&apos;");
}

// ============================================================================
// Build ParsedSessionData from in-memory AgentState
// ============================================================================

function buildFromAgentState(state: AgentState, sessionManager: SessionManager): ParsedSessionData {
	const messages: Message[] = state.messages as Message[];
	const toolResultsMap = new Map<string, ToolResultMessage>();
	const modelsUsed = new Set<string>();
	const sessionEvents: SessionEvent[] = [];
	const tokenStats = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
	const costStats = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };

	for (const msg of messages) {
		sessionEvents.push({ type: "message", message: msg, timestamp: msg.timestamp });

		if (msg.role === "assistant") {
			const assistant = msg as AssistantMessage;
			modelsUsed.add(`${assistant.provider}/${assistant.model}`);
			if (assistant.usage) {
				tokenStats.input += assistant.usage.input || 0;
				tokenStats.output += assistant.usage.output || 0;
				tokenStats.cacheRead += assistant.usage.cacheRead || 0;
				tokenStats.cacheWrite += assistant.usage.cacheWrite || 0;
				if (assistant.usage.cost) {
					costStats.input += assistant.usage.cost.input || 0;
					costStats.output += assistant.usage.cost.output || 0;
					costStats.cacheRead += assistant.usage.cost.cacheRead || 0;
					costStats.cacheWrite += assistant.usage.cost.cacheWrite || 0;
				}
			}
		} else if (msg.role === "toolResult") {
			toolResultsMap.set((msg as ToolResultMessage).toolCallId, msg as ToolResultMessage);
		}
	}

	// Add current model if not already tracked
	if (state.model) {
		modelsUsed.add(`${state.model.provider}/${state.model.id}`);
	}

	return {
		sessionId: sessionManager.getSessionId(),
		timestamp: new Date().toISOString(),
		systemPrompt: state.systemPrompt,
		modelsUsed,
		messages,
		toolResultsMap,
		sessionEvents,
		tokenStats,
		costStats,
		tools: state.tools.map((t) => ({ name: t.name, description: t.description })),
		contextWindow: state.model?.contextWindow,
	};
}

// ============================================================================
// XML Generation
// ============================================================================

function formatUserContent(content: string | Array<{ type: string; text?: string; data?: string }>): string {
	if (typeof content === "string") {
		return escapeXml(content);
	}

	return content
		.map((block) => {
			if (block.type === "text" && block.text) {
				return escapeXml(block.text);
			} else if (block.type === "image") {
				return "[image]";
			}
			return "";
		})
		.join("\n");
}

function formatToolResult(result: ToolResultMessage | undefined): string {
	if (!result) return "";

	const textContent = result.content
		.filter((c) => c.type === "text")
		.map((c) => (c as { type: "text"; text: string }).text)
		.join("\n");

	return `
      <result${result.isError ? ' error="true"' : ""}>
        <![CDATA[${textContent}]]>
      </result>`;
}

function generateXml(data: ParsedSessionData): string {
	const lines: string[] = [];

	lines.push('<?xml version="1.0" encoding="UTF-8"?>');
	lines.push(`<session app="${APP_NAME}" version="${VERSION}" id="${escapeXml(data.sessionId)}" timestamp="${escapeXml(data.timestamp)}">`);

	// System prompt
	if (data.systemPrompt) {
		lines.push(`  <system_prompt><![CDATA[${data.systemPrompt}]]></system_prompt>`);
	}

	// Available tools
	if (data.tools && data.tools.length > 0) {
		lines.push("  <tools>");
		for (const tool of data.tools) {
			lines.push(`    <tool name="${escapeXml(tool.name)}" description="${escapeXml(tool.description)}"/>`);
		}
		lines.push("  </tools>");
	}

	// Models used
	if (data.modelsUsed.size > 0) {
		lines.push("  <models_used>");
		for (const model of data.modelsUsed) {
			lines.push(`    <model>${escapeXml(model)}</model>`);
		}
		lines.push("  </models_used>");
	}

	// Messages
	lines.push("  <messages>");

	for (const event of data.sessionEvents) {
		if (event.type === "message") {
			const msg = event.message;
			const ts = msg.timestamp ? ` timestamp="${new Date(msg.timestamp).toISOString()}"` : "";

			if (msg.role === "user") {
				const userMsg = msg as UserMessage;
				lines.push(`    <message role="user"${ts}>`);
				lines.push(`      <content><![CDATA[${formatUserContent(userMsg.content)}]]></content>`);
				lines.push("    </message>");
			} else if (msg.role === "assistant") {
				const assistantMsg = msg as AssistantMessage;
				lines.push(`    <message role="assistant" model="${escapeXml(assistantMsg.model)}"${ts}>`);

				for (const block of assistantMsg.content) {
					if (block.type === "text") {
						lines.push(`      <text><![CDATA[${block.text}]]></text>`);
					} else if (block.type === "thinking") {
						lines.push(`      <thinking><![CDATA[${block.thinking}]]></thinking>`);
					} else if (block.type === "toolCall") {
						const result = data.toolResultsMap.get(block.id);
						lines.push(`      <tool_call name="${escapeXml(block.name)}" id="${escapeXml(block.id)}">`);
						lines.push(`        <arguments><![CDATA[${JSON.stringify(block.arguments, null, 2)}]]></arguments>`);
						lines.push(formatToolResult(result));
						lines.push("      </tool_call>");
					}
				}

				// Usage stats
				if (assistantMsg.usage) {
					const u = assistantMsg.usage;
					lines.push(
						`      <usage input="${u.input}" output="${u.output}" cache_read="${u.cacheRead}" cache_write="${u.cacheWrite}"/>`
					);
				}

				lines.push("    </message>");
			}
			// Note: toolResult messages are included inline with tool_call above
		} else if (event.type === "model_change") {
			lines.push(
				`    <event type="model_change" provider="${escapeXml(event.provider)}" model="${escapeXml(event.modelId)}"${event.timestamp ? ` timestamp="${new Date(event.timestamp).toISOString()}"` : ""}/>`
			);
		} else if (event.type === "compaction") {
			lines.push(
				`    <event type="compaction" timestamp="${escapeXml(event.timestamp)}" tokens_before="${event.tokensBefore}">`
			);
			lines.push(`      <summary><![CDATA[${event.summary}]]></summary>`);
			lines.push("    </event>");
		}
	}

	lines.push("  </messages>");

	// Session stats
	lines.push("  <stats>");
	lines.push(
		`    <tokens input="${data.tokenStats.input}" output="${data.tokenStats.output}" cache_read="${data.tokenStats.cacheRead}" cache_write="${data.tokenStats.cacheWrite}"/>`
	);
	const totalCost = data.costStats.input + data.costStats.output + data.costStats.cacheRead + data.costStats.cacheWrite;
	lines.push(`    <cost total="${totalCost.toFixed(4)}" currency="USD"/>`);
	lines.push("  </stats>");

	lines.push("</session>");

	return lines.join("\n");
}

// ============================================================================
// Public API
// ============================================================================

/**
 * Export session to XML string for clipboard.
 * Uses in-memory AgentState directly (works even before session is persisted to disk).
 */
export function exportSessionToXml(sessionManager: SessionManager, state: AgentState): string {
	const data = buildFromAgentState(state, sessionManager);
	return generateXml(data);
}
