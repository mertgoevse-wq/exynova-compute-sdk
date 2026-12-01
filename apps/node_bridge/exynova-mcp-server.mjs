#!/usr/bin/env node
/**
 * ExyNova Node v24 ESM MCP stdio JSON-RPC 2.0 Server.
 * Zero external npm dependencies; uses Node built-in modules only.
 */

import { execFile } from "node:child_process";
import fs from "node:fs";
import fsp from "node:fs/promises";
import path from "node:path";
import readline from "node:readline";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
const DEFAULT_WORKSPACE_ROOT = path.resolve(import.meta.dirname, "..", "..");
const PROTOCOL_VERSION = "2024-11-05";

const TOOLS = [
  {
    name: "exynova_list_providers",
    description: "List ExyNova's 16 registered inference providers from providers/registry/catalog.py.",
    inputSchema: {
      type: "object",
      properties: {
        protocol: {
          type: "string",
          description: "Optional protocol filter (e.g., openai_chat, gemini_generate_content, exynova_native).",
        },
        include_blocked: {
          type: "boolean",
          description: "Include BLOCKED providers such as agentrouter (default: true).",
          default: true,
        },
      },
      additionalProperties: false,
    },
  },
  {
    name: "exynova_validate_path",
    description: "Validate that a candidate path resolves safely inside the ExyNova workspace root.",
    inputSchema: {
      type: "object",
      properties: {
        path: {
          type: "string",
          description: "Candidate relative or absolute path to validate.",
        },
        workspace_root: {
          type: "string",
          description: "Optional workspace root override (defaults to repository root).",
        },
      },
      required: ["path"],
      additionalProperties: false,
    },
  },
  {
    name: "exynova_hardware_summary",
    description: "Read verified hardware & benchmark telemetry from .exynova/state.json and phase0_hardware_audit.json.",
    inputSchema: {
      type: "object",
      properties: {
        workspace_root: {
          type: "string",
          description: "Optional workspace root override (defaults to repository root).",
        },
      },
      additionalProperties: false,
    },
  },
];

function resolveRealPathCrossPlatform(targetPath) {
  const absPath = path.resolve(targetPath);
  const missingSegments = [];
  let cursor = absPath;

  while (!fs.existsSync(cursor)) {
    const parent = path.dirname(cursor);
    if (parent === cursor) {
      return absPath;
    }
    missingSegments.unshift(path.basename(cursor));
    cursor = parent;
  }

  const realBase = fs.realpathSync(cursor);
  return missingSegments.length > 0 ? path.join(realBase, ...missingSegments) : realBase;
}

function normalizeForCompare(p) {
  return process.platform === "win32" ? p.toLowerCase() : p;
}

export function validateWorkspacePath(workspaceRoot, candidatePath) {
  const raw = typeof candidatePath === "string" ? candidatePath : "";
  if (!raw || !raw.trim()) {
    return { safe: false, reason: "empty_path" };
  }
  if (raw.includes("\0")) {
    return { safe: false, reason: "nul_byte_in_path" };
  }
  if (raw.startsWith("\\\\") || raw.startsWith("//")) {
    return { safe: false, reason: "unc_or_device_path_blocked" };
  }

  const rootReal = resolveRealPathCrossPlatform(workspaceRoot);
  const candidateAbs = path.isAbsolute(raw) ? path.resolve(raw) : path.resolve(rootReal, raw);
  const candidateReal = resolveRealPathCrossPlatform(candidateAbs);

  const rootCmp = normalizeForCompare(rootReal);
  const candCmp = normalizeForCompare(candidateReal);
  const rel = path.relative(rootCmp, candCmp);

  if (rel === "") {
    return { safe: true, resolved_path: candidateReal };
  }
  if (rel.startsWith("..") || path.isAbsolute(rel)) {
    return {
      safe: false,
      reason: path.isAbsolute(rel) ? "drive_escape_blocked" : "workspace_escape_blocked",
    };
  }
  return { safe: true, resolved_path: candidateReal };
}

async function runListProviders(args) {
  const protocolFilter = typeof args?.protocol === "string" && args.protocol.trim() ? args.protocol.trim() : null;
  const includeBlocked = args?.include_blocked !== false;
  const pythonBin = process.env.PYTHON || "python";

  const { stdout } = await execFileAsync(
    pythonBin,
    ["-m", "providers.registry.catalog", "--json"],
    { cwd: DEFAULT_WORKSPACE_ROOT, timeout: 10_000, maxBuffer: 1024 * 1024 },
  );
  const allProviders = JSON.parse(stdout);
  const filtered = allProviders.filter((entry) => {
    if (protocolFilter && entry.protocol !== protocolFilter) {
      return false;
    }
    if (!includeBlocked && entry.verification_status === "BLOCKED") {
      return false;
    }
    return true;
  });

  return {
    count: filtered.length,
    providers: filtered,
  };
}

async function readJsonIfExists(filePath) {
  try {
    const raw = await fsp.readFile(filePath, "utf8");
    return { exists: true, data: JSON.parse(raw) };
  } catch (err) {
    if (err && err.code === "ENOENT") {
      return { exists: false, data: null };
    }
    throw err;
  }
}

async function runHardwareSummary(args) {
  const root =
    typeof args?.workspace_root === "string" && args.workspace_root.trim()
      ? path.resolve(args.workspace_root)
      : DEFAULT_WORKSPACE_ROOT;

  const statePath = path.join(root, ".exynova", "state.json");
  const auditPath = path.join(root, ".exynova", "benchmarks", "phase0_hardware_audit.json");

  const [stateFile, auditFile] = await Promise.all([
    readJsonIfExists(statePath),
    readJsonIfExists(auditPath),
  ]);

  const state = stateFile.data ?? {};
  const audit = auditFile.data ?? {};

  return {
    workspace_root: root,
    sources: {
      state_json_present: stateFile.exists,
      phase0_hardware_audit_present: auditFile.exists,
    },
    current_phase: state.current_phase ?? null,
    target_device: state.target_device ?? null,
    build_status: state.build_status ?? null,
    test_status: state.test_status ?? null,
    adb_connected: audit.adb_connected ?? null,
    host_benchmarks: audit.host ?? null,
    device_telemetry: audit.device
      ? {
          model: audit.device.model ?? null,
          android_release: audit.device.android_release ?? null,
          sdk_int: audit.device.sdk_int ?? null,
          meminfo_mb: audit.device.meminfo_mb ?? null,
          battery_temp_delta_c: audit.device.battery_temp_delta_c ?? null,
          ablations: audit.device.ablations ?? null,
        }
      : null,
  };
}

async function handleToolCall(name, args) {
  if (name === "exynova_list_providers") {
    return await runListProviders(args ?? {});
  }
  if (name === "exynova_validate_path") {
    if (!args || typeof args.path !== "string") {
      throw new Error("Missing required string argument: path");
    }
    const root =
      typeof args.workspace_root === "string" && args.workspace_root.trim()
        ? args.workspace_root
        : DEFAULT_WORKSPACE_ROOT;
    return validateWorkspacePath(root, args.path);
  }
  if (name === "exynova_hardware_summary") {
    return await runHardwareSummary(args ?? {});
  }
  throw new Error(`Unknown tool: ${name}`);
}

function writeResponse(message) {
  process.stdout.write(`${JSON.stringify(message)}\n`);
}

async function handleJsonRpcMessage(msg) {
  if (!msg || typeof msg !== "object" || msg.jsonrpc !== "2.0" || typeof msg.method !== "string") {
    if (msg && Object.hasOwn(msg, "id")) {
      writeResponse({
        jsonrpc: "2.0",
        id: msg.id,
        error: { code: -32600, message: "Invalid Request" },
      });
    }
    return;
  }

  const hasId = Object.hasOwn(msg, "id") && msg.id !== undefined;
  const { id, method, params } = msg;

  if (method === "notifications/initialized") {
    return;
  }

  if (method === "initialize") {
    writeResponse({
      jsonrpc: "2.0",
      id,
      result: {
        protocolVersion: PROTOCOL_VERSION,
        capabilities: { tools: { listChanged: false } },
        serverInfo: { name: "exynova-mcp-bridge", version: "0.1.0" },
      },
    });
    return;
  }

  if (method === "ping") {
    if (hasId) {
      writeResponse({ jsonrpc: "2.0", id, result: {} });
    }
    return;
  }

  if (method === "tools/list") {
    writeResponse({
      jsonrpc: "2.0",
      id,
      result: { tools: TOOLS },
    });
    return;
  }

  if (method === "tools/call") {
    const toolName = params?.name;
    const toolArgs = params?.arguments ?? {};
    try {
      const data = await handleToolCall(toolName, toolArgs);
      writeResponse({
        jsonrpc: "2.0",
        id,
        result: {
          content: [{ type: "text", text: JSON.stringify(data, null, 2) }],
          isError: false,
        },
      });
    } catch (err) {
      writeResponse({
        jsonrpc: "2.0",
        id,
        result: {
          content: [{ type: "text", text: String(err?.message || err) }],
          isError: true,
        },
      });
    }
    return;
  }

  if (hasId) {
    writeResponse({
      jsonrpc: "2.0",
      id,
      error: { code: -32601, message: `Method not found: ${method}` },
    });
  }
}

function startServer() {
  const rl = readline.createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  });

  let queue = Promise.resolve();
  rl.on("line", (line) => {
    queue = queue.then(async () => {
      const trimmed = line.trim();
      if (!trimmed) {
        return;
      }
      let msg;
      try {
        msg = JSON.parse(trimmed);
      } catch {
        writeResponse({
          jsonrpc: "2.0",
          id: null,
          error: { code: -32700, message: "Parse error" },
        });
        return;
      }
      await handleJsonRpcMessage(msg);
    });
  });
}

if (import.meta.main) {
  startServer();
}
