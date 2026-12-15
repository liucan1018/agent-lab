import type { HealthResponse, SessionMessagesResponse, SessionSummary, ToolInfo } from "./protocol";

export type Provider = "deepseek" | "openai";
export type Credential = "environment" | "memory" | "system";
export interface ModelProfile {
  id: string;
  version: string;
  provider: Provider;
  name: string;
  model: string;
  base_url: string;
  source: Credential;
  configured: boolean;
  masked: string;
  testing?: boolean;
  references?: string[];
  result: { ok: boolean; message: string; at: number; ms: number } | null;
}
export interface Catalog {
  selected: string | null;
  system: boolean;
  profiles: ModelProfile[];
  defaults: Record<Provider, { model: string; base_url: string; available: boolean }>;
}
export interface Project {
  id: string;
  name: string;
  path: string;
}
export interface ProjectInfo extends Project {
  git: boolean;
  writable: boolean;
  session_writable: boolean;
}
export interface Recent extends Project {
  pinned: boolean;
  last: number;
  running: string[];
  pending: string[];
}
export interface ProjectList {
  roots: string[];
  projects: Recent[];
}
export interface Snapshot {
  health: HealthResponse;
  sessions: SessionSummary[];
  history: SessionMessagesResponse;
  tools: ToolInfo[];
}
export interface Draft {
  text: string;
  attachment?: { name: string; text: string };
  refs?: import("./protocol").ContextFileRef[];
}

export function modelStatus(p?: ModelProfile | null) {
  if (!p?.configured) return "未配置";
  if (p.testing) return "测试中";
  if (!p.result) return "未测试";
  if (p.result.ok) return "测试成功";
  return p.result.message.startsWith("鉴权") ? "鉴权失败" : "测试失败";
}
