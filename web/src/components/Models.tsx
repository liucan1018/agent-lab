import { useEffect, useRef, useState } from "react";
import { Check, ChevronRight, Cpu, KeyRound, Pencil, Plus, Trash2 } from "lucide-react";
import { requestJson } from "../api/client";
import {
  modelStatus,
  type Catalog,
  type Credential,
  type ModelProfile,
  type Provider,
} from "../types/workbench";

const labels = { environment: "服务端环境变量", memory: "仅本次服务", system: "Windows 加密保存" };
const modelUrl = (p: ModelProfile, action = "") => "/models/" + p.id + action + "?version=" + p.version;

function ModelForm({
  catalog,
  initial,
  onSave,
  onBack,
  busy,
}: {
  catalog: Catalog;
  initial?: ModelProfile;
  busy: boolean;
  onSave: (data: object) => void;
  onBack: () => void;
}) {
  const [provider, setProvider] = useState<Provider>(initial?.provider ?? "deepseek");
  const defaults = catalog.defaults[provider];
  const [model, setModel] = useState(initial?.model ?? defaults.model);
  const [name, setName] = useState(initial?.name ?? "");
  const [url, setUrl] = useState(initial?.base_url ?? defaults.base_url);
  const [source, setSource] = useState<Credential | "">(
    initial?.source ?? (defaults.available ? "environment" : "memory"),
  );
  const [key, setKey] = useState("");
  const [confirmed, setConfirmed] = useState(false);
  const target = url.trim().replace(/\/+$/, "") || defaults.base_url;
  let host = "";
  try {
    host = new URL(target).host;
  } catch {
    /* editing an incomplete URL */
  }
  const changed = !!initial && (target !== initial.base_url || initial.provider !== provider);
  const reusable = initial?.configured && !changed && source === initial.source;
  const custom =
    target !== (provider === "deepseek" ? "https://api.deepseek.com" : "https://api.openai.com/v1");
  const needsConfirm = (custom && !reusable) || changed;
  function resetCredentials() {
    setSource("");
    setKey("");
    setConfirmed(false);
  }
  return (
    <form
      className="setup-form"
      autoComplete="off"
      onSubmit={(e) => {
        e.preventDefault();
        onSave({
          id: initial?.id,
          version: initial?.version,
          provider,
          name: name.trim() || model.trim(),
          model,
          source,
          base_url: target,
          api_key: key || undefined,
          confirmed_host: confirmed ? host : "",
        });
        setKey("");
      }}
    >
      <div className="provider-tabs" aria-label="模型供应商">
        {(["deepseek", "openai"] as const).map((v) => (
          <button
            type="button"
            key={v}
            aria-pressed={v === provider}
            onClick={() => {
              if (v === provider) return;
              setProvider(v);
              setModel(catalog.defaults[v].model);
              setUrl(catalog.defaults[v].base_url);
              resetCredentials();
            }}
          >
            {v === "deepseek" ? "DeepSeek" : "OpenAI"}
            {v === provider && <Check />}
          </button>
        ))}
      </div>
      <div className="setup-pair">
        <label>
          显示名称
          <input
            className="field"
            maxLength={80}
            value={name}
            placeholder={model}
            onChange={(e) => setName(e.target.value)}
          />
        </label>
        <label>
          模型名称
          <input
            className="field"
            required
            maxLength={160}
            value={model}
            onChange={(e) => setModel(e.target.value)}
          />
        </label>
      </div>
      <label>
        API 端点
        <input
          className="field"
          type="url"
          value={url}
          placeholder={defaults.base_url}
          onChange={(e) => {
            setUrl(e.target.value);
            resetCredentials();
          }}
        />
      </label>
      <p>
        请求将发送至 <strong>{host || "请输入有效地址"}</strong>
      </p>
      <label>
        密钥来源
        <select
          className="field"
          required
          value={source}
          onChange={(e) => {
            setSource(e.target.value as Credential);
            setKey("");
            setConfirmed(false);
          }}
        >
          <option value="" disabled>
            请重新选择凭据
          </option>
          <option value="environment" disabled={!defaults.available || target !== defaults.base_url}>
            {provider.toUpperCase()}_API_KEY
            {!defaults.available ? "（未设置）" : target !== defaults.base_url ? "（端点不匹配）" : ""}
          </option>
          <option value="memory">仅本次服务使用</option>
          {catalog.system && <option value="system">Windows 加密保存 · 当前用户</option>}
        </select>
      </label>
      {source && source !== "environment" && (
        <label>
          模型 API Key
          <input
            className="field"
            type="password"
            required={!reusable}
            autoComplete="new-password"
            placeholder={reusable ? "已配置 · 留空保持原密钥" : "输入新的模型密钥"}
            value={key}
            onChange={(e) => setKey(e.target.value)}
          />
        </label>
      )}
      {needsConfirm && (
        <label className="confirm-target">
          <input
            type="checkbox"
            required
            checked={confirmed}
            onChange={(e) => setConfirmed(e.target.checked)}
          />
          我确认将所选凭据发送至 {host}
        </label>
      )}
      <p>
        <KeyRound /> 模型密钥由后端使用。Web 访问令牌请在设置中单独填写。
      </p>
      <div className="setup-actions">
        {!!catalog.profiles.length && (
          <button type="button" className="btn" onClick={onBack}>
            返回
          </button>
        )}
        <button className="btn btn-primary" disabled={busy || !host || !model.trim()}>
          保存并选用 <ChevronRight />
        </button>
      </div>
    </form>
  );
}

export function Models({
  onChange,
  onNext,
}: {
  onChange: (p: ModelProfile | null) => void;
  onNext: () => void;
}) {
  const [catalog, setCatalog] = useState<Catalog>();
  const [edit, setEdit] = useState<ModelProfile | null>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const sequence = useRef(0);
  async function load(path = "/models", method = "GET", body?: object) {
    const seq = ++sequence.current;
    setError("");
    setBusy(true);
    try {
      const data = await requestJson<Catalog>(path, { method, body: JSON.stringify(body) });
      if (seq !== sequence.current) return;
      setCatalog(data);
      setEdit(undefined);
      onChange(data.profiles.find((p) => p.id === data.selected) ?? null);
    } catch (e) {
      if (seq === sequence.current) {
        setError((e as Error).message);
        setCatalog(
          (prev) => prev && { ...prev, profiles: prev.profiles.map((p) => ({ ...p, testing: false })) },
        );
      }
    } finally {
      if (seq === sequence.current) setBusy(false);
    }
  }
  useEffect(() => {
    void load();
    return () => {
      sequence.current++;
    };
  }, []);
  const selected = catalog?.profiles.find((p) => p.id === catalog.selected);
  useEffect(() => {
    if (!selected?.testing || busy) return;
    const timer = window.setTimeout(() => void load(), 900);
    return () => window.clearTimeout(timer);
  }, [selected, busy]);
  const form = edit !== undefined || !catalog?.profiles.length;
  return (
    <section className="setup">
      <div className="setup-steps">
        <b>1　模型与凭据</b>
        <ChevronRight />
        <span>2　确认项目</span>
      </div>
      {catalog &&
        (form ? (
          <ModelForm
            catalog={catalog}
            initial={edit ?? undefined}
            busy={busy}
            onSave={(body) => void load("/models", "POST", body)}
            onBack={() => {
              setEdit(undefined);
              setError("");
            }}
          />
        ) : (
          <>
            <div className="setup-label">
              模型配置 · 下次任务生效
              <button className="btn" disabled={busy} onClick={() => setEdit(null)}>
                <Plus />
                添加模型
              </button>
            </div>
            {catalog.profiles.map((p) => (
              <div className={"setup-row" + (selected?.id === p.id ? " chosen" : "")} key={p.id}>
                <button
                  className="setup-link"
                  disabled={busy}
                  onClick={() => void load(modelUrl(p, "/select"), "POST")}
                >
                  <Cpu />
                  <span>
                    <strong>{p.name}</strong> · {modelStatus(p)}
                    <small>
                      {p.model} · {new URL(p.base_url).host}
                    </small>
                    <small>
                      {labels[p.source]} {p.masked}
                    </small>
                  </span>
                  {selected?.id === p.id && <Check />}
                </button>
                <button className="icon-btn" title="编辑模型" disabled={busy} onClick={() => setEdit(p)}>
                  <Pencil />
                </button>
                <button
                  className="icon-btn"
                  title="删除模型"
                  disabled={busy}
                  onClick={() => {
                    const refs = p.references?.length
                      ? "运行任务 " + p.references.join("、")
                      : "没有运行任务";
                    if (
                      confirm(
                        "删除「" +
                          p.name +
                          "」？" +
                          (p.id === selected?.id ? "这是当前所有项目的默认模型。" : "") +
                          refs +
                          "。历史消息会保留。",
                      )
                    )
                      void load(modelUrl(p), "DELETE");
                  }}
                >
                  <Trash2 />
                </button>
              </div>
            ))}
            {selected && (
              <div className="probe">
                <div className="setup-label">
                  <strong>{modelStatus(selected)}</strong>
                  {selected.testing ? (
                    <button className="btn" onClick={() => void load(modelUrl(selected, "/test"), "DELETE")}>
                      取消测试
                    </button>
                  ) : (
                    <button
                      className="btn"
                      disabled={busy || !selected.configured}
                      onClick={() => {
                        const testing = { ...selected, testing: true };
                        setCatalog({
                          ...catalog,
                          profiles: catalog.profiles.map((p) => (p === selected ? testing : p)),
                        });
                        onChange(testing);
                        void load(modelUrl(selected, "/test"), "POST");
                      }}
                    >
                      测试连接
                    </button>
                  )}
                </div>
                {selected.result && (
                  <p role="status" className={selected.result.ok ? "ok" : "danger"}>
                    {selected.result.message} · {new Date(selected.result.at * 1000).toLocaleString()} ·{" "}
                    {selected.result.ms} ms
                  </p>
                )}
                <p>点击测试将发送一次最小请求，可能产生少量费用。不会发送项目文件或对话记录。</p>
              </div>
            )}
            <div className="setup-actions">
              <button className="btn btn-primary" disabled={busy} onClick={onNext}>
                {selected?.result?.ok ? "确认项目" : "跳过测试，确认项目"}
                <ChevronRight />
              </button>
            </div>
          </>
        ))}
      {error && (
        <p className="danger" role="alert">
          {error}
        </p>
      )}
      {!catalog && !error && <p>正在读取配置…</p>}
    </section>
  );
}
