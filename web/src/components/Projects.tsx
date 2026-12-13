import { Check, ChevronRight, FolderClosed, FolderInput, Pin, PinOff, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { requestJson } from "../api/client";
import type { ProjectInfo, ProjectList, Recent, Snapshot } from "../types/workbench";

export function Projects({
  current,
  workspace,
  guided,
  onOpen,
  onBack,
}: {
  current?: string;
  workspace?: string;
  guided: boolean;
  onOpen: (snapshot: Snapshot) => void;
  onBack: () => void;
}) {
  const active = useRef(true);
  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
    };
  }, []);
  const [list, setList] = useState<ProjectList>();
  const [info, setInfo] = useState<ProjectInfo>();
  const [replace, setReplace] = useState<Recent>();
  const [path, setPath] = useState(guided ? (workspace ?? "") : "");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  async function run(action: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await action();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }
  function inspect(value: string, old?: Recent) {
    setPath(value);
    setReplace(old);
    setInfo(undefined);
    void run(async () => {
      const data = await requestJson<ProjectInfo>("/projects/inspect", {
        method: "POST",
        body: JSON.stringify({ path: value }),
      });
      setInfo(data);
    });
  }
  useEffect(() => {
    void requestJson<ProjectList>("/projects")
      .then(setList)
      .catch((err) => setError(err.message));
    if (guided && workspace) inspect(workspace);
  }, []);
  function mutate(p: Recent, remove = false) {
    if (remove && !confirm("从最近项目中移除「" + p.name + "」？文件和历史会话将保留。")) return;
    void run(async () =>
      setList(
        await requestJson<ProjectList>("/projects/" + p.id, {
          method: remove ? "DELETE" : "PATCH",
          body: remove ? undefined : JSON.stringify({ pinned: !p.pinned }),
        }),
      ),
    );
  }
  const recent = list?.projects.find((p) => p.id === info?.id);
  return (
    <section className="setup">
      {guided && (
        <div className="setup-steps">
          <button onClick={onBack}>1　模型与凭据</button>
          <ChevronRight />
          <b>2　确认项目</b>
        </div>
      )}
      <form
        className="setup-form"
        onSubmit={(e) => {
          e.preventDefault();
          inspect(path, replace);
        }}
      >
        <label htmlFor="project-path">{replace ? "重新定位 · " + replace.name : "打开本地目录"}</label>
        <div className="token-row">
          <input
            id="project-path"
            className="field"
            required
            disabled={busy}
            placeholder="输入授权目录或其子目录路径"
            value={path}
            onChange={(e) => {
              setPath(e.target.value);
              setInfo(undefined);
            }}
          />
          <button className="btn" disabled={busy || !path.trim()}>
            检查目录
          </button>
        </div>
        <div className="root-list">
          {list?.roots.map((root) => (
            <button type="button" disabled={busy} key={root} onClick={() => inspect(root, replace)}>
              <FolderClosed />
              {root}
            </button>
          ))}
        </div>
        <p>仅限服务端授权范围。可用 --allow-root 添加其他根目录。</p>
      </form>
      {error && (
        <p className="danger" role="alert">
          {error}
        </p>
      )}
      {info && (
        <div className="probe">
          <strong>{info.name}</strong>
          <p>{info.path}</p>
          <p>
            {info.git ? "Git 仓库" : "普通目录"} · {info.writable ? "可读写" : "只读"} ·{" "}
            {info.session_writable ? "可保存会话" : "仅可浏览历史"}
          </p>
          <p>打开项目不会调用模型或上传文件。{replace && "仅替换快捷入口，不移动文件或会话。"}</p>
          <div className="setup-actions">
            <button
              className="btn btn-primary"
              disabled={busy}
              onClick={() =>
                void run(async () => {
                  const snapshot = await requestJson<Snapshot>("/projects/open", {
                    method: "POST",
                    body: JSON.stringify({
                      path: info.path,
                      expected_id: info.id,
                      replace_id: replace?.id,
                      session_id: recent?.pending[0],
                    }),
                  });
                  if (active.current) onOpen(snapshot);
                })
              }
            >
              {recent?.pending.length ? "查看待审批任务" : "确认并打开"}
              <ChevronRight />
            </button>
          </div>
        </div>
      )}
      <div className="setup-label">最近项目</div>
      {list?.projects.map((p) => (
        <div className={"setup-row" + (p.id === current ? " chosen" : "")} key={p.id}>
          <button className="setup-link" disabled={busy} onClick={() => inspect(p.path)}>
            <span>
              <strong>{p.name}</strong>
              {p.id === current && <Check />}
              <small>{p.path}</small>
              <small>
                {new Date(p.last * 1000).toLocaleString()} · {p.running.length} 运行中
                {!!p.pending.length && " · " + p.pending.length + " 待审批"}
              </small>
            </span>
          </button>
          <button
            className="icon-btn"
            title={p.pinned ? "取消固定" : "固定项目"}
            disabled={busy}
            onClick={() => mutate(p)}
          >
            {p.pinned ? <PinOff /> : <Pin />}
          </button>
          <button
            className="icon-btn"
            title="重新定位"
            disabled={busy}
            onClick={() => {
              setPath("");
              setReplace(p);
              setInfo(undefined);
              setError("");
              document.getElementById("project-path")?.focus();
            }}
          >
            <FolderInput />
          </button>
          <button
            className="icon-btn"
            title="移除快捷入口"
            disabled={busy || !!p.running.length}
            onClick={() => mutate(p, true)}
          >
            <Trash2 />
          </button>
        </div>
      ))}
    </section>
  );
}
