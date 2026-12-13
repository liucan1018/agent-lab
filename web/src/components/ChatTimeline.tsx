import { ArrowDown } from "lucide-react";
import { useLayoutEffect, useRef, useState } from "react";
import type { AgentStore } from "../store/useAgentStore";
import { ApprovalCard } from "./ApprovalCard";
import { MessageItem } from "./MessageItem";

export function ChatTimeline({ store }: { store: AgentStore }) {
  const { messages, pendingApprovals, isStreaming } = store;
  const scroller = useRef<HTMLDivElement>(null);
  const [following, setFollowing] = useState(true);
  const last = messages.at(-1);

  function jump() {
    const node = scroller.current;
    if (node) node.scrollTop = node.scrollHeight;
    setFollowing(true);
  }

  useLayoutEffect(() => {
    if (following) jump();
  }, [messages, following]);

  useLayoutEffect(() => {
    if (pendingApprovals.length || last?.role === "user") jump();
  }, [pendingApprovals.length, last?.id, last?.role]);

  return (
    <div className="chat-area">
      <div
        className="timeline"
        ref={scroller}
        onScroll={(e) => {
          const el = e.currentTarget;
          setFollowing(el.scrollHeight - el.scrollTop - el.clientHeight < 52);
        }}
      >
        <div className="timeline-inner">
          {messages.map((m) => (
            <MessageItem key={m.id} message={m} streaming={isStreaming && m === last} />
          ))}
          {isStreaming && last?.role === "user" && (
            <div className="waiting" role="status">
              <img src="/mark.svg" alt="" />
              正在思考<span>•••</span>
            </div>
          )}
          {pendingApprovals.map((ap) => (
            <ApprovalCard workspace={store.health?.workspace} key={ap.approval_id} approval={ap} onDecide={store.decideApproval} />
          ))}
        </div>
      </div>
      {!following && (
        <button className="jump icon-btn" onClick={jump} aria-label="回到最新消息">
          <ArrowDown />
        </button>
      )}
    </div>
  );
}
