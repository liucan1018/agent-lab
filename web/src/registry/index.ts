import { registerBuiltinPanels } from "./panelRegistry";
import { registerBuiltinToolRenderers } from "./toolRenderers";

export { getRegisteredPanels, registerPanel } from "./panelRegistry";
export type { SidebarPanelDefinition, SidebarPanelProps } from "./panelRegistry";
export {
  BashToolRenderer,
  DefaultToolRenderer,
  DiffToolRenderer,
  getToolRenderer,
  registerToolRenderer,
} from "./toolRenderers";
export type { ToolRendererComponent, ToolRendererProps } from "./toolRenderers";

let initialized = false;

/** 初始化所有内置扩展注册项（幂等）。 */
export function initRegistries(): void {
  if (initialized) return;
  initialized = true;
  registerBuiltinToolRenderers();
  registerBuiltinPanels();
}
