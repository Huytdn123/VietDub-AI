export type ShortcutActionId =
  | 'play_pause'
  | 'seek_back_5s'
  | 'seek_forward_5s'
  | 'seek_back_1s'
  | 'seek_forward_1s'
  | 'volume_up'
  | 'volume_down'
  | 'save'
  | 'undo'
  | 'redo'

export type ShortcutMap = Record<ShortcutActionId, string>

export interface ShortcutDefinition {
  id: ShortcutActionId
  label: string
  category: 'video' | 'editor'
  defaultKey: string
}

export const SHORTCUT_DEFINITIONS: ShortcutDefinition[] = [
  { id: 'play_pause', label: 'Phát / Tạm dừng video', category: 'video', defaultKey: 'Space' },
  { id: 'seek_back_5s', label: 'Tua lùi 5 giây', category: 'video', defaultKey: 'ArrowLeft' },
  { id: 'seek_forward_5s', label: 'Tua tới 5 giây', category: 'video', defaultKey: 'ArrowRight' },
  { id: 'seek_back_1s', label: 'Tua lùi 1 giây', category: 'video', defaultKey: 'Shift+ArrowLeft' },
  { id: 'seek_forward_1s', label: 'Tua tới 1 giây', category: 'video', defaultKey: 'Shift+ArrowRight' },
  { id: 'volume_up', label: 'Tăng âm lượng', category: 'video', defaultKey: 'ArrowUp' },
  { id: 'volume_down', label: 'Giảm âm lượng', category: 'video', defaultKey: 'ArrowDown' },
  { id: 'save', label: 'Lưu thay đổi phụ đề', category: 'editor', defaultKey: 'Ctrl+S' },
  { id: 'undo', label: 'Hoàn tác (Undo)', category: 'editor', defaultKey: 'Ctrl+Z' },
  { id: 'redo', label: 'Làm lại (Redo)', category: 'editor', defaultKey: 'Ctrl+Y' },
]

export const DEFAULT_KEYBOARD_SHORTCUTS: ShortcutMap = {
  play_pause: 'Space',
  seek_back_5s: 'ArrowLeft',
  seek_forward_5s: 'ArrowRight',
  seek_back_1s: 'Shift+ArrowLeft',
  seek_forward_1s: 'Shift+ArrowRight',
  volume_up: 'ArrowUp',
  volume_down: 'ArrowDown',
  save: 'Ctrl+S',
  undo: 'Ctrl+Z',
  redo: 'Ctrl+Y',
}

const STORAGE_KEY = 'vietdub_keyboard_shortcuts_v1'

export interface KeyboardShortcutConfig {
  enabled: boolean
  bindings: ShortcutMap
}

export function loadCachedShortcutConfig(): KeyboardShortcutConfig {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (raw) {
      const parsed = JSON.parse(raw)
      return {
        enabled: parsed.enabled !== false,
        bindings: { ...DEFAULT_KEYBOARD_SHORTCUTS, ...(parsed.bindings || {}) },
      }
    }
  } catch {
    // ignore storage errors
  }
  return { enabled: true, bindings: { ...DEFAULT_KEYBOARD_SHORTCUTS } }
}

export function saveCachedShortcutConfig(cfg: KeyboardShortcutConfig): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(cfg))
  } catch {
    // ignore storage errors
  }
}

export function mergeShortcutConfig(appSettings?: Record<string, any> | null): KeyboardShortcutConfig {
  const cached = loadCachedShortcutConfig()
  if (!appSettings || typeof appSettings !== 'object') {
    return cached
  }
  const hasServerShortcuts =
    appSettings.keyboard_shortcuts && typeof appSettings.keyboard_shortcuts === 'object'
  const bindings: ShortcutMap = {
    ...DEFAULT_KEYBOARD_SHORTCUTS,
    ...(hasServerShortcuts ? appSettings.keyboard_shortcuts : cached.bindings),
  }
  const enabled =
    typeof appSettings.keyboard_shortcuts_enabled === 'boolean'
      ? appSettings.keyboard_shortcuts_enabled
      : cached.enabled
  return { enabled, bindings }
}

const MODIFIER_KEYS = new Set(['Control', 'Shift', 'Alt', 'Meta'])

export function normalizeKeyboardEvent(e: KeyboardEvent): string | null {
  if (MODIFIER_KEYS.has(e.key)) return null

  const parts: string[] = []
  if (e.ctrlKey || e.metaKey) parts.push('Ctrl')
  if (e.altKey) parts.push('Alt')
  if (e.shiftKey) parts.push('Shift')

  let mainKey = e.key
  if (e.code === 'Space' || e.key === ' ') {
    mainKey = 'Space'
  } else if (mainKey.length === 1) {
    mainKey = mainKey.toUpperCase()
  }
  parts.push(mainKey)
  return parts.join('+')
}

export function matchesShortcut(e: KeyboardEvent, binding: string | undefined): boolean {
  if (!binding) return false
  const pressed = normalizeKeyboardEvent(e)
  if (!pressed) return false
  return pressed.toLowerCase() === binding.trim().toLowerCase()
}

export function findShortcutConflicts(bindings: ShortcutMap): Record<string, ShortcutActionId[]> {
  const byCombo: Record<string, ShortcutActionId[]> = {}
  for (const def of SHORTCUT_DEFINITIONS) {
    const combo = (bindings[def.id] || '').trim().toLowerCase()
    if (!combo) continue
    if (!byCombo[combo]) byCombo[combo] = []
    byCombo[combo].push(def.id)
  }
  const conflicts: Record<string, ShortcutActionId[]> = {}
  for (const [combo, ids] of Object.entries(byCombo)) {
    if (ids.length > 1) conflicts[combo] = ids
  }
  return conflicts
}

export function isTypingInTextField(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null
  if (!el) return false
  const tag = el.tagName
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true
  if (el.isContentEditable) return true
  return false
}
