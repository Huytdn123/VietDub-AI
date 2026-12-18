import { AssStyleConfig } from './api'

export type StylePresetId = 'netflix' | 'youtube' | 'classic_white' | 'yellow_cinema' | 'custom'
export type VerticalPos = 'bottom' | 'middle' | 'top'
export type HorizontalAlign = 'left' | 'center' | 'right'
export type BilingualOrder = 'translated_first' | 'original_first'
export type DisplayContentMode = 'bilingual' | 'vietnamese' | 'original' | 'off'

export interface SubtitleStyleConfig {
  preset: StylePresetId
  fontName: string
  fontSize: number
  bold: boolean
  italic: boolean
  primaryColorHex: string
  secondaryTextColorHex: string
  outlineColorHex: string
  outlineWidth: number
  shadowDepth: number
  backgroundEnabled: boolean
  bgColorHex: string
  bgOpacity: number
  bgRadius: number
  bgPaddingX: number
  bgPaddingY: number
  bilingualSeparateBg: boolean
  secondaryBgColorHex: string
  secondaryBgOpacity: number
  verticalPos: VerticalPos
  horizontalAlign: HorizontalAlign
  marginV: number
  marginH: number
  lineSpacing: number
  maxWidthPercent: number
  bilingualOrder: BilingualOrder
  posX?: number | null
  posY?: number | null
  maskEnabled: boolean
  maskAutoLayout: boolean
  maskAutoSize: boolean
  maskFixedWidthPct?: number | null
  maskFixedHeightPx?: number | null
  maskMaxWidthPct: number
  maskMaxHeightPct: number
  maskMinFontSize: number
  manualFontSize?: boolean
}

export interface FontOption {
  value: string
  label: string
  category: 'system' | 'app' | 'cjk'
  supportsVi: boolean
  supportsCjk: boolean
  cssStack: string
}

export const SUBTITLE_FONTS: FontOption[] = [
  {
    value: 'Segoe UI',
    label: 'Segoe UI (Hệ thống Windows — Tiếng Việt rõ nét)',
    category: 'system',
    supportsVi: true,
    supportsCjk: true,
    cssStack: '"Segoe UI", "Noto Sans", Arial, sans-serif',
  },
  {
    value: 'Arial',
    label: 'Arial (Hệ thống — Phổ biến nhất)',
    category: 'system',
    supportsVi: true,
    supportsCjk: true,
    cssStack: 'Arial, "Noto Sans", "Segoe UI", sans-serif',
  },
  {
    value: 'Tahoma',
    label: 'Tahoma (Hệ thống — Dễ đọc phụ đề dài)',
    category: 'system',
    supportsVi: true,
    supportsCjk: true,
    cssStack: 'Tahoma, "Segoe UI", Arial, sans-serif',
  },
  {
    value: 'Verdana',
    label: 'Verdana (Hệ thống — Khoảng chữ thoáng)',
    category: 'system',
    supportsVi: true,
    supportsCjk: false,
    cssStack: 'Verdana, "Noto Sans", Arial, sans-serif',
  },
  {
    value: 'Calibri',
    label: 'Calibri (Hệ thống — Mềm mại)',
    category: 'system',
    supportsVi: true,
    supportsCjk: false,
    cssStack: 'Calibri, "Segoe UI", sans-serif',
  },
  {
    value: 'Times New Roman',
    label: 'Times New Roman (Hệ thống — Có chân cổ điển)',
    category: 'system',
    supportsVi: true,
    supportsCjk: false,
    cssStack: '"Times New Roman", Times, serif',
  },
  {
    value: 'Noto Sans',
    label: 'Noto Sans (Ứng dụng — Chuẩn Tiếng Việt đầy đủ dấu)',
    category: 'app',
    supportsVi: true,
    supportsCjk: true,
    cssStack: '"Noto Sans", "Segoe UI", Arial, sans-serif',
  },
  {
    value: 'Inter',
    label: 'Inter (Ứng dụng — Hiện đại UI)',
    category: 'app',
    supportsVi: true,
    supportsCjk: false,
    cssStack: 'Inter, "Noto Sans", "Segoe UI", sans-serif',
  },
  {
    value: 'Roboto',
    label: 'Roboto (Ứng dụng — Kiểu YouTube)',
    category: 'app',
    supportsVi: true,
    supportsCjk: false,
    cssStack: 'Roboto, "Noto Sans", Arial, sans-serif',
  },
  {
    value: 'Noto Sans SC',
    label: 'Noto Sans SC (Tiếng Trung Giản thể + Tiếng Việt)',
    category: 'cjk',
    supportsVi: true,
    supportsCjk: true,
    cssStack: '"Noto Sans SC", "Microsoft YaHei", "SimSun", "Noto Sans", sans-serif',
  },
  {
    value: 'Microsoft YaHei',
    label: 'Microsoft YaHei (Windows Tiếng Trung + Tiếng Việt)',
    category: 'cjk',
    supportsVi: true,
    supportsCjk: true,
    cssStack: '"Microsoft YaHei", "Noto Sans SC", "SimSun", sans-serif',
  },
  {
    value: 'SimSun',
    label: 'SimSun (Hệ thống Windows — Trung & Việt)',
    category: 'cjk',
    supportsVi: true,
    supportsCjk: true,
    cssStack: 'SimSun, "Noto Sans SC", "Microsoft YaHei", serif',
  },
  {
    value: 'Malgun Gothic',
    label: 'Malgun Gothic (Hệ thống Windows — Hàn / Đa ngữ)',
    category: 'cjk',
    supportsVi: true,
    supportsCjk: true,
    cssStack: '"Malgun Gothic", "Noto Sans", sans-serif',
  },
]

export function getFontCssStack(fontName: string): string {
  const match = SUBTITLE_FONTS.find((f) => f.value.toLowerCase() === (fontName || '').toLowerCase())
  if (match) return match.cssStack
  return `"${fontName}", "Noto Sans", "Noto Sans SC", "Segoe UI", Arial, sans-serif`
}

export const DEFAULT_SUBTITLE_STYLE: SubtitleStyleConfig = {
  preset: 'classic_white',
  fontName: 'Arial',
  fontSize: 40,
  bold: false,
  italic: false,
  primaryColorHex: '#FFFFFF',
  secondaryTextColorHex: '#D8E2F2',
  outlineColorHex: '#000000',
  outlineWidth: 2,
  shadowDepth: 1,
  backgroundEnabled: false,
  bgColorHex: '#0B0C10',
  bgOpacity: 0.78,
  bgRadius: 8,
  bgPaddingX: 12,
  bgPaddingY: 6,
  bilingualSeparateBg: true,
  secondaryBgColorHex: '#10141D',
  secondaryBgOpacity: 0.72,
  verticalPos: 'bottom',
  horizontalAlign: 'center',
  marginV: 28,
  marginH: 20,
  lineSpacing: 1.25,
  maxWidthPercent: 92,
  bilingualOrder: 'translated_first',
  posX: null,
  posY: null,
  maskEnabled: false,
  maskAutoLayout: true,
  maskAutoSize: true,
  maskFixedWidthPct: null,
  maskFixedHeightPx: null,
  maskMaxWidthPct: 94,
  maskMaxHeightPct: 38,
  maskMinFontSize: 22,
  manualFontSize: false,
}

export const SUBTITLE_STYLE_PRESETS: Record<StylePresetId, { label: string; description: string; patch: Partial<SubtitleStyleConfig> }> = {
  netflix: {
    label: 'Netflix Style',
    description: 'Chữ trắng đậm, viền sắc nét, không khung nền',
    patch: {
      preset: 'netflix',
      fontName: 'Segoe UI',
      fontSize: 46,
      bold: true,
      italic: false,
      primaryColorHex: '#FFFFFF',
      secondaryTextColorHex: '#E2E8F0',
      outlineColorHex: '#000000',
      outlineWidth: 2.5,
      shadowDepth: 2,
      backgroundEnabled: false,
      verticalPos: 'bottom',
      horizontalAlign: 'center',
      marginV: 30,
    },
  },
  youtube: {
    label: 'YouTube Style',
    description: 'Nền đen mờ bo góc, chữ dễ đọc trên mọi cảnh sáng',
    patch: {
      preset: 'youtube',
      fontName: 'Roboto',
      fontSize: 42,
      bold: false,
      italic: false,
      primaryColorHex: '#FFFFFF',
      secondaryTextColorHex: '#CBD5E1',
      outlineColorHex: '#000000',
      outlineWidth: 0,
      shadowDepth: 0,
      backgroundEnabled: true,
      bgColorHex: '#080808',
      bgOpacity: 0.8,
      bgRadius: 6,
      bgPaddingX: 12,
      bgPaddingY: 5,
      bilingualSeparateBg: true,
      secondaryBgColorHex: '#080808',
      secondaryBgOpacity: 0.68,
      verticalPos: 'bottom',
      horizontalAlign: 'center',
      marginV: 28,
    },
  },
  classic_white: {
    label: 'Classic White',
    description: 'Kiểu truyền thống trắng viền đen cân đối',
    patch: {
      ...DEFAULT_SUBTITLE_STYLE,
      preset: 'classic_white',
    },
  },
  yellow_cinema: {
    label: 'Yellow Cinema',
    description: 'Chữ vàng rạp chiếu phim nổi bật',
    patch: {
      preset: 'yellow_cinema',
      fontName: 'Tahoma',
      fontSize: 46,
      bold: true,
      italic: false,
      primaryColorHex: '#FFE14D',
      secondaryTextColorHex: '#F1F5F9',
      outlineColorHex: '#111111',
      outlineWidth: 2.5,
      shadowDepth: 1.5,
      backgroundEnabled: false,
      verticalPos: 'bottom',
      horizontalAlign: 'center',
      marginV: 30,
    },
  },
  custom: {
    label: 'Custom',
    description: 'Tùy chỉnh tự do theo sở thích của bạn',
    patch: { preset: 'custom' },
  },
}

export function hexToAssColor(hex: string, opacity = 1.0): string {
  const clean = (hex || '#FFFFFF').replace('#', '').trim()
  const valid = /^[0-9a-fA-F]{6}$/.test(clean) ? clean.toUpperCase() : 'FFFFFF'
  const r = valid.slice(0, 2)
  const g = valid.slice(2, 4)
  const b = valid.slice(4, 6)
  const clamped = Math.max(0, Math.min(1, opacity))
  const alpha = Math.round((1 - clamped) * 255)
    .toString(16)
    .toUpperCase()
    .padStart(2, '0')
  return `&H${alpha}${b}${g}${r}`
}

export function assColorToHexAndOpacity(assColor: string | undefined, fallbackHex: string, fallbackOpacity = 1): { hex: string; opacity: number } {
  const raw = (assColor || '').trim().toUpperCase()
  if (raw.startsWith('&H') && raw.length === 10) {
    const aa = parseInt(raw.slice(2, 4), 16)
    const bb = raw.slice(4, 6)
    const gg = raw.slice(6, 8)
    const rr = raw.slice(8, 10)
    const opacity = Number.isFinite(aa) ? Math.round((1 - aa / 255) * 100) / 100 : fallbackOpacity
    return { hex: `#${rr}${gg}${bb}`, opacity }
  }
  if (/^#[0-9A-F]{6}$/.test(raw)) {
    return { hex: raw, opacity: fallbackOpacity }
  }
  return { hex: fallbackHex, opacity: fallbackOpacity }
}

export function posToAssAlignment(v: VerticalPos, h: HorizontalAlign): number {
  const col = h === 'left' ? 1 : h === 'right' ? 3 : 2
  const rowOffset = v === 'top' ? 6 : v === 'middle' ? 3 : 0
  return rowOffset + col
}

export function assAlignmentToPos(alignment: number): { verticalPos: VerticalPos; horizontalAlign: HorizontalAlign } {
  const a = Number(alignment || 2)
  const verticalPos: VerticalPos = a >= 7 ? 'top' : a >= 4 ? 'middle' : 'bottom'
  const mod = ((a - 1) % 3) + 1
  const horizontalAlign: HorizontalAlign = mod === 1 ? 'left' : mod === 3 ? 'right' : 'center'
  return { verticalPos, horizontalAlign }
}

export function hexToRgba(hex: string, opacity: number): string {
  const clean = (hex || '#000000').replace('#', '')
  if (clean.length !== 6) return `rgba(0,0,0,${opacity})`
  const r = parseInt(clean.slice(0, 2), 16) || 0
  const g = parseInt(clean.slice(2, 4), 16) || 0
  const b = parseInt(clean.slice(4, 6), 16) || 0
  return `rgba(${r}, ${g}, ${b}, ${Math.max(0, Math.min(1, opacity))})`
}

export function toAssStyleConfig(style: SubtitleStyleConfig): AssStyleConfig {
  return {
    preset: style.preset,
    font_name: style.fontName,
    font_size: style.fontSize,
    bold: style.bold,
    italic: style.italic,
    primary_color: hexToAssColor(style.primaryColorHex, 1.0),
    secondary_color: '&H0000FFFF',
    outline_color: hexToAssColor(style.outlineColorHex, 1.0),
    back_color: hexToAssColor(style.bgColorHex, style.bgOpacity),
    background_enabled: style.backgroundEnabled,
    bg_opacity: style.bgOpacity,
    bg_radius: style.bgRadius,
    bg_padding_x: style.bgPaddingX,
    bg_padding_y: style.bgPaddingY,
    bilingual_separate_bg: style.bilingualSeparateBg,
    secondary_text_color: hexToAssColor(style.secondaryTextColorHex, 1.0),
    secondary_back_color: hexToAssColor(style.secondaryBgColorHex, style.secondaryBgOpacity),
    secondary_bg_opacity: style.secondaryBgOpacity,
    border_style: style.backgroundEnabled ? 3 : 1,
    outline: style.outlineWidth,
    shadow: style.shadowDepth,
    alignment: posToAssAlignment(style.verticalPos, style.horizontalAlign),
    margin_v: style.marginV,
    margin_l: style.marginH,
    margin_r: style.marginH,
    line_spacing: style.lineSpacing,
    max_width_percent: style.maxWidthPercent,
    bilingual_order: style.bilingualOrder,
    pos_x: style.posX ?? null,
    pos_y: style.posY ?? null,
    mask_enabled: style.maskEnabled,
    mask_auto_layout: style.maskAutoLayout,
    mask_auto_size: style.maskAutoSize,
    mask_fixed_width_pct: style.maskFixedWidthPct ?? null,
    mask_fixed_height_px: style.maskFixedHeightPx ?? null,
    mask_max_width_pct: style.maskMaxWidthPct,
    mask_max_height_pct: style.maskMaxHeightPct,
    mask_min_font_size: style.maskMinFontSize,
    ...(style.manualFontSize ? { manual_font_size: true } : {}),
  }
}

export function fromAssStyleConfig(raw?: Record<string, any> | null, fallback = DEFAULT_SUBTITLE_STYLE): SubtitleStyleConfig {
  if (!raw || typeof raw !== 'object' || Object.keys(raw).length === 0) {
    return { ...fallback }
  }
  const primary = assColorToHexAndOpacity(raw.primary_color, fallback.primaryColorHex, 1)
  const outline = assColorToHexAndOpacity(raw.outline_color, fallback.outlineColorHex, 1)
  const bg = assColorToHexAndOpacity(raw.back_color, fallback.bgColorHex, fallback.bgOpacity)
  const secText = assColorToHexAndOpacity(raw.secondary_text_color, fallback.secondaryTextColorHex, 1)
  const secBg = assColorToHexAndOpacity(raw.secondary_back_color, fallback.secondaryBgColorHex, fallback.secondaryBgOpacity)
  const { verticalPos, horizontalAlign } = assAlignmentToPos(raw.alignment ?? 2)

  const bgEnabled =
    typeof raw.background_enabled === 'boolean'
      ? raw.background_enabled
      : Number(raw.border_style ?? 1) === 3

  return {
    preset: (raw.preset as StylePresetId) || fallback.preset,
    fontName: String(raw.font_name || fallback.fontName),
    fontSize: Number(raw.font_size ?? fallback.fontSize),
    bold: Boolean(raw.bold ?? fallback.bold),
    italic: Boolean(raw.italic ?? fallback.italic),
    primaryColorHex: primary.hex,
    secondaryTextColorHex: secText.hex,
    outlineColorHex: outline.hex,
    outlineWidth: Number(raw.outline ?? fallback.outlineWidth),
    shadowDepth: Number(raw.shadow ?? fallback.shadowDepth),
    backgroundEnabled: bgEnabled,
    bgColorHex: bg.hex,
    bgOpacity: Number(raw.bg_opacity ?? bg.opacity ?? fallback.bgOpacity),
    bgRadius: Number(raw.bg_radius ?? fallback.bgRadius),
    bgPaddingX: Number(raw.bg_padding_x ?? fallback.bgPaddingX),
    bgPaddingY: Number(raw.bg_padding_y ?? fallback.bgPaddingY),
    bilingualSeparateBg: raw.bilingual_separate_bg !== undefined ? Boolean(raw.bilingual_separate_bg) : fallback.bilingualSeparateBg,
    secondaryBgColorHex: secBg.hex,
    secondaryBgOpacity: Number(raw.secondary_bg_opacity ?? secBg.opacity ?? fallback.secondaryBgOpacity),
    verticalPos,
    horizontalAlign,
    marginV: Number(raw.margin_v ?? fallback.marginV),
    marginH: Number(raw.margin_l ?? fallback.marginH),
    lineSpacing: Number(raw.line_spacing ?? fallback.lineSpacing),
    maxWidthPercent: Number(raw.max_width_percent ?? fallback.maxWidthPercent),
    bilingualOrder: raw.bilingual_order === 'original_first' ? 'original_first' : 'translated_first',
    posX: typeof raw.pos_x === 'number' ? raw.pos_x : null,
    posY: typeof raw.pos_y === 'number' ? raw.pos_y : null,
    maskEnabled: Boolean(raw.mask_enabled ?? fallback.maskEnabled),
    maskAutoLayout: raw.mask_auto_layout !== undefined ? Boolean(raw.mask_auto_layout) : fallback.maskAutoLayout,
    maskAutoSize: raw.mask_auto_size !== undefined ? Boolean(raw.mask_auto_size) : fallback.maskAutoSize,
    maskFixedWidthPct: typeof raw.mask_fixed_width_pct === 'number' ? raw.mask_fixed_width_pct : null,
    maskFixedHeightPx: typeof raw.mask_fixed_height_px === 'number' ? raw.mask_fixed_height_px : null,
    maskMaxWidthPct: Number(raw.mask_max_width_pct ?? fallback.maskMaxWidthPct),
    maskMaxHeightPct: Number(raw.mask_max_height_pct ?? fallback.maskMaxHeightPct),
    maskMinFontSize: Number(raw.mask_min_font_size ?? fallback.maskMinFontSize),
    manualFontSize: Boolean(raw.manual_font_size ?? false),
  }
}

export function isSubtitleStyleCustomized(
  style: SubtitleStyleConfig,
  baseline: SubtitleStyleConfig = DEFAULT_SUBTITLE_STYLE
): boolean {
  if (style.posX != null || style.posY != null) return true
  const sameColor = (a: string, b: string) => (a || '').trim().toUpperCase() === (b || '').trim().toUpperCase()
  return (
    style.fontName !== baseline.fontName ||
    Number(style.fontSize) !== Number(baseline.fontSize) ||
    Boolean(style.bold) !== Boolean(baseline.bold) ||
    Boolean(style.italic) !== Boolean(baseline.italic) ||
    !sameColor(style.primaryColorHex, baseline.primaryColorHex) ||
    !sameColor(style.secondaryTextColorHex, baseline.secondaryTextColorHex) ||
    !sameColor(style.outlineColorHex, baseline.outlineColorHex) ||
    Number(style.outlineWidth) !== Number(baseline.outlineWidth) ||
    Number(style.shadowDepth) !== Number(baseline.shadowDepth) ||
    Boolean(style.backgroundEnabled) !== Boolean(baseline.backgroundEnabled) ||
    Boolean(style.maskEnabled) !== Boolean(baseline.maskEnabled) ||
    ((style.backgroundEnabled || style.maskEnabled) &&
      (!sameColor(style.bgColorHex, baseline.bgColorHex) ||
        Math.abs(Number(style.bgOpacity) - Number(baseline.bgOpacity)) > 0.01 ||
        Number(style.bgRadius) !== Number(baseline.bgRadius) ||
        Number(style.bgPaddingX) !== Number(baseline.bgPaddingX) ||
        Number(style.bgPaddingY) !== Number(baseline.bgPaddingY) ||
        Boolean(style.bilingualSeparateBg) !== Boolean(baseline.bilingualSeparateBg) ||
        !sameColor(style.secondaryBgColorHex, baseline.secondaryBgColorHex) ||
        Math.abs(Number(style.secondaryBgOpacity) - Number(baseline.secondaryBgOpacity)) > 0.01)) ||
    style.verticalPos !== baseline.verticalPos ||
    style.horizontalAlign !== baseline.horizontalAlign ||
    Number(style.marginV) !== Number(baseline.marginV) ||
    Number(style.marginH) !== Number(baseline.marginH) ||
    Math.abs(Number(style.lineSpacing) - Number(baseline.lineSpacing)) > 0.01 ||
    Number(style.maxWidthPercent) !== Number(baseline.maxWidthPercent) ||
    style.bilingualOrder !== baseline.bilingualOrder ||
    (style.preset !== baseline.preset && style.preset !== 'classic_white')
  )
}

export function getHardsubDefaultStyle(base: SubtitleStyleConfig = DEFAULT_SUBTITLE_STYLE): SubtitleStyleConfig {
  return {
    ...base,
    maskEnabled: true,
    backgroundEnabled: false,
    bgColorHex: '#000000',
    bgOpacity: 1.0,
    maskAutoLayout: true,
    maskAutoSize: true,
  }
}

export function getTightOcrRoiFallback(
  media?: {
    ocr_roi_box?: { x: number; y: number; w: number; h: number } | null
    ocr_roi_boxes?: Array<{ x: number; y: number; w: number; h: number }>
  } | null
): { x: number; y: number; w: number; h: number } | null {
  if (!media) return null
  const candidates = [
    ...(media.ocr_roi_boxes || []),
    ...(media.ocr_roi_box ? [media.ocr_roi_box] : []),
  ].filter(
    (b) =>
      b &&
      typeof b.x === 'number' &&
      typeof b.y === 'number' &&
      typeof b.w === 'number' &&
      typeof b.h === 'number' &&
      b.h >= 0.02 &&
      b.h <= 0.18 &&
      b.w >= 0.08 &&
      b.w * b.h <= 0.14
  )
  if (candidates.length === 0) return null
  const best = [...candidates].sort((a, b) => b.y - a.y || a.h - b.h)[0]
  return {
    x: Number(best.x.toFixed(4)),
    y: Number(best.y.toFixed(4)),
    w: Number(Math.min(1 - best.x, best.w).toFixed(4)),
    h: Number(Math.min(1 - best.y, best.h).toFixed(4)),
  }
}
