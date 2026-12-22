import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function formatTimecode(seconds: number): string {
  const safe = Math.max(0, Number.isFinite(seconds) ? seconds : 0)
  const totalMs = Math.round(safe * 1000)
  const ms = totalMs % 1000
  const totalSec = Math.floor(totalMs / 1000)
  const s = totalSec % 60
  const totalMin = Math.floor(totalSec / 60)
  const m = totalMin % 60
  const h = Math.floor(totalMin / 60)
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${String(ms).padStart(3, '0')}`
}

export function parseTimecode(raw: string): number | null {
  const s = raw.trim().replace(',', '.')
  if (!s) return null
  if (/^\d+(\.\d+)?$/.test(s)) {
    const val = Number(s)
    return Number.isFinite(val) && val >= 0 ? Math.round(val * 1000) / 1000 : null
  }
  const parts = s.split(':')
  if (parts.length === 2 || parts.length === 3) {
    const nums = parts.map((p) => Number(p))
    if (nums.some((n) => !Number.isFinite(n) || n < 0)) return null
    if (parts.length === 2) {
      return Math.round((nums[0] * 60 + nums[1]) * 1000) / 1000
    }
    return Math.round((nums[0] * 3600 + nums[1] * 60 + nums[2]) * 1000) / 1000
  }
  return null
}

export function formatDurationHuman(seconds?: number | null): string {
  if (!seconds || seconds <= 0) return '0s'
  const total = Math.round(seconds)
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = total % 60
  if (h > 0) return `${h}g ${m}p ${s}s`
  if (m > 0) return `${m}p ${s}s`
  return `${s}s`
}

export function formatElapsedSeconds(seconds?: number | null): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) return '0s'
  if (seconds < 10) return `${seconds.toFixed(1)}s`
  return formatDurationHuman(seconds)
}

export function formatBytes(bytes?: number | null): string {
  if (!bytes || bytes <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB']
  let val = bytes
  let idx = 0
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024
    idx++
  }
  return `${val.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`
}

export function detectedCaseLabelVi(code: string): string {
  const map: Record<string, string> = {
    CASE_A_SUBTITLE_TRACK: 'Phụ đề có sẵn trong video (Track nhúng)',
    CASE_B_AUDIO_ONLY: 'Không tìm thấy phụ đề, cần nhận dạng giọng nói',
    CASE_C_BURNED_IN_OCR: 'Phụ đề ghép cứng được phát hiện bằng OCR',
    CASE_D_SILENT_VIDEO: 'Không tìm thấy phụ đề và không có âm thanh',
  }
  return map[code] || code
}

export function jobStateLabelVi(state: string): string {
  const map: Record<string, string> = {
    PENDING: 'Đang chờ',
    PROBING: 'Phân tích video',
    EXTRACTING: 'Trích xuất dữ liệu',
    TRANSCRIBING: 'Nhận diện lời thoại',
    TRANSLATING: 'Dịch sang tiếng Việt',
    REVIEWING: 'Kiểm duyệt AI',
    VALIDATING: 'Kiểm tra chất lượng',
    EXPORTING: 'Đang xuất file',
    COMPLETED: 'Hoàn thành',
    FAILED: 'Thất bại',
    PAUSED: 'Đã tạm dừng',
    CANCELLED: 'Đã hủy',
  }
  return map[state] || state
}

export function translationStyleLabelVi(style: string): string {
  const map: Record<string, string> = {
    natural: 'Tự nhiên theo ngữ cảnh — Natural Contextual (Mặc định)',
    formal: 'Trang trọng / Hội nghị',
    casual: 'Thân mật / Đời thường',
    documentary: 'Phim tài liệu / Thuyết minh',
    movie_tv: 'Phim ảnh / Truyền hình',
    technical: 'Kỹ thuật / Chuyên ngành',
    educational: 'Giáo dục / Giảng dạy',
  }
  return map[style] || style
}

export function providerModeLabelVi(mode: string): string {
  const map: Record<string, string> = {
    gemini_only: 'Gemini API (Dịch trực tiếp)',
    gemini_high_quality: 'Gemini API (Dịch trực tiếp)',
  }
  return map[mode] || 'Gemini API (Dịch trực tiếp)'
}

export function parseApiTimestampMs(iso?: string | null): number {
  if (!iso) return Number.NaN
  let s = iso.trim()
  if (!s) return Number.NaN
  if (/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}/.test(s)) {
    s = s.replace(' ', 'T')
  }
  if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?$/.test(s)) {
    s += 'Z'
  }
  return Date.parse(s)
}

export function formatRelativeDate(iso: string): string {
  try {
    const ms = parseApiTimestampMs(iso)
    const d = Number.isFinite(ms) ? new Date(ms) : new Date(iso)
    return d.toLocaleString('vi-VN', {
      day: '2-digit',
      month: '2-digit',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    })
  } catch {
    return iso
  }
}

export function issueTypeLabelVi(issueType: string): string {
  const map: Record<string, string> = {
    mistranslation: 'Dịch sai nghĩa',
    omission: 'Thiếu nội dung',
    grammar: 'Lỗi ngữ pháp',
    terminology: 'Thuật ngữ / Tên riêng',
    unnatural_translation: 'Chưa tự nhiên',
    subtitle_too_long: 'Phụ đề quá dài',
    timing_issue: 'Vấn đề timestamp',
  }
  return map[issueType] || issueType
}

export function suggestionStatusLabelVi(status: string): string {
  const map: Record<string, string> = {
    pending: 'Chờ duyệt',
    accepted: 'Đã chấp nhận',
    rejected: 'Đã từ chối',
    manually_edited: 'Đã tự chỉnh sửa',
  }
  return map[status] || status
}

const ACTIVE_PROJECT_SESSION_KEY = 'vietdub_active_project_id'

export function getActiveProjectIdSession(): string {
  try {
    return window.sessionStorage.getItem(ACTIVE_PROJECT_SESSION_KEY) || ''
  } catch {
    return ''
  }
}

export function setActiveProjectIdSession(projectId: string | null | undefined): void {
  try {
    if (projectId && projectId.trim()) {
      window.sessionStorage.setItem(ACTIVE_PROJECT_SESSION_KEY, projectId.trim())
    }
  } catch {
    // ignore storage quota / privacy mode errors
  }
}

export function computeTextMetrics(text: string, startSec: number, endSec: number) {
  const normalized = (text || '').replace(/\r\n/g, '\n').trim()
  const lines = normalized ? normalized.split('\n').map((l) => l.trim()).filter(Boolean) : []
  const lineCount = lines.length
  const maxLineChars = lines.reduce((m, l) => Math.max(m, l.length), 0)
  const totalChars = lines.join('').length
  const duration = Math.max(0.001, endSec - startSec)
  const cps = normalized ? Math.round((totalChars / duration) * 10) / 10 : 0
  return { lineCount, maxLineChars, totalChars, duration, cps }
}
