import React, { useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { AlertTriangle, Cpu, Keyboard, RotateCcw, Settings } from 'lucide-react'
import { api } from '../lib/api'
import { SUBTITLE_FONTS } from '../lib/subtitleStyle'
import {
  DEFAULT_KEYBOARD_SHORTCUTS,
  findShortcutConflicts,
  normalizeKeyboardEvent,
  saveCachedShortcutConfig,
  SHORTCUT_DEFINITIONS,
  ShortcutActionId,
  ShortcutMap,
} from '../lib/keyboardShortcuts'
import { Badge, Button, Card, CardContent, CardHeader, CardTitle, Input, Label, Select, Switch } from '../components/ui/primitives'

export function SettingsPage() {
  const qc = useQueryClient()
  const { data: cfg, isLoading } = useQuery({
    queryKey: ['app-settings'],
    queryFn: api.getSettings,
  })

  const [chunkSeconds, setChunkSeconds] = useState(600)
  const [overlapSeconds, setOverlapSeconds] = useState(10)
  const [maxJobs, setMaxJobs] = useState(1)
  const [maxChunkWorkers, setMaxChunkWorkers] = useState(2)
  const [maxUploadMb, setMaxUploadMb] = useState(4096)
  const [defaultStyle, setDefaultStyle] = useState('natural')
  const [ocrMode, setOcrMode] = useState<'fast' | 'balanced' | 'accurate'>('balanced')
  const [ocrIntervalSeconds, setOcrIntervalSeconds] = useState(0.5)
  const [ocrFps, setOcrFps] = useState(2.0)
  const [maxConcurrentOcr, setMaxConcurrentOcr] = useState(1)
  const [ocrBottomRatio, setOcrBottomRatio] = useState(0.28)
  const [maxLines, setMaxLines] = useState(2)
  const [maxCharsPerLine, setMaxCharsPerLine] = useState(54)
  const [targetCpsMin, setTargetCpsMin] = useState(17)
  const [targetCpsMax, setTargetCpsMax] = useState(20)
  const [minDuration, setMinDuration] = useState(1.0)
  const [maxDuration, setMaxDuration] = useState(7.0)
  const [shortcutsEnabled, setShortcutsEnabled] = useState(true)
  const [shortcuts, setShortcuts] = useState<ShortcutMap>({ ...DEFAULT_KEYBOARD_SHORTCUTS })
  const [capturingId, setCapturingId] = useState<ShortcutActionId | null>(null)
  const [shortcutWarning, setShortcutWarning] = useState<string | null>(null)
  const [fontName, setFontName] = useState('Arial')
  const [fontSize, setFontSize] = useState(40)
  const [bgModeDefault, setBgModeDefault] = useState<'off' | 'box' | 'mask'>('off')
  const [maxWidthPercent, setMaxWidthPercent] = useState(92)
  const [marginV, setMarginV] = useState(28)
  const [bilingualOrderDefault, setBilingualOrderDefault] = useState<'translated_first' | 'original_first'>('translated_first')
  const [ttsDefaultEngine, setTtsDefaultEngine] = useState<'vieneu'>('vieneu')
  const [ttsPrecision, setTtsPrecision] = useState<'int8' | 'fp32'>('int8')
  const [ttsProfile, setTtsProfile] = useState<'eco' | 'balanced' | 'performance'>('balanced')
  const [ttsThreads, setTtsThreads] = useState(4)
  const [ttsRamThresholdMb, setTtsRamThresholdMb] = useState(2048)
  const [ttsPauseOnExport, setTtsPauseOnExport] = useState(true)
  const [ttsMaxAutoSpeed, setTtsMaxAutoSpeed] = useState(1.25)
  const [ttsModelsCacheDir, setTtsModelsCacheDir] = useState('')
  const [savedNotice, setSavedNotice] = useState<string | null>(null)
  const [errorNotice, setErrorNotice] = useState<string | null>(null)

  useEffect(() => {
    if (!cfg) return
    setChunkSeconds(cfg.chunk_duration_seconds ?? 900)
    setOverlapSeconds(cfg.overlap_seconds ?? 10)
    setMaxJobs(cfg.max_concurrent_jobs ?? 1)
    setMaxChunkWorkers(cfg.max_chunk_workers ?? 2)
    setMaxUploadMb(cfg.max_upload_mb ?? 4096)
    setDefaultStyle(cfg.default_translation_style ?? 'natural')
    const mode = (cfg.ocr_mode === 'fast' || cfg.ocr_mode === 'accurate' ? cfg.ocr_mode : 'balanced') as 'fast' | 'balanced' | 'accurate'
    setOcrMode(mode)
    const iv = cfg.ocr_sample_interval_seconds ?? (cfg.ocr_fps ? Number((1 / cfg.ocr_fps).toFixed(2)) : 0.5)
    setOcrIntervalSeconds(iv)
    setOcrFps(cfg.ocr_fps ?? 2.0)
    setMaxConcurrentOcr(cfg.max_concurrent_ocr_jobs ?? 1)
    setOcrBottomRatio(cfg.ocr_roi_bottom_ratio ?? 0.28)
    setMaxLines(cfg.subtitle_max_lines ?? 2)
    setMaxCharsPerLine(cfg.subtitle_max_chars_per_line ?? 54)
    setTargetCpsMin(cfg.subtitle_target_cps_min ?? 17.0)
    setTargetCpsMax(cfg.subtitle_target_cps_max ?? 20.0)
    setMinDuration(cfg.subtitle_min_duration ?? 1.0)
    setMaxDuration(cfg.subtitle_max_duration ?? 7.0)
    setShortcutsEnabled(cfg.keyboard_shortcuts_enabled !== false)
    const nextShortcuts: ShortcutMap = {
      ...DEFAULT_KEYBOARD_SHORTCUTS,
      ...(cfg.keyboard_shortcuts || {}),
    }
    setShortcuts(nextShortcuts)
    saveCachedShortcutConfig({ enabled: cfg.keyboard_shortcuts_enabled !== false, bindings: nextShortcuts })
    setFontName(cfg.ass_style?.font_name ?? 'Arial')
    setFontSize(cfg.ass_style?.font_size ?? 40)
    const assCfg = cfg.ass_style || {}
    setBgModeDefault(assCfg.mask_enabled ? 'mask' : assCfg.background_enabled || assCfg.border_style === 3 ? 'box' : 'off')
    setMaxWidthPercent(assCfg.max_width_percent ?? 92)
    setMarginV(assCfg.margin_v ?? 28)
    setBilingualOrderDefault(assCfg.bilingual_order === 'original_first' ? 'original_first' : 'translated_first')
    const ltts = cfg.local_tts || {}
    setTtsDefaultEngine('vieneu')
    setTtsPrecision(ltts.precision === 'fp32' ? 'fp32' : 'int8')
    setTtsProfile(ltts.resource_profile === 'eco' || ltts.resource_profile === 'performance' ? ltts.resource_profile : 'balanced')
    setTtsThreads(Number(ltts.cpu_threads ?? 4))
    setTtsRamThresholdMb(Number(ltts.ram_pause_threshold_mb ?? 2048))
    setTtsPauseOnExport(ltts.pause_during_heavy_export !== false)
    setTtsMaxAutoSpeed(Number(ltts.max_auto_speed ?? 1.25))
    setTtsModelsCacheDir(String(ltts.models_cache_dir ?? ''))
  }, [cfg])

  const conflicts = React.useMemo(() => findShortcutConflicts(shortcuts), [shortcuts])
  const hasConflicts = Object.keys(conflicts).length > 0

  useEffect(() => {
    if (!capturingId) return
    const onKeyDown = (e: KeyboardEvent) => {
      e.preventDefault()
      e.stopPropagation()
      if (e.key === 'Escape') {
        setCapturingId(null)
        return
      }
      const combo = normalizeKeyboardEvent(e)
      if (!combo) return
      const duplicateWith = SHORTCUT_DEFINITIONS.find(
        (d) => d.id !== capturingId && (shortcuts[d.id] || '').toLowerCase() === combo.toLowerCase()
      )
      setShortcuts((prev) => ({ ...prev, [capturingId]: combo }))
      setCapturingId(null)
      if (duplicateWith) {
        setShortcutWarning(`Cảnh báo: Phím "${combo}" bị trùng với "${duplicateWith.label}". Hãy đổi lại trước khi lưu.`)
      } else {
        setShortcutWarning(null)
      }
    }
    window.addEventListener('keydown', onKeyDown, true)
    return () => window.removeEventListener('keydown', onKeyDown, true)
  }, [capturingId, shortcuts])

  const handleRestoreDefaultShortcuts = () => {
    setShortcuts({ ...DEFAULT_KEYBOARD_SHORTCUTS })
    setShortcutWarning(null)
    setCapturingId(null)
  }

  const validateForm = (): string | null => {
    const checks: Array<[boolean, string]> = [
      [!Number.isFinite(maxLines) || maxLines < 1 || maxLines > 4, 'Số dòng tối đa mỗi phụ đề phải từ 1 đến 4.'],
      [!Number.isFinite(maxCharsPerLine) || maxCharsPerLine < 24 || maxCharsPerLine > 100, 'Số ký tự tối đa mỗi dòng phải từ 24 đến 100.'],
      [!Number.isFinite(targetCpsMin) || targetCpsMin < 10 || targetCpsMin > 25, 'CPS mục tiêu tối thiểu phải từ 10 đến 25.'],
      [!Number.isFinite(targetCpsMax) || targetCpsMax < 14 || targetCpsMax > 35, 'CPS mục tiêu tối đa phải từ 14 đến 35.'],
      [targetCpsMin > targetCpsMax, 'CPS tối thiểu không được lớn hơn CPS tối đa.'],
      [!Number.isFinite(minDuration) || minDuration < 0.4 || minDuration > 3.0, 'Thời lượng hiển thị tối thiểu phải từ 0.4 đến 3.0 giây.'],
      [!Number.isFinite(maxDuration) || maxDuration < 3.0 || maxDuration > 15.0, 'Thời lượng hiển thị tối đa phải từ 3.0 đến 15.0 giây.'],
      [minDuration > maxDuration, 'Thời lượng tối thiểu không được lớn hơn thời lượng tối đa.'],
      [!Number.isFinite(chunkSeconds) || chunkSeconds < 60 || chunkSeconds > 3600, 'Thời lượng mỗi chunk phải từ 60 đến 3600 giây.'],
      [!Number.isFinite(overlapSeconds) || overlapSeconds < 0 || overlapSeconds > 60, 'Độ chồng lấn giữa các chunk phải từ 0 đến 60 giây.'],
      [overlapSeconds >= chunkSeconds, 'Độ chồng lấn chunk phải nhỏ hơn thời lượng mỗi chunk.'],
      [!Number.isFinite(maxJobs) || maxJobs < 1 || maxJobs > 3, 'Số job chạy song song tối đa phải từ 1 đến 3.'],
      [!Number.isFinite(maxChunkWorkers) || maxChunkWorkers < 1 || maxChunkWorkers > 4, 'Số worker nhận diện chunk phải từ 1 đến 4.'],
      [!Number.isFinite(maxUploadMb) || maxUploadMb < 100 || maxUploadMb > 20480, 'Giới hạn dung lượng tải lên phải từ 100 đến 20480 MB.'],
      [!Number.isFinite(ocrIntervalSeconds) || ocrIntervalSeconds < 0.2 || ocrIntervalSeconds > 5.0, 'Khoảng lấy mẫu OCR phải từ 0.2 đến 5.0 giây/frame.'],
      [!Number.isFinite(ocrFps) || ocrFps < 0.2 || ocrFps > 5.0, 'Tần suất lấy mẫu OCR phải từ 0.2 đến 5.0 FPS.'],
      [!Number.isFinite(maxConcurrentOcr) || maxConcurrentOcr < 1 || maxConcurrentOcr > 2, 'Số tác vụ OCR chạy đồng thời phải từ 1 đến 2.'],
      [!Number.isFinite(ocrBottomRatio) || ocrBottomRatio < 0.1 || ocrBottomRatio > 0.6, 'Tỷ lệ vùng đáy quét OCR phải từ 0.10 đến 0.60.'],
      [!fontName.trim(), 'Tên font chữ ASS mặc định không được để trống.'],
      [!Number.isFinite(fontSize) || fontSize < 10 || fontSize > 96, 'Cỡ chữ ASS mặc định phải từ 10 đến 96.'],
      [!Number.isFinite(maxWidthPercent) || maxWidthPercent < 35 || maxWidthPercent > 100, 'Độ rộng ngắt 2 dòng (%) phải từ 35 đến 100.'],
      [!Number.isFinite(marginV) || marginV < 0 || marginV > 300, 'Khoảng cách lề dưới ASS (MarginV) phải từ 0 đến 300.'],
      [hasConflicts, 'Phát hiện phím tắt bị trùng lặp. Vui lòng đổi phím khác trước khi lưu.'],
    ]
    for (const [invalid, msg] of checks) {
      if (invalid) return msg
    }
    return null
  }

  const saveMut = useMutation({
    mutationFn: () =>
      api.saveSettings({
        chunk_duration_seconds: chunkSeconds,
        overlap_seconds: overlapSeconds,
        max_concurrent_jobs: maxJobs,
        max_chunk_workers: maxChunkWorkers,
        max_upload_mb: maxUploadMb,
        default_translation_style: defaultStyle,
        ocr_mode: ocrMode,
        ocr_sample_interval_seconds: ocrIntervalSeconds,
        ocr_fps: ocrFps,
        max_concurrent_ocr_jobs: maxConcurrentOcr,
        ocr_roi_bottom_ratio: ocrBottomRatio,
        subtitle_max_lines: maxLines,
        subtitle_max_chars_per_line: maxCharsPerLine,
        subtitle_target_cps_min: targetCpsMin,
        subtitle_target_cps_max: targetCpsMax,
        subtitle_min_duration: minDuration,
        subtitle_max_duration: maxDuration,
        keyboard_shortcuts_enabled: shortcutsEnabled,
        keyboard_shortcuts: shortcuts,
        ass_style: {
          ...(cfg?.ass_style || {}),
          font_name: fontName.trim(),
          font_size: fontSize,
          background_enabled: bgModeDefault === 'box',
          border_style: bgModeDefault === 'box' ? 3 : 1,
          mask_enabled: bgModeDefault === 'mask',
          max_width_percent: maxWidthPercent,
          margin_v: marginV,
          bilingual_order: bilingualOrderDefault,
        },
        local_tts: {
          default_engine: ttsDefaultEngine,
          precision: ttsPrecision,
          resource_profile: ttsProfile,
          cpu_threads: ttsThreads,
          ram_pause_threshold_mb: ttsRamThresholdMb,
          pause_during_heavy_export: ttsPauseOnExport,
          max_auto_speed: ttsMaxAutoSpeed,
          models_cache_dir: ttsModelsCacheDir.trim(),
        },
      }),
    onSuccess: (nextCfg) => {
      saveCachedShortcutConfig({ enabled: shortcutsEnabled, bindings: shortcuts })
      setErrorNotice(null)
      setSavedNotice('Đã lưu cài đặt hệ thống, tiêu chuẩn phụ đề và phím tắt.')
      qc.setQueryData(['app-settings'], nextCfg)
      qc.invalidateQueries({ queryKey: ['app-settings'] })
    },
    onError: (err: any) => {
      setSavedNotice(null)
      setErrorNotice(err?.message || 'Không thể lưu cài đặt hệ thống.')
    },
  })

  const resetMut = useMutation({
    mutationFn: () => api.resetSettings(),
    onSuccess: (nextCfg) => {
      const nextShortcuts: ShortcutMap = {
        ...DEFAULT_KEYBOARD_SHORTCUTS,
        ...(nextCfg?.keyboard_shortcuts || {}),
      }
      saveCachedShortcutConfig({ enabled: nextCfg?.keyboard_shortcuts_enabled !== false, bindings: nextShortcuts })
      setErrorNotice(null)
      setShortcutWarning(null)
      setCapturingId(null)
      setSavedNotice('Đã khôi phục toàn bộ Cài đặt hệ thống về giá trị mặc định.')
      qc.setQueryData(['app-settings'], nextCfg)
      qc.invalidateQueries({ queryKey: ['app-settings'] })
    },
    onError: (err: any) => {
      setSavedNotice(null)
      setErrorNotice(err?.message || 'Không thể khôi phục cài đặt mặc định.')
    },
  })

  const handleSaveSettings = () => {
    const err = validateForm()
    if (err) {
      setSavedNotice(null)
      setErrorNotice(err)
      return
    }
    setErrorNotice(null)
    saveMut.mutate()
  }

  return (
    <div className="mx-auto max-w-4xl space-y-6 p-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-white">Cài đặt hệ thống</h1>
          <p className="mt-1 text-sm text-slate-400">
            Tinh chỉnh phân đoạn video dài, tiêu chuẩn độ dài phụ đề (CPS / số dòng / ký tự), OCR và định dạng xuất ASS.
          </p>
        </div>
        <Button
          variant="outline"
          size="sm"
          onClick={() => resetMut.mutate()}
          disabled={resetMut.isPending || saveMut.isPending}
        >
          <RotateCcw className="h-3.5 w-3.5" />
          {resetMut.isPending ? 'Đang khôi phục...' : 'Khôi phục mặc định'}
        </Button>
      </div>

      {errorNotice && (
        <div className="flex items-start gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <span>{errorNotice}</span>
        </div>
      )}

      {savedNotice && (
        <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-200">
          {savedNotice}
        </div>
      )}

      {isLoading ? (
        <Card><CardContent className="text-sm text-slate-400">Đang tải...</CardContent></Card>
      ) : (
        <>
          <Card>
            <CardHeader className="flex items-center gap-2">
              <Settings className="h-4 w-4 text-[#7BA0FF]" />
              <CardTitle>Tiêu chuẩn độ dài phụ đề &amp; Tốc độ đọc (Smart Length Fix)</CardTitle>
            </CardHeader>
            <CardContent className="grid grid-cols-1 gap-4 md:grid-cols-3">
              <div>
                <Label>Số dòng tối đa mỗi phụ đề (mặc định: 2)</Label>
                <Input type="number" min={1} max={4} value={maxLines} onChange={(e) => setMaxLines(Number(e.target.value))} />
              </div>
              <div>
                <Label>Số ký tự tối đa mỗi dòng (42–60, mặc định: 54)</Label>
                <Input type="number" min={24} max={100} value={maxCharsPerLine} onChange={(e) => setMaxCharsPerLine(Number(e.target.value))} />
              </div>
              <div>
                <Label>CPS mục tiêu tối đa (ký tự/giây, mặc định: 20)</Label>
                <Input type="number" step="0.5" min={14} max={35} value={targetCpsMax} onChange={(e) => setTargetCpsMax(Number(e.target.value))} />
              </div>
              <div>
                <Label>CPS mục tiêu tối thiểu (mặc định: 17)</Label>
                <Input type="number" step="0.5" min={10} max={25} value={targetCpsMin} onChange={(e) => setTargetCpsMin(Number(e.target.value))} />
              </div>
              <div>
                <Label>Thời lượng tối thiểu (giây, mặc định: 1.0s)</Label>
                <Input type="number" step="0.1" min={0.4} max={3.0} value={minDuration} onChange={(e) => setMinDuration(Number(e.target.value))} />
              </div>
              <div>
                <Label>Thời lượng tối đa (giây, mặc định: 7.0s)</Label>
                <Input type="number" step="0.5" min={3.0} max={15.0} value={maxDuration} onChange={(e) => setMaxDuration(Number(e.target.value))} />
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Xử lý video dài &amp; Tài nguyên cục bộ</CardTitle>
            </CardHeader>
            <CardContent className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div>
                <Label>Độ dài mỗi chunk audio (giây, mặc định 900s = 15 phút)</Label>
                <Input type="number" min={60} max={3600} value={chunkSeconds} onChange={(e) => setChunkSeconds(Number(e.target.value))} />
              </div>
              <div>
                <Label>Độ chồng lấn giữa các chunk (Overlap giây, mặc định 10s)</Label>
                <Input type="number" min={0} max={60} value={overlapSeconds} onChange={(e) => setOverlapSeconds(Number(e.target.value))} />
              </div>
              <div>
                <Label>Số job chạy song song tối đa</Label>
                <Input type="number" min={1} max={3} value={maxJobs} onChange={(e) => setMaxJobs(Number(e.target.value))} />
              </div>
              <div>
                <Label>Số worker nhận diện chunk song song (tối ưu 16GB RAM)</Label>
                <Input type="number" min={1} max={4} value={maxChunkWorkers} onChange={(e) => setMaxChunkWorkers(Number(e.target.value))} />
              </div>
              <div>
                <Label>Giới hạn dung lượng video tải lên (MB)</Label>
                <Input type="number" min={100} max={20480} value={maxUploadMb} onChange={(e) => setMaxUploadMb(Number(e.target.value))} />
              </div>
              <div>
                <Label>Phong cách dịch mặc định</Label>
                <Select value={defaultStyle} onChange={(e) => setDefaultStyle(e.target.value)}>
                  <option value="natural">Tự nhiên theo ngữ cảnh — Natural Contextual (Mặc định)</option>
                  <option value="movie_tv">Phim ảnh / Truyền hình</option>
                  <option value="documentary">Phim tài liệu</option>
                  <option value="educational">Giáo dục</option>
                  <option value="technical">Kỹ thuật</option>
                  <option value="formal">Trang trọng</option>
                  <option value="casual">Thân mật</option>
                </Select>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>OCR &amp; Giao diện phụ đề ASS mặc định</CardTitle>
            </CardHeader>
            <CardContent className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div>
                <Label>Chế độ lấy mẫu OCR mặc định</Label>
                <Select
                  value={ocrMode}
                  onChange={(e) => {
                    const nextMode = (e.target.value === 'fast' || e.target.value === 'accurate' ? e.target.value : 'balanced') as 'fast' | 'balanced' | 'accurate'
                    setOcrMode(nextMode)
                    if (nextMode === 'fast') {
                      setOcrFps(1.0)
                      setOcrIntervalSeconds(1.0)
                    } else if (nextMode === 'balanced') {
                      setOcrFps(2.0)
                      setOcrIntervalSeconds(0.5)
                    } else {
                      setOcrFps(4.0)
                      setOcrIntervalSeconds(0.25)
                    }
                  }}
                >
                  <option value="fast">FAST — 1 FPS (Nhanh nhất, video nói chậm)</option>
                  <option value="balanced">BALANCED — 2 FPS (Mặc định khuyến nghị)</option>
                  <option value="accurate">ACCURATE — 4 FPS (Phụ đề nhanh, câu ngắn)</option>
                </Select>
                <div className="mt-1 text-[11px] text-slate-500">
                  Mặc định BALANCED (2 FPS) cân bằng giữa tốc độ và độ chính xác bắt câu ngắn.
                </div>
              </div>
              <div>
                <Label>Khoảng lấy mẫu OCR (giây / frame — mặc định: 0.5s = 2 FPS)</Label>
                <Input
                  type="number"
                  step="0.25"
                  min={0.2}
                  max={5.0}
                  value={ocrIntervalSeconds}
                  onChange={(e) => {
                    const nextIv = Number(e.target.value)
                    setOcrIntervalSeconds(nextIv)
                    if (Number.isFinite(nextIv) && nextIv >= 0.2 && nextIv <= 5.0) {
                      setOcrFps(Number((1 / nextIv).toFixed(3)))
                    }
                  }}
                />
                <div className="mt-1 text-[11px] text-slate-500">
                  Tương đương ~{Number.isFinite(ocrFps) ? ocrFps : 2.0} FPS (tự giãn khi nhiều frame trống).
                </div>
              </div>
              <div>
                <Label>Giới hạn tác vụ OCR chạy đồng thời (1–2, mặc định: 1)</Label>
                <Input
                  type="number"
                  min={1}
                  max={2}
                  value={maxConcurrentOcr}
                  onChange={(e) => setMaxConcurrentOcr(Number(e.target.value))}
                />
              </div>
              <div>
                <Label>Tỷ lệ vùng đáy quét phụ đề OCR (0.10 - 0.60)</Label>
                <Input type="number" step="0.02" min={0.1} max={0.6} value={ocrBottomRatio} onChange={(e) => setOcrBottomRatio(Number(e.target.value))} />
              </div>
              <div>
                <Label>Font chữ mặc định khi xuất ASS / MP4</Label>
                <Select value={fontName} onChange={(e) => setFontName(e.target.value)}>
                  {!SUBTITLE_FONTS.some((f) => f.value === fontName) && fontName && (
                    <option value={fontName}>{fontName} (Tùy chỉnh)</option>
                  )}
                  {SUBTITLE_FONTS.map((f) => (
                    <option key={f.value} value={f.value}>
                      {f.label}
                    </option>
                  ))}
                </Select>
              </div>
              <div>
                <Label>Cỡ chữ ASS mặc định</Label>
                <Input type="number" min={10} max={96} value={fontSize} onChange={(e) => setFontSize(Number(e.target.value))} />
              </div>
              <div>
                <Label>Chế độ nền phụ đề mặc định</Label>
                <Select value={bgModeDefault} onChange={(e) => setBgModeDefault(e.target.value as 'off' | 'box' | 'mask')}>
                  <option value="off">Tắt nền (Mặc định — Chữ viền đen)</option>
                  <option value="box">Nền chữ (Khung nền mờ)</option>
                  <option value="mask">Che chữ gốc (Tự động — Mask)</option>
                </Select>
              </div>
              <div>
                <Label>Độ rộng ngang phụ đề mặc định (% — mặc định: 92%)</Label>
                <Input
                  type="number"
                  min={35}
                  max={100}
                  step={2}
                  value={maxWidthPercent}
                  onChange={(e) => setMaxWidthPercent(Number(e.target.value))}
                />
                <div className="mt-1 text-[11px] text-slate-500">
                  Câu ngắn giữ gọn; câu dài hoặc nhiều dòng tự mở rộng tối đa tới 96% và tự thu nhỏ cỡ chữ vừa khung hình.
                </div>
              </div>
              <div>
                <Label>Khoảng cách lề dưới ASS (MarginV — mặc định: 28)</Label>
                <Input type="number" min={0} max={300} value={marginV} onChange={(e) => setMarginV(Number(e.target.value))} />
              </div>
              <div>
                <Label>Thứ tự dòng song ngữ mặc định</Label>
                <Select value={bilingualOrderDefault} onChange={(e) => setBilingualOrderDefault(e.target.value as 'translated_first' | 'original_first')}>
                  <option value="translated_first">Bản dịch trên — Gốc dưới</option>
                  <option value="original_first">Bản gốc trên — Dịch dưới</option>
                </Select>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Keyboard className="h-4 w-4 text-[#7BA0FF]" />
                <CardTitle>Keyboard Shortcuts — Phím tắt trình phát &amp; chỉnh sửa</CardTitle>
              </div>
              <div className="flex flex-wrap items-center gap-3">
                <div className="flex items-center gap-2 text-xs text-slate-300">
                  <span>Bật phím tắt</span>
                  <Switch checked={shortcutsEnabled} onChange={setShortcutsEnabled} />
                </div>
                <Button size="sm" variant="outline" onClick={handleRestoreDefaultShortcuts}>
                  <RotateCcw className="h-3.5 w-3.5" /> Khôi phục phím tắt
                </Button>
              </div>
            </CardHeader>
            <CardContent className="space-y-3 text-xs">
              {(shortcutWarning || hasConflicts) && (
                <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-rose-200">
                  {shortcutWarning ||
                    'Phát hiện phím tắt bị trùng lặp! Vui lòng gán phím khác nhau cho từng thao tác trước khi lưu.'}
                </div>
              )}
              <div className="divide-y divide-[#232734] rounded-lg border border-[#232734] bg-[#0E1016]">
                {SHORTCUT_DEFINITIONS.map((def) => {
                  const combo = shortcuts[def.id] || def.defaultKey
                  const isDup = Boolean(conflicts[combo.trim().toLowerCase()])
                  const isCapturing = capturingId === def.id
                  return (
                    <div key={def.id} className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5">
                      <div>
                        <div className="font-medium text-white">{def.label}</div>
                        <div className="text-[11px] text-slate-500">Mặc định: {def.defaultKey}</div>
                      </div>
                      <div className="flex items-center gap-2">
                        <Badge tone={isDup ? 'danger' : 'neutral'}>{combo}</Badge>
                        {isDup && <span className="text-[11px] text-rose-400">Trùng phím</span>}
                        <Button
                          size="sm"
                          variant={isCapturing ? 'primary' : 'secondary'}
                          onClick={() => setCapturingId(isCapturing ? null : def.id)}
                        >
                          {isCapturing ? 'Nhấn tổ hợp phím (Esc hủy)...' : 'Đổi phím'}
                        </Button>
                      </div>
                    </div>
                  )
                })}
              </div>
              <p className="text-[11px] text-slate-500">
                Phím tua / phát video tự động tắt khi bạn đang gõ văn bản để không ảnh hưởng nhập liệu của trình duyệt.
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-[#7BA0FF]" />
              <CardTitle>Local TTS &amp; Giới hạn phần cứng (CPU-Only)</CardTitle>
            </CardHeader>
            <CardContent className="grid grid-cols-1 gap-4 text-xs sm:grid-cols-2">
              <div>
                <Label>Engine Local TTS mặc định</Label>
                <Select value={ttsDefaultEngine} onChange={(e) => setTtsDefaultEngine(e.target.value as 'vieneu')}>
                  <option value="vieneu">VieNeu-TTS v3 Turbo (ONNX CPU — Hỗ trợ Voice Clone)</option>
                </Select>
              </div>
              <div>
                <Label>Độ chính xác ONNX (VieNeu)</Label>
                <Select value={ttsPrecision} onChange={(e) => setTtsPrecision(e.target.value as 'int8' | 'fp32')}>
                  <option value="int8">INT8 (Mặc định — Nhẹ RAM 1.3 GB, RTF ~1.0x)</option>
                  <option value="fp32">FP32 (Độ chính xác gốc — RAM 1.9 GB)</option>
                </Select>
              </div>
              <div>
                <Label>Resource Profile (CPU/Nhiệt)</Label>
                <Select
                  value={ttsProfile}
                  onChange={(e) => {
                    const prof = e.target.value as 'eco' | 'balanced' | 'performance'
                    setTtsProfile(prof)
                    setTtsThreads(prof === 'eco' ? 2 : prof === 'performance' ? 8 : 4)
                    setTtsRamThresholdMb(prof === 'eco' ? 2560 : prof === 'performance' ? 1536 : 2048)
                  }}
                >
                  <option value="eco">Eco (2 threads — Tối ưu mát máy)</option>
                  <option value="balanced">Balanced (4 threads — Mặc định)</option>
                  <option value="performance">Performance (8 threads — Ưu tiên tốc độ)</option>
                </Select>
              </div>
              <div>
                <Label>Số CPU threads ONNX (1–16)</Label>
                <Input type="number" min={1} max={16} value={ttsThreads} onChange={(e) => setTtsThreads(Number(e.target.value))} />
              </div>
              <div>
                <Label>Ngưỡng RAM trống tạm dừng an toàn (MB)</Label>
                <Input type="number" min={512} max={8192} step={128} value={ttsRamThresholdMb} onChange={(e) => setTtsRamThresholdMb(Number(e.target.value))} />
              </div>
              <div>
                <Label>Giới hạn tự tăng tốc đọc khi khớp phụ đề (1.0x–1.5x)</Label>
                <Input type="number" min={1.0} max={1.5} step={0.05} value={ttsMaxAutoSpeed} onChange={(e) => setTtsMaxAutoSpeed(Number(e.target.value))} />
              </div>
              <div className="sm:col-span-2">
                <Label>Thư mục lưu cache model TTS (để trống = storage/tts_models/hf_cache)</Label>
                <Input placeholder="Mặc định: storage/tts_models/hf_cache" value={ttsModelsCacheDir} onChange={(e) => setTtsModelsCacheDir(e.target.value)} />
              </div>
              <div className="sm:col-span-2 flex items-center justify-between rounded-lg border border-[#232734] bg-[#0E1016] px-3 py-2.5">
                <span>Không chạy tổng hợp TTS đồng thời khi đang xuất Video FFmpeg nặng</span>
                <Switch checked={ttsPauseOnExport} onChange={setTtsPauseOnExport} />
              </div>
            </CardContent>
          </Card>

          <div className="flex flex-wrap items-center justify-end gap-3">
            <Button size="lg" onClick={handleSaveSettings} disabled={saveMut.isPending || resetMut.isPending}>
              {saveMut.isPending ? 'Đang lưu...' : 'Lưu cài đặt'}
            </Button>
          </div>
        </>
      )}
    </div>
  )
}
