import React, { useEffect, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ScanText, Sparkles } from 'lucide-react'
import { api, MediaFile, SubtitleSegment } from '../lib/api'
import { formatTimecode } from '../lib/utils'
import { OcrRoiSelector } from './OcrRoiSelector'
import { Badge, Button, ProgressBar } from './ui/primitives'

interface OcrAppSettings {
  ocr_mode?: string
  ocr_sample_interval_seconds?: number
  ocr_fps?: number
  ocr_roi_bottom_ratio?: number
}

interface OcrExtractionWorkbenchProps {
  projectId: string
  media: MediaFile
  appSettings?: OcrAppSettings
  onMediaUpdated: (media: MediaFile) => void
  onStartTranslation?: () => void
  isStartingJob?: boolean
}

export function OcrExtractionWorkbench({
  projectId,
  media,
  appSettings,
  onMediaUpdated,
  onStartTranslation,
  isStartingJob = false,
}: OcrExtractionWorkbenchProps) {
  const [ocrSegments, setOcrSegments] = useState<SubtitleSegment[]>([])
  const [ocrMode, setOcrMode] = useState<'fast' | 'balanced' | 'accurate'>('balanced')
  const [ocrRoiRatio, setOcrRoiRatio] = useState<number>(0.28)
  const [showOcrDebug, setShowOcrDebug] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  const previewVideoRef = useRef<HTMLVideoElement | null>(null)
  const ocrStatus = media.ocr_status || 'not_run'

  const { data: subData } = useQuery({
    queryKey: ['subtitles', projectId],
    queryFn: () => api.getProjectSubtitles(projectId),
  })
  const hasVietnameseSubtitles =
    Boolean(subData?.segments?.some((s) => Boolean(s.translated_text?.trim()))) ||
    ocrSegments.some((s) => Boolean(s.translated_text?.trim()))

  useEffect(() => {
    if (!appSettings) return
    if (appSettings.ocr_mode === 'fast' || appSettings.ocr_mode === 'balanced' || appSettings.ocr_mode === 'accurate') {
      setOcrMode(appSettings.ocr_mode)
    }
    if (typeof appSettings.ocr_roi_bottom_ratio === 'number') {
      setOcrRoiRatio(appSettings.ocr_roi_bottom_ratio)
    }
  }, [appSettings])

  // Load initial OCR status & extracted cues when project changes
  useEffect(() => {
    let active = true
    setOcrSegments([])
    setErrorMsg(null)
    api
      .getProjectOcrStatus(projectId)
      .then((res) => {
        if (!active) return
        if (res.media) onMediaUpdated(res.media)
        if (res.segments) setOcrSegments(res.segments)
      })
      .catch(() => {
        // ignore if project has no OCR state yet
      })
    return () => {
      active = false
    }
  }, [projectId])

  // Poll live OCR progress while extracting
  useEffect(() => {
    if (ocrStatus !== 'extracting') return
    let active = true
    const timer = window.setInterval(async () => {
      try {
        const res = await api.getProjectOcrStatus(projectId)
        if (!active) return
        onMediaUpdated(res.media)
        if (res.segments && res.segments.length > 0) {
          setOcrSegments(res.segments)
        }
      } catch {
        // ignore transient polling error
      }
    }, 1300)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [projectId, ocrStatus])

  const triggerOcrExtraction = async (forceRescan = false) => {
    setErrorMsg(null)
    const activeBoxes = media.ocr_roi_boxes || []
    const activeRoi = activeBoxes.length === 1 ? activeBoxes[0] : media.ocr_roi_box || null
    const sampleFps = ocrMode === 'fast' ? 1.0 : ocrMode === 'accurate' ? 4.0 : 2.0
    try {
      const res = await api.extractProjectOcr(projectId, {
        ocr_engine: 'auto',
        ocr_mode: ocrMode,
        sample_interval_seconds: Number((1 / sampleFps).toFixed(2)),
        sample_fps: sampleFps,
        roi_bottom_ratio: ocrRoiRatio,
        roi_box: activeBoxes.length > 0 ? activeRoi : null,
        roi_boxes: activeBoxes.length > 0 ? activeBoxes : null,
        auto_detect_region: activeBoxes.length === 0 && activeRoi === null,
        force_rescan: forceRescan,
      })
      onMediaUpdated(res.media)
      setOcrSegments(res.segments || [])
    } catch (err) {
      setErrorMsg((err as Error).message)
    }
  }

  return (
    <div className="space-y-3 rounded-xl border border-[#242B3D] bg-[#0B0D14] p-4 text-xs">
      {/* Header & streamlined controls */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <ScanText className="h-4 w-4 text-indigo-400" />
          <span className="text-sm font-semibold text-white">Vùng quét &amp; Trích xuất OCR</span>
          <Badge
            tone={
              ocrStatus === 'extracted'
                ? 'success'
                : ocrStatus === 'failed' || ocrStatus === 'low_confidence'
                  ? 'danger'
                  : ocrStatus === 'extracting' || ocrStatus === 'detected'
                    ? 'accent'
                    : 'neutral'
            }
          >
            {ocrStatus === 'not_run'
              ? 'Chưa quét'
              : ocrStatus === 'detected'
                ? 'Sẵn sàng quét'
                : ocrStatus === 'extracting'
                  ? `Đang quét ${Math.round(media.ocr_progress_percent || 0)}%`
                  : ocrStatus === 'paused'
                    ? 'Đã tạm dừng'
                    : ocrStatus === 'cancelled'
                      ? 'Đã hủy'
                      : ocrStatus === 'extracted'
                        ? `${media.ocr_segment_count || ocrSegments.length} câu`
                        : ocrStatus === 'low_confidence'
                          ? 'Độ tin cậy thấp'
                          : 'Thất bại'}
          </Badge>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={ocrMode}
            onChange={(e) => {
              const next = (e.target.value === 'fast' || e.target.value === 'accurate' ? e.target.value : 'balanced') as
                | 'fast'
                | 'balanced'
                | 'accurate'
              setOcrMode(next)
            }}
            className="h-8 rounded-md border border-[#232734] bg-[#12151E] px-2 text-xs text-slate-200"
            title="Tốc độ và mật độ lấy mẫu khung hình"
          >
            <option value="fast">Nhanh (1 FPS)</option>
            <option value="balanced">Cân bằng (2 FPS — Mặc định)</option>
            <option value="accurate">Kỹ (4 FPS — Chữ nhanh)</option>
          </select>

          <Button
            type="button"
            size="sm"
            variant="primary"
            disabled={ocrStatus === 'extracting'}
            onClick={() => triggerOcrExtraction(true)}
          >
            <ScanText className="h-3.5 w-3.5" />
            {ocrStatus === 'extracting'
              ? 'Đang trích xuất...'
              : ocrStatus === 'extracted' || ocrStatus === 'failed' || ocrStatus === 'low_confidence' || ocrStatus === 'paused' || ocrStatus === 'cancelled'
                ? 'Quét lại OCR'
                : 'Bắt đầu quét OCR'}
          </Button>

          {ocrStatus === 'paused' && (
            <>
              <Button
                type="button"
                size="sm"
                variant="primary"
                onClick={async () => {
                  const res = await api.resumeProjectOcr(projectId)
                  onMediaUpdated(res.media)
                }}
              >
                Tiếp tục
              </Button>
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={async () => {
                  const res = await api.cancelProjectOcr(projectId)
                  onMediaUpdated(res.media)
                }}
              >
                Hủy
              </Button>
            </>
          )}

          {ocrStatus === 'extracting' && (
            <>
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={async () => {
                  const res = await api.pauseProjectOcr(projectId)
                  onMediaUpdated(res.media)
                }}
              >
                Tạm dừng
              </Button>
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={async () => {
                  const res = await api.cancelProjectOcr(projectId)
                  onMediaUpdated(res.media)
                }}
              >
                Hủy
              </Button>
            </>
          )}

          {media.ocr_debug_report && (
            <button
              type="button"
              onClick={() => setShowOcrDebug((v) => !v)}
              className="text-[11px] text-[#7BA0FF] hover:underline"
            >
              {showOcrDebug ? 'Ẩn chi tiết' : 'Chi tiết'}
            </button>
          )}
        </div>
      </div>

      {ocrStatus === 'extracting' && (
        <div className="space-y-1.5">
          <ProgressBar value={media.ocr_progress_percent || 0} />
          {media.ocr_status_message && (
            <div className="text-[11px] text-indigo-300">{media.ocr_status_message}</div>
          )}
        </div>
      )}

      {errorMsg && (
        <div className="rounded border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-[11px] text-rose-200">
          {errorMsg}
        </div>
      )}

      {showOcrDebug && media.ocr_debug_report && (
        <div className="space-y-2 rounded-md border border-[#2B3347] bg-[#11141E] p-3 text-[11px]">
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <div>Frames quét: <strong className="text-white">{media.ocr_debug_report.frames_sampled ?? 0}</strong></div>
            <div>OCR thực tế: <strong className="text-white">{media.ocr_debug_report.frames_ocr_executed ?? 0}</strong></div>
            <div>Hợp lệ / lọc: <strong className="text-emerald-300">{media.ocr_debug_report.valid_detections ?? 0}</strong> / <strong className="text-amber-300">{media.ocr_debug_report.filtered_out ?? 0}</strong></div>
            <div>Độ phủ: <strong className="text-white">{Math.round((media.ocr_debug_report.coverage_ratio || 0) * 100)}% ({media.ocr_debug_report.elapsed_seconds ?? 0}s)</strong></div>
          </div>
          {media.ocr_debug_report.failure_reason && (
            <div className="text-rose-300">
              Lỗi: <strong>{media.ocr_debug_report.first_failing_stage}</strong> — {media.ocr_debug_report.failure_reason}
            </div>
          )}
        </div>
      )}

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-5">
        <div className="lg:col-span-3">
          <OcrRoiSelector
            projectId={projectId}
            media={media}
            videoRef={previewVideoRef}
            ocrMode={ocrMode}
            defaultBottomRatio={ocrRoiRatio}
            onMediaUpdated={onMediaUpdated}
            compact
          />
        </div>

        {ocrSegments.length > 0 ? (
          <div className="max-h-72 divide-y divide-[#1D2230] overflow-y-auto rounded-lg border border-[#222837] bg-[#0F121A] lg:col-span-2">
            {ocrSegments.slice(0, 120).map((seg) => (
              <button
                key={seg.id}
                type="button"
                onClick={() => {
                  if (previewVideoRef.current) {
                    previewVideoRef.current.currentTime = seg.start_seconds
                  }
                }}
                className="flex w-full items-start justify-between gap-2 px-2.5 py-1.5 text-left text-[11px] hover:bg-[#191F2E]"
              >
                <div className="min-w-0">
                  <span className="mr-1.5 font-mono text-[10px] text-[#7BA0FF]">
                    #{seg.segment_index} [{formatTimecode(seg.start_seconds)}]
                  </span>
                  <span className="whitespace-pre-line text-slate-100">{seg.original_text}</span>
                </div>
                {typeof seg.confidence === 'number' && (
                  <span className="shrink-0 text-[10px] text-slate-400">
                    {Math.round(seg.confidence * 100)}%
                  </span>
                )}
              </button>
            ))}
            {ocrSegments.length > 120 && (
              <div className="px-2.5 py-1.5 text-[10px] text-slate-400">
                Đang hiển thị 120/{ocrSegments.length} câu đầu tiên. Toàn bộ câu sẽ đưa vào bước dịch.
              </div>
            )}
          </div>
        ) : (
          <div className="flex items-center justify-center rounded-lg border border-dashed border-[#222837] bg-[#0F121A] p-4 text-center text-[11px] text-slate-400 lg:col-span-2">
            Kéo trực tiếp trên khung hình video bên trái để thêm vùng OCR (hoặc giữ Tự động), rồi bấm &ldquo;Bắt đầu quét OCR&rdquo;.
          </div>
        )}
      </div>

      {onStartTranslation && !hasVietnameseSubtitles && (ocrSegments.length > 0 || ocrStatus === 'extracted') && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs">
          <span className="text-emerald-200">
            Đã trích xuất {ocrSegments.length} câu phụ đề OCR — sẵn sàng dịch sang tiếng Việt.
          </span>
          <Button type="button" size="sm" disabled={isStartingJob} onClick={onStartTranslation}>
            <Sparkles className="h-3.5 w-3.5" />
            {isStartingJob ? 'Đang khởi tạo...' : 'Tiếp tục dịch tiếng Việt'}
          </Button>
        </div>
      )}
    </div>
  )
}
