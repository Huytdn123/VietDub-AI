import React, { useEffect, useRef, useState } from 'react'
import { Maximize2, Pause, Play, Plus, RotateCcw, Trash2 } from 'lucide-react'
import { api, MediaFile } from '../lib/api'
import { formatTimecode } from '../lib/utils'

export interface OcrRoiBox {
  x: number
  y: number
  w: number
  h: number
}

interface OcrRoiSelectorProps {
  projectId: string
  media: MediaFile
  videoRef?: React.RefObject<HTMLVideoElement | null>
  ocrMode?: 'fast' | 'balanced' | 'accurate'
  defaultBottomRatio?: number
  onMediaUpdated?: (media: MediaFile) => void
  onRoisChanged?: (boxes: OcrRoiBox[]) => void
  compact?: boolean
}

function normalizeBox(b: OcrRoiBox): OcrRoiBox {
  const x = Math.max(0, Math.min(0.95, Number(b.x.toFixed(3))))
  const y = Math.max(0, Math.min(0.95, Number(b.y.toFixed(3))))
  const w = Math.max(0.05, Math.min(1 - x, Number(b.w.toFixed(3))))
  const h = Math.max(0.05, Math.min(1 - y, Number(b.h.toFixed(3))))
  return { x, y, w, h }
}

function boxBandLabel(b: OcrRoiBox): string {
  const cy = b.y + b.h / 2
  const pos = cy < 0.36 ? 'Trên' : cy < 0.64 ? 'Giữa' : 'Dưới'
  return `${pos} ${Math.round(b.y * 100)}–${Math.round((b.y + b.h) * 100)}%`
}

export function OcrRoiSelector({
  projectId,
  media,
  videoRef,
  ocrMode = 'balanced',
  defaultBottomRatio = 0.28,
  onMediaUpdated,
  onRoisChanged,
  compact = false,
}: OcrRoiSelectorProps) {
  const internalVideoRef = useRef<HTMLVideoElement | null>(null)
  const vidRef = videoRef || internalVideoRef
  const overlayRef = useRef<HTMLDivElement | null>(null)

  const [roiBoxes, setRoiBoxes] = useState<OcrRoiBox[]>([])
  const [dragOrigin, setDragOrigin] = useState<{ x: number; y: number } | null>(null)
  const [draftBox, setDraftBox] = useState<OcrRoiBox | null>(null)
  const [isSaving, setIsSaving] = useState(false)
  const [saveFeedback, setSaveFeedback] = useState<string | null>(null)

  // Custom scrubber state
  const [isPlaying, setIsPlaying] = useState(false)
  const [currentTime, setCurrentTime] = useState(0)
  const [duration, setDuration] = useState(media.duration_seconds || 0)

  // Hydrate ROIs when project/media updates from backend
  useEffect(() => {
    const incoming =
      media.ocr_roi_boxes && media.ocr_roi_boxes.length > 0
        ? media.ocr_roi_boxes
        : []
    const parsed = incoming
      .filter((b) => typeof b?.x === 'number' && typeof b?.y === 'number' && typeof b?.w === 'number' && typeof b?.h === 'number')
      .map((b) => normalizeBox(b as OcrRoiBox))
    setRoiBoxes(parsed)
  }, [projectId, JSON.stringify(media.ocr_roi_boxes || [])])

  const persistRois = async (nextBoxes: OcrRoiBox[], feedbackText?: string) => {
    setRoiBoxes(nextBoxes)
    onRoisChanged?.(nextBoxes)
    setIsSaving(true)
    setSaveFeedback(null)
    try {
      const res = await api.saveProjectOcrRoi(projectId, {
        roi_box: nextBoxes[0] ?? null,
        roi_boxes: nextBoxes,
        ocr_mode: ocrMode,
      })
      if (res?.media) {
        onMediaUpdated?.(res.media)
      }
      if (feedbackText) setSaveFeedback(feedbackText)
    } catch {
      // keep local state even if transient error
    } finally {
      setIsSaving(false)
    }
  }

  const removeBoxAt = (index: number) => {
    const next = roiBoxes.filter((_, i) => i !== index)
    void persistRois(next, next.length > 0 ? `Còn ${next.length} vùng quét OCR` : 'Đã chuyển về Tự động nhận diện')
  }

  const togglePlay = () => {
    const el = vidRef.current
    if (!el) return
    if (el.paused) {
      void el.play()
    } else {
      el.pause()
    }
  }

  const getRelCoords = (clientX: number, clientY: number) => {
    const rect = overlayRef.current?.getBoundingClientRect()
    if (!rect || rect.width <= 0 || rect.height <= 0) return { x: 0, y: 0 }
    return {
      x: Math.max(0, Math.min(1, (clientX - rect.left) / rect.width)),
      y: Math.max(0, Math.min(1, (clientY - rect.top) / rect.height)),
    }
  }

  const fallbackBottomBox: OcrRoiBox = {
    x: 0.0,
    y: Math.max(0, Number((1 - defaultBottomRatio).toFixed(3))),
    w: 1.0,
    h: Math.min(1, Number(defaultBottomRatio.toFixed(3))),
  }

  return (
    <div className="space-y-2.5">
      {/* Video frame stage: overlay tightly hugs exact rendered video aspect ratio */}
      <div className="overflow-hidden rounded-lg border border-[#242B3D] bg-black">
        <div className="flex justify-center bg-black">
          <div className="relative inline-block select-none">
            <video
              ref={vidRef}
              src={`/api/projects/${projectId}/video`}
              preload="metadata"
              playsInline
              onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || media.duration_seconds || 0)}
              onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
              onPlay={() => setIsPlaying(true)}
              onPause={() => setIsPlaying(false)}
              className={`block w-auto max-w-full ${compact ? 'max-h-56' : 'max-h-72'}`}
            />

            {/* Direct drag-to-add OCR region overlay */}
            <div
              ref={overlayRef}
              title="Kéo chuột trực tiếp trên video để khoanh thêm vùng chữ OCR • Bấm đơn để Phát/Tạm dừng"
              className="absolute inset-0 cursor-crosshair"
              onMouseDown={(e) => {
                if ((e.target as HTMLElement).closest('button')) return
                const pt = getRelCoords(e.clientX, e.clientY)
                setDragOrigin(pt)
                setDraftBox({ x: pt.x, y: pt.y, w: 0.005, h: 0.005 })
              }}
              onMouseMove={(e) => {
                if (!dragOrigin) return
                const pt = getRelCoords(e.clientX, e.clientY)
                const x = Math.min(dragOrigin.x, pt.x)
                const y = Math.min(dragOrigin.y, pt.y)
                const w = Math.abs(pt.x - dragOrigin.x)
                const h = Math.abs(pt.y - dragOrigin.y)
                setDraftBox({ x, y, w, h })
              }}
              onMouseUp={() => {
                if (!dragOrigin || !draftBox) {
                  setDragOrigin(null)
                  setDraftBox(null)
                  return
                }
                const wasClick = draftBox.w < 0.03 && draftBox.h < 0.03
                if (wasClick) {
                  togglePlay()
                } else {
                  const committed = normalizeBox({
                    x: draftBox.x,
                    y: draftBox.y,
                    w: Math.max(0.05, draftBox.w),
                    h: Math.max(0.05, draftBox.h),
                  })
                  const next = [...roiBoxes.slice(-3), committed]
                  void persistRois(next, `Đã thêm vùng #${next.length}`)
                }
                setDragOrigin(null)
                setDraftBox(null)
              }}
              onMouseLeave={() => {
                if (dragOrigin && draftBox && draftBox.w >= 0.04 && draftBox.h >= 0.04) {
                  const committed = normalizeBox(draftBox)
                  const next = [...roiBoxes.slice(-3), committed]
                  void persistRois(next, `Đã thêm vùng #${next.length}`)
                }
                setDragOrigin(null)
                setDraftBox(null)
              }}
            >
              {/* Active custom / detected ROIs */}
              {roiBoxes.map((rb, idx) => (
                <div
                  key={`${idx}-${rb.x}-${rb.y}`}
                  className="pointer-events-none absolute border-2 border-emerald-400 bg-emerald-400/15 shadow-[0_0_0_1px_rgba(0,0,0,0.4)]"
                  style={{
                    left: `${rb.x * 100}%`,
                    top: `${rb.y * 100}%`,
                    width: `${rb.w * 100}%`,
                    height: `${rb.h * 100}%`,
                  }}
                >
                  <span className="inline-block rounded-br bg-emerald-500 px-1.5 py-0.5 text-[10px] font-bold text-black">
                    Vùng #{idx + 1}
                  </span>
                  <button
                    type="button"
                    title={`Xóa vùng #${idx + 1}`}
                    onClick={(ev) => {
                      ev.stopPropagation()
                      removeBoxAt(idx)
                    }}
                    className="pointer-events-auto absolute -right-2 -top-2 flex h-5 w-5 items-center justify-center rounded-full border border-white/30 bg-rose-600 text-[11px] font-bold text-white shadow hover:bg-rose-500"
                  >
                    ×
                  </button>
                </div>
              ))}

              {/* Dashed auto/bottom hint when no explicit custom boxes exist */}
              {roiBoxes.length === 0 && !draftBox && (
                <div
                  className="pointer-events-none absolute border-2 border-dashed border-indigo-400/80 bg-indigo-500/10"
                  style={{
                    left: `${fallbackBottomBox.x * 100}%`,
                    top: `${fallbackBottomBox.y * 100}%`,
                    width: `${fallbackBottomBox.w * 100}%`,
                    height: `${fallbackBottomBox.h * 100}%`,
                  }}
                >
                  <span className="inline-block rounded-br bg-indigo-500/90 px-1.5 py-0.5 text-[10px] font-semibold text-white">
                    Mặc định (Tự động / Đáy {Math.round(defaultBottomRatio * 100)}%)
                  </span>
                </div>
              )}

              {/* Live drag preview */}
              {draftBox && (draftBox.w >= 0.02 || draftBox.h >= 0.02) && (
                <div
                  className="pointer-events-none absolute border-2 border-amber-400 bg-amber-400/20"
                  style={{
                    left: `${draftBox.x * 100}%`,
                    top: `${draftBox.y * 100}%`,
                    width: `${draftBox.w * 100}%`,
                    height: `${draftBox.h * 100}%`,
                  }}
                />
              )}
            </div>
          </div>
        </div>

        {/* Clean transport & scrub bar outside frame so dragging never collides with seek */}
        <div className="flex items-center gap-2.5 border-t border-[#1E2332] bg-[#0B0D13] px-3 py-1.5 text-[11px] text-slate-300">
          <button
            type="button"
            onClick={togglePlay}
            className="flex h-6 w-6 shrink-0 items-center justify-center rounded bg-[#181D2B] text-white hover:bg-[#252D42]"
            title={isPlaying ? 'Tạm dừng' : 'Phát'}
          >
            {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
          </button>
          <span className="shrink-0 font-mono text-[10px] text-slate-400">
            {formatTimecode(currentTime)} / {formatTimecode(duration)}
          </span>
          <input
            type="range"
            min={0}
            max={Math.max(0.1, duration)}
            step={0.1}
            value={Math.min(currentTime, Math.max(0.1, duration))}
            onChange={(e) => {
              const t = Number(e.target.value)
              setCurrentTime(t)
              if (vidRef.current) vidRef.current.currentTime = t
            }}
            className="h-1.5 w-full cursor-pointer accent-[#315EFB]"
          />
        </div>
      </div>

      {/* Concise current regions + quick presets bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#1E2434] bg-[#0E111A] px-2.5 py-2 text-[11px]">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-slate-400">Vùng quét hiện tại:</span>
          {roiBoxes.length === 0 ? (
            <span className="inline-flex items-center gap-1 rounded-md border border-indigo-500/40 bg-indigo-500/15 px-2 py-0.5 text-indigo-200">
              Tự động nhận diện (hoặc kéo trên video để thêm)
            </span>
          ) : (
            roiBoxes.map((b, idx) => (
              <span
                key={idx}
                className="inline-flex items-center gap-1 rounded-md border border-emerald-500/45 bg-emerald-500/15 px-2 py-0.5 text-emerald-200"
              >
                <strong className="text-emerald-300">#{idx + 1}</strong>
                <span>{boxBandLabel(b)}</span>
                <button
                  type="button"
                  onClick={() => removeBoxAt(idx)}
                  title={`Xóa vùng #${idx + 1}`}
                  className="ml-0.5 rounded px-1 text-rose-300 hover:bg-rose-500/30 hover:text-white"
                >
                  ×
                </button>
              </span>
            ))
          )}
          <span className="inline-flex items-center gap-1 text-[10px] text-slate-500">
            <Plus className="h-3 w-3" /> Kéo trực tiếp trên video để thêm vùng (tối đa 4)
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() =>
              void persistRois([{ x: 0.02, y: 0.16, w: 0.96, h: 0.80 }], 'Đã chọn quét chữ Giữa + Đáy')
            }
            className="inline-flex items-center gap-1 rounded border border-[#2B3347] bg-[#141926] px-2 py-0.5 text-slate-200 hover:border-[#315EFB] hover:text-white"
          >
            <Maximize2 className="h-3 w-3" /> Giữa + Đáy
          </button>
          <button
            type="button"
            onClick={() =>
              void persistRois([{ x: 0.02, y: 0.70, w: 0.96, h: 0.28 }], 'Đã chọn vùng Đáy video')
            }
            className="rounded border border-[#2B3347] bg-[#141926] px-2 py-0.5 text-slate-200 hover:border-[#315EFB] hover:text-white"
          >
            Đáy video
          </button>
          {roiBoxes.length > 0 && (
            <button
              type="button"
              onClick={() => void persistRois([], 'Đã xóa — dùng Tự động nhận diện')}
              className="inline-flex items-center gap-1 rounded border border-rose-500/40 bg-rose-500/10 px-2 py-0.5 text-rose-200 hover:bg-rose-500/20"
            >
              {roiBoxes.length === 1 ? <RotateCcw className="h-3 w-3" /> : <Trash2 className="h-3 w-3" />}
              Xóa vùng
            </button>
          )}
          {isSaving && <span className="text-[10px] text-indigo-300">Đang lưu...</span>}
          {!isSaving && saveFeedback && <span className="text-[10px] text-emerald-300">{saveFeedback}</span>}
        </div>
      </div>
    </div>
  )
}
