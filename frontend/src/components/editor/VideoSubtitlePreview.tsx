import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Eye, EyeOff, Film, Maximize, Minimize, Pause, Play, Volume2, VolumeX } from 'lucide-react'
import { SubtitleSegment } from '../../lib/api'
import { buildNeighborOcrFallbackMap, computeAdaptiveMaskLayout, sanitizeOcrBboxForCue } from '../../lib/adaptiveMask'
import {
  DisplayContentMode,
  fromAssStyleConfig,
  getFontCssStack,
  hexToRgba,
  SubtitleStyleConfig,
} from '../../lib/subtitleStyle'

function formatMiniTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec))
  const m = Math.floor(s / 60)
  const r = s % 60
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`
}

interface Props {
  videoRef: React.RefObject<HTMLVideoElement | null>
  videoUrl?: string | null
  segments: SubtitleSegment[]
  selectedSegment?: SubtitleSegment | null
  currentTime: number
  onTimeUpdate: (time: number) => void
  onDurationChange?: (duration: number) => void
  onPlayStateChange?: (playing: boolean) => void
  displayMode: DisplayContentMode
  styleConfig: SubtitleStyleConfig
  replayUntilSeconds?: number | null
  onReplayWindowFinished?: () => void
  maxHeightClass?: string
  showVideoControls?: boolean
  positionEditMode?: boolean
  onPositionChange?: (posX: number, posY: number, seg?: SubtitleSegment) => void
  fallbackOcrBbox?: { x: number; y: number; w: number; h: number } | null
  muted?: boolean
  onToggleMute?: () => void
}

export const VideoSubtitlePreview: React.FC<Props> = ({
  videoRef,
  videoUrl,
  segments,
  selectedSegment,
  currentTime,
  onTimeUpdate,
  onDurationChange,
  onPlayStateChange,
  displayMode,
  styleConfig,
  replayUntilSeconds,
  onReplayWindowFinished,
  maxHeightClass = 'max-h-[440px]',
  showVideoControls = true,
  positionEditMode = false,
  onPositionChange,
  fallbackOcrBbox = null,
  muted,
  onToggleMute,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const stageRef = useRef<HTMLDivElement | null>(null)
  const [boxSize, setBoxSize] = useState({ width: 640, height: 360 })
  const [videoMeta, setVideoMeta] = useState({ width: 0, height: 0 })
  const [durationSec, setDurationSec] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)
  const [isMuted, setIsMuted] = useState(false)
  const [isFullscreen, setIsFullscreen] = useState(false)
  const [compareHideMask, setCompareHideMask] = useState(false)
  const [renderTime, setRenderTime] = useState(currentTime)
  const lastParentNotifyRef = useRef(0)
  const onTimeUpdateRef = useRef(onTimeUpdate)
  onTimeUpdateRef.current = onTimeUpdate

  useEffect(() => {
    if (!isPlaying) {
      setRenderTime(currentTime)
    } else if (Math.abs(currentTime - renderTime) > 0.45) {
      setRenderTime(currentTime)
    }
  }, [currentTime, isPlaying])

  const [dragState, setDragState] = useState<{ key: string; x: number; y: number } | null>(null)
  const dragOffsetRef = useRef<{ dx: number; dy: number }>({ dx: 0, dy: 0 })

  useEffect(() => {
    const el = stageRef.current
    const fsEl = containerRef.current
    if (!el) return
    const update = () => {
      const rect = el.getBoundingClientRect()
      if (rect.width > 0 && rect.height > 0) {
        setBoxSize({ width: rect.width, height: rect.height })
      }
    }
    update()
    const observer = new ResizeObserver(update)
    observer.observe(el)
    const onFsChange = () => {
      setIsFullscreen(Boolean(fsEl && document.fullscreenElement === fsEl))
      requestAnimationFrame(update)
    }
    document.addEventListener('fullscreenchange', onFsChange)
    return () => {
      observer.disconnect()
      document.removeEventListener('fullscreenchange', onFsChange)
    }
  }, [videoUrl])

  // Smooth 60fps local overlay sync while throttling parent editor updates to ~5fps
  useEffect(() => {
    let rafId = 0
    const tick = () => {
      const vid = videoRef.current
      if (vid && !vid.paused && !vid.ended) {
        const t = vid.currentTime
        setRenderTime(t)
        const now = performance.now()
        if (now - lastParentNotifyRef.current >= 180) {
          lastParentNotifyRef.current = now
          onTimeUpdateRef.current(t)
        }
        if (replayUntilSeconds != null && t >= replayUntilSeconds) {
          vid.pause()
          setRenderTime(t)
          onTimeUpdateRef.current(t)
          onReplayWindowFinished?.()
          return
        }
        rafId = requestAnimationFrame(tick)
      }
    }
    const vid = videoRef.current
    const onPlay = () => {
      setIsPlaying(true)
      onPlayStateChange?.(true)
      cancelAnimationFrame(rafId)
      rafId = requestAnimationFrame(tick)
    }
    const onPause = () => {
      setIsPlaying(false)
      onPlayStateChange?.(false)
      cancelAnimationFrame(rafId)
      if (vid) {
        setRenderTime(vid.currentTime)
        onTimeUpdateRef.current(vid.currentTime)
      }
    }
    if (vid) {
      vid.addEventListener('play', onPlay)
      vid.addEventListener('pause', onPause)
      if (!vid.paused) rafId = requestAnimationFrame(tick)
    }
    return () => {
      cancelAnimationFrame(rafId)
      if (vid) {
        vid.removeEventListener('play', onPlay)
        vid.removeEventListener('pause', onPause)
      }
    }
  }, [videoRef, replayUntilSeconds, onPlayStateChange, onReplayWindowFinished])

  const neighborBboxMap = useMemo(() => buildNeighborOcrFallbackMap(segments), [segments])

  // Support simultaneous independent subtitle regions at playhead
  const activeCues = useMemo(() => {
    if (displayMode === 'off') return []
    const hits = segments.filter(
      (s) => renderTime >= s.start_seconds - 0.025 && renderTime <= s.end_seconds
    )
    if (hits.length > 0) return hits
    if (selectedSegment && Math.abs(renderTime - selectedSegment.start_seconds) <= 0.06) {
      return [selectedSegment]
    }
    if (positionEditMode) {
      return [
        {
          id: '__pos_preview__',
          original_text: 'Sample subtitle position',
          translated_text: 'Kéo thả để căn chỉnh vị trí phụ đề ngay trên video',
          region_id: 'bottom',
        } as SubtitleSegment,
      ]
    }
    return []
  }, [segments, selectedSegment, renderTime, displayMode, positionEditMode])

  const contentRect = useMemo(() => {
    const cw = Math.max(1, boxSize.width)
    const ch = Math.max(1, boxSize.height)
    const vw = videoMeta.width
    const vh = videoMeta.height
    if (vw > 0 && vh > 0) {
      const scale = Math.min(cw / vw, ch / vh)
      const rw = vw * scale
      const rh = vh * scale
      return { x: (cw - rw) / 2, y: (ch - rh) / 2, w: rw, h: rh }
    }
    return { x: 0, y: 0, w: cw, h: ch }
  }, [boxSize.width, boxSize.height, videoMeta.width, videoMeta.height])

  const buildTextShadow = (st: SubtitleStyleConfig, scaleFactor: number) => {
    const shadows: string[] = []
    const ow = Math.max(0, st.outlineWidth * scaleFactor * 0.85)
    const oc = st.outlineColorHex
    if (ow > 0.15) {
      shadows.push(
        `${ow.toFixed(1)}px 0 0 ${oc}`,
        `-${ow.toFixed(1)}px 0 0 ${oc}`,
        `0 ${ow.toFixed(1)}px 0 ${oc}`,
        `0 -${ow.toFixed(1)}px 0 ${oc}`,
        `${(ow * 0.7).toFixed(1)}px ${(ow * 0.7).toFixed(1)}px 0 ${oc}`,
        `-${(ow * 0.7).toFixed(1)}px ${(ow * 0.7).toFixed(1)}px 0 ${oc}`,
        `${(ow * 0.7).toFixed(1)}px -${(ow * 0.7).toFixed(1)}px 0 ${oc}`,
        `-${(ow * 0.7).toFixed(1)}px -${(ow * 0.7).toFixed(1)}px 0 ${oc}`
      )
    }
    const sh = Math.max(0, st.shadowDepth * scaleFactor * 0.9)
    if (sh > 0.1) {
      shadows.push(`${sh.toFixed(1)}px ${sh.toFixed(1)}px ${Math.max(1, sh).toFixed(1)}px rgba(0,0,0,0.85)`)
    }
    return shadows.length > 0 ? shadows.join(', ') : undefined
  }

  const toggleFullscreen = async () => {
    const el = containerRef.current
    if (!el) return
    try {
      if (document.fullscreenElement === el) {
        await document.exitFullscreen()
      } else {
        await el.requestFullscreen()
      }
    } catch {
      // ignore if fullscreen denied
    }
  }

  const scaleFactor = Math.max(0.15, contentRect.h / 480)
  // Control bar sits cleanly below the video canvas, so bottom subtitles & Adaptive Mask cover exact hardsub coordinates
  const bottomControlsSafePx = 0

  const togglePlayPause = () => {
    const vid = videoRef.current
    if (!vid) return
    if (vid.paused) vid.play().catch(() => {})
    else vid.pause()
  }

  const effectiveMuted = muted !== undefined ? muted : isMuted

  const toggleMute = () => {
    if (onToggleMute) {
      onToggleMute()
      return
    }
    const vid = videoRef.current
    if (!vid) return
    vid.muted = !vid.muted
    setIsMuted(vid.muted)
  }

  return (
    <div
      ref={containerRef}
      className={`flex w-full shrink-0 flex-col overflow-hidden rounded-xl border border-[#232734] bg-black ${
        isFullscreen ? 'h-screen w-screen rounded-none border-0' : ''
      }`}
    >
      {videoUrl ? (
        <>
          <div
            ref={stageRef}
            className={`relative flex w-full flex-1 items-center justify-center overflow-hidden bg-black ${
              isFullscreen ? 'min-h-0' : 'min-h-[240px]'
            }`}
          >
            <video
              ref={videoRef}
              src={videoUrl}
              preload="metadata"
              onClick={togglePlayPause}
              className={`${isFullscreen ? 'h-full w-full max-h-none' : maxHeightClass} w-full cursor-pointer object-contain`}
              controls={false}
              onTimeUpdate={(e) => {
                const t = e.currentTarget.currentTime
                setRenderTime(t)
                const now = performance.now()
                if (e.currentTarget.paused || now - lastParentNotifyRef.current >= 180) {
                  lastParentNotifyRef.current = now
                  onTimeUpdateRef.current(t)
                }
                if (replayUntilSeconds != null && t >= replayUntilSeconds && !e.currentTarget.paused) {
                  e.currentTarget.pause()
                  onTimeUpdateRef.current(t)
                  onReplayWindowFinished?.()
                }
              }}
              onSeeked={(e) => {
                const t = e.currentTarget.currentTime
                setRenderTime(t)
                onTimeUpdateRef.current(t)
              }}
              onSeeking={(e) => {
                const t = e.currentTarget.currentTime
                setRenderTime(t)
                onTimeUpdateRef.current(t)
              }}
              onLoadedMetadata={(e) => {
                if (Number.isFinite(e.currentTarget.duration)) {
                  setDurationSec(e.currentTarget.duration)
                  onDurationChange?.(e.currentTarget.duration)
                }
                if (muted === undefined) setIsMuted(e.currentTarget.muted)
                if (e.currentTarget.videoWidth > 0 && e.currentTarget.videoHeight > 0) {
                  setVideoMeta({
                    width: e.currentTarget.videoWidth,
                    height: e.currentTarget.videoHeight,
                  })
                }
              }}
              onVolumeChange={(e) => {
                if (muted === undefined) setIsMuted(e.currentTarget.muted)
              }}
            />

            {!showVideoControls && (
              <div className="pointer-events-auto absolute right-2.5 bottom-2.5 z-30 flex items-center gap-1.5">
                {styleConfig.maskEnabled && (
                  <button
                    type="button"
                    onClick={() => setCompareHideMask((v) => !v)}
                    className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium backdrop-blur transition-colors ${
                      compareHideMask
                        ? 'border-amber-400/70 bg-amber-500/25 text-amber-100'
                        : 'border-white/20 bg-black/60 text-slate-200 hover:bg-black/80'
                    }`}
                  >
                    {compareHideMask ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
                    {compareHideMask ? 'Hiện Mask' : 'So sánh gốc'}
                  </button>
                )}
                <button
                  type="button"
                  onClick={toggleFullscreen}
                  className="inline-flex items-center gap-1 rounded-md border border-white/20 bg-black/65 px-2 py-1 text-[11px] font-medium text-white backdrop-blur hover:bg-black/85"
                >
                  {isFullscreen ? <Minimize className="h-3.5 w-3.5" /> : <Maximize className="h-3.5 w-3.5" />}
                  {isFullscreen ? 'Thoát' : 'Toàn màn hình'}
                </button>
              </div>
            )}

            {positionEditMode && dragState && (
              <div
                className="pointer-events-none absolute top-0 bottom-0 z-10 border-l border-dashed border-amber-400/70"
                style={{ left: `${contentRect.x + contentRect.w * 0.5}px` }}
              />
            )}

          {activeCues.map((cue) => {
            const effStyle: SubtitleStyleConfig = cue.style_override
              ? fromAssStyleConfig(cue.style_override, styleConfig)
              : styleConfig

            const orig = (cue.original_text || '').trim()
            const trans = (cue.translated_text || '').trim()

            let primaryText = ''
            let secondaryText = ''
            let primaryIsSec = false
            if (displayMode === 'original') {
              primaryText = orig
            } else if (displayMode === 'vietnamese') {
              primaryText = trans || orig
            } else if (displayMode === 'bilingual') {
              if (effStyle.bilingualOrder === 'original_first') {
                primaryText = orig || trans
                secondaryText = trans && trans !== orig ? trans : ''
                primaryIsSec = Boolean(orig)
              } else {
                primaryText = trans || orig
                secondaryText = orig && orig !== primaryText ? orig : ''
                primaryIsSec = false
              }
            }
            if (!primaryText) return null

            // Guard against low-confidence or invalid OCR boxes unless user explicitly overrode mask on this cue
            const explicitOverrideMask = Boolean(cue.style_override && cue.style_override.mask_enabled === true)
            const lowConfidenceOcr =
              (cue.confidence != null && cue.confidence < 0.55 && !explicitOverrideMask) ||
              (cue.bbox != null && (cue.bbox.w < 0.02 || cue.bbox.h < 0.01) && !explicitOverrideMask)

            const maskActive = effStyle.maskEnabled && !compareHideMask && !lowConfidenceOcr
            const activeDragX = dragState?.key === cue.id ? dragState.x : effStyle.posX
            const activeDragY = dragState?.key === cue.id ? dragState.y : effStyle.posY

            const calcStyle: SubtitleStyleConfig = {
              ...effStyle,
              maskEnabled: maskActive,
              posX: activeDragX ?? null,
              posY: activeDragY ?? null,
            }

            const layout = computeAdaptiveMaskLayout({
              primaryText,
              secondaryText,
              style: calcStyle,
              canvasW: contentRect.w,
              canvasH: contentRect.h,
              ocrBbox: sanitizeOcrBboxForCue(
                cue.bbox,
                orig || trans || primaryText,
                neighborBboxMap.get(cue.id) ?? fallbackOcrBbox ?? null
              ),
              bottomControlsPx: bottomControlsSafePx,
            })

            const fontFamily = getFontCssStack(effStyle.fontName)
            const textShadowCss = buildTextShadow(effStyle, scaleFactor)
            const justifyClass =
              layout.horizontalAlign === 'left'
                ? 'items-start text-left'
                : layout.horizontalAlign === 'right'
                  ? 'items-end text-right'
                  : 'items-center text-center'

            const showUnifiedBox = maskActive || (effStyle.backgroundEnabled && (!effStyle.bilingualSeparateBg || layout.secondaryLines.length === 0))
            const showPerLineBox = !maskActive && effStyle.backgroundEnabled && effStyle.bilingualSeparateBg && layout.secondaryLines.length > 0

            const effMaxWidthPct = maskActive ? effStyle.maskMaxWidthPct : effStyle.maxWidthPercent
            const maxBoxCssW = Math.max(
              layout.maxBoxWidthPx,
              Math.round(contentRect.w * (Math.max(35, Math.min(100, effMaxWidthPct)) / 100))
            )

            const boxCenterX = contentRect.x + layout.boxX + layout.boxW / 2
            const boxRightX = contentRect.x + layout.boxX + layout.boxW
            const safeTop = Math.min(
              contentRect.y + layout.boxY,
              contentRect.y + Math.max(0, contentRect.h - layout.boxH - 2)
            )

            // For non-mask modes, anchor edge directly in CSS (bottom/middle/top) so 1-line & 2-line wraps stay pinned at the exact same bottom line
            const scaleY = Math.max(0.15, contentRect.h / 480)
            const safeMarginX = Math.max(4, effStyle.marginH * scaleY)
            const safeMarginV = Math.max(2, effStyle.marginV * scaleY, bottomControlsSafePx)
            const hasManualNonMaskPos = !maskActive && activeDragX != null && activeDragY != null
            const nonMaskAnchorX = hasManualNonMaskPos
              ? contentRect.x + Math.max(0.05, Math.min(0.95, activeDragX!)) * contentRect.w
              : layout.horizontalAlign === 'left'
                ? contentRect.x + safeMarginX
                : layout.horizontalAlign === 'right'
                  ? contentRect.x + contentRect.w - safeMarginX
                  : contentRect.x + contentRect.w / 2
            const nonMaskAnchorY = hasManualNonMaskPos
              ? contentRect.y + Math.max(0.04, Math.min(0.98, activeDragY!)) * contentRect.h
              : effStyle.verticalPos === 'top'
                ? contentRect.y + safeMarginV
                : effStyle.verticalPos === 'middle'
                  ? contentRect.y + contentRect.h / 2
                  : contentRect.y + contentRect.h - safeMarginV
            const nonMaskTx = hasManualNonMaskPos
              ? '-50%'
              : layout.horizontalAlign === 'left'
                ? '0%'
                : layout.horizontalAlign === 'right'
                  ? '-100%'
                  : '-50%'
            const nonMaskTy =
              effStyle.verticalPos === 'top' ? '0%' : effStyle.verticalPos === 'middle' ? '-50%' : '-100%'

            const boxStyle: React.CSSProperties = maskActive
              ? {
                  left:
                    layout.horizontalAlign === 'left'
                      ? `${contentRect.x + layout.boxX}px`
                      : layout.horizontalAlign === 'right'
                        ? `${boxRightX}px`
                        : `${boxCenterX}px`,
                  top: `${safeTop}px`,
                  transform:
                    layout.horizontalAlign === 'left'
                      ? undefined
                      : layout.horizontalAlign === 'right'
                        ? 'translateX(-100%)'
                        : 'translateX(-50%)',
                  width: 'max-content',
                  minWidth: `${layout.boxW}px`,
                  maxWidth: `${Math.max(layout.boxW, maxBoxCssW)}px`,
                  minHeight: `${layout.boxH}px`,
                  backgroundColor: hexToRgba(effStyle.bgColorHex, effStyle.bgOpacity),
                  borderRadius: `${layout.radiusPx}px`,
                  padding: `${layout.padY}px ${layout.padX}px`,
                  gap: `${Math.max(2, Math.round((effStyle.lineSpacing - 1) * 10))}px`,
                }
              : {
                  left: `${nonMaskAnchorX}px`,
                  top: `${nonMaskAnchorY}px`,
                  transform: `translate(${nonMaskTx}, ${nonMaskTy})`,
                  width: 'max-content',
                  maxWidth: `${maxBoxCssW}px`,
                  backgroundColor: showUnifiedBox
                    ? hexToRgba(effStyle.bgColorHex, effStyle.bgOpacity)
                    : 'transparent',
                  borderRadius: showUnifiedBox ? `${layout.radiusPx}px` : undefined,
                  padding: showUnifiedBox ? `${layout.padY}px ${layout.padX}px` : undefined,
                  gap: `${Math.max(2, Math.round((effStyle.lineSpacing - 1) * 10))}px`,
                }

            return (
              <div
                key={cue.id}
                onPointerDown={(e) => {
                  if (!positionEditMode) return
                  e.preventDefault()
                  e.stopPropagation()
                  e.currentTarget.setPointerCapture(e.pointerId)
                  const boxRect = e.currentTarget.getBoundingClientRect()
                  const contRect = containerRef.current?.getBoundingClientRect()
                  const relCenterX = contRect
                    ? (boxRect.left + boxRect.width / 2 - contRect.left - contentRect.x) / Math.max(1, contentRect.w)
                    : (layout.boxX + layout.boxW / 2) / Math.max(1, contentRect.w)
                  const relEdgeY = contRect
                    ? (effStyle.verticalPos === 'top'
                        ? boxRect.top - contRect.top - contentRect.y
                        : effStyle.verticalPos === 'middle'
                          ? boxRect.top + boxRect.height / 2 - contRect.top - contentRect.y
                          : boxRect.bottom - contRect.top - contentRect.y) / Math.max(1, contentRect.h)
                    : 0.88
                  const curX = activeDragX ?? relCenterX
                  const curY = activeDragY ?? relEdgeY
                  if (contRect) {
                    const ptrX = (e.clientX - contRect.left - contentRect.x) / Math.max(1, contentRect.w)
                    const ptrY = (e.clientY - contRect.top - contentRect.y) / Math.max(1, contentRect.h)
                    dragOffsetRef.current = { dx: curX - ptrX, dy: curY - ptrY }
                  } else {
                    dragOffsetRef.current = { dx: 0, dy: 0 }
                  }
                  setDragState({ key: cue.id, x: curX, y: curY })
                }}
                onPointerMove={(e) => {
                  if (!positionEditMode || dragState?.key !== cue.id || !containerRef.current) return
                  const contRect = containerRef.current.getBoundingClientRect()
                  let nx =
                    (e.clientX - contRect.left - contentRect.x) / Math.max(1, contentRect.w) +
                    dragOffsetRef.current.dx
                  let ny =
                    (e.clientY - contRect.top - contentRect.y) / Math.max(1, contentRect.h) +
                    dragOffsetRef.current.dy
                  nx = Math.max(0.06, Math.min(0.94, nx))
                  ny = Math.max(0.04, Math.min(0.98, ny))
                  if (Math.abs(nx - 0.5) < 0.025) nx = 0.5
                  setDragState({
                    key: cue.id,
                    x: Number(nx.toFixed(3)),
                    y: Number(ny.toFixed(3)),
                  })
                }}
                onPointerUp={(e) => {
                  if (!positionEditMode || dragState?.key !== cue.id) return
                  try {
                    e.currentTarget.releasePointerCapture(e.pointerId)
                  } catch {
                    // ignore
                  }
                  const finalPos = dragState
                  setDragState(null)
                  if (finalPos) {
                    onPositionChange?.(finalPos.x, finalPos.y, cue.id === '__pos_preview__' ? undefined : cue)
                  }
                }}
                className={`absolute z-20 flex flex-col justify-center ${justifyClass} ${
                  positionEditMode
                    ? 'pointer-events-auto cursor-move select-none border-2 border-dashed border-amber-400/90 shadow-lg'
                    : 'pointer-events-none'
                }`}
                style={boxStyle}
              >
                {layout.primaryLines.length > 0 && (
                  <div
                    className={`w-full ${maskActive ? 'whitespace-pre' : 'whitespace-pre-wrap'}`}
                    style={{
                      fontFamily,
                      fontSize: `${primaryIsSec ? layout.secondaryFontPx : layout.fontPx}px`,
                      fontWeight: effStyle.bold ? 700 : 500,
                      fontStyle: effStyle.italic ? 'italic' : 'normal',
                      lineHeight: effStyle.lineSpacing,
                      color: primaryIsSec ? effStyle.secondaryTextColorHex : effStyle.primaryColorHex,
                      textShadow: textShadowCss,
                      backgroundColor: showPerLineBox
                        ? primaryIsSec
                          ? hexToRgba(effStyle.secondaryBgColorHex, effStyle.secondaryBgOpacity)
                          : hexToRgba(effStyle.bgColorHex, effStyle.bgOpacity)
                        : 'transparent',
                      borderRadius: showPerLineBox ? `${layout.radiusPx}px` : undefined,
                      padding: showPerLineBox ? `${layout.padY}px ${layout.padX}px` : undefined,
                    }}
                  >
                    {layout.primaryLines.join('\n')}
                  </div>
                )}

                {layout.secondaryLines.length > 0 && (
                  <div
                    className={`w-full ${maskActive ? 'whitespace-pre' : 'whitespace-pre-wrap'}`}
                    style={{
                      fontFamily,
                      fontSize: `${primaryIsSec ? layout.fontPx : layout.secondaryFontPx}px`,
                      fontWeight: effStyle.bold ? 700 : 500,
                      fontStyle: effStyle.italic ? 'italic' : 'normal',
                      lineHeight: effStyle.lineSpacing,
                      color: primaryIsSec ? effStyle.primaryColorHex : effStyle.secondaryTextColorHex,
                      textShadow: textShadowCss,
                      backgroundColor: showPerLineBox
                        ? primaryIsSec
                          ? hexToRgba(effStyle.bgColorHex, effStyle.bgOpacity)
                          : hexToRgba(effStyle.secondaryBgColorHex, effStyle.secondaryBgOpacity)
                        : 'transparent',
                      borderRadius: showPerLineBox ? `${layout.radiusPx}px` : undefined,
                      padding: showPerLineBox ? `${layout.padY}px ${layout.padX}px` : undefined,
                    }}
                  >
                    {layout.secondaryLines.join('\n')}
                  </div>
                )}
              </div>
            )
          })}
          </div>

          {showVideoControls && (
            <div className="flex flex-wrap items-center gap-2 border-t border-[#1E2330] bg-[#0B0D14] px-3 py-2 text-[11px] text-slate-200">
              <button
                type="button"
                onClick={togglePlayPause}
                className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-[#282F42] bg-[#141824] text-white hover:bg-[#1E2436]"
                title={isPlaying ? 'Tạm dừng' : 'Phát'}
              >
                {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              </button>

              <span className="shrink-0 font-mono text-[11px] text-slate-300">
                {formatMiniTime(renderTime)} / {formatMiniTime(durationSec)}
              </span>

              <input
                type="range"
                min={0}
                max={Math.max(0.1, durationSec)}
                step={0.05}
                value={Math.min(renderTime, Math.max(0.1, durationSec))}
                onChange={(e) => {
                  const t = Number(e.target.value)
                  setRenderTime(t)
                  if (videoRef.current) videoRef.current.currentTime = t
                  onTimeUpdateRef.current(t)
                }}
                className="h-1.5 min-w-[80px] flex-1 cursor-pointer accent-[#315EFB]"
              />

              <button
                type="button"
                onClick={toggleMute}
                className={`inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md border transition-colors ${
                  effectiveMuted
                    ? 'border-rose-500/50 bg-rose-500/15 text-rose-200 hover:bg-rose-500/25'
                    : 'border-[#282F42] bg-[#141824] text-slate-200 hover:bg-[#1E2436]'
                }`}
                title={effectiveMuted ? 'Bật tiếng' : 'Tắt tiếng'}
              >
                {effectiveMuted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
              </button>

              {styleConfig.maskEnabled && (
                <button
                  type="button"
                  onClick={() => setCompareHideMask((v) => !v)}
                  className={`inline-flex h-7 shrink-0 items-center gap-1 rounded-md border px-2 font-medium transition-colors ${
                    compareHideMask
                      ? 'border-amber-400/70 bg-amber-500/20 text-amber-100'
                      : 'border-[#282F42] bg-[#141824] text-slate-200 hover:bg-[#1E2436]'
                  }`}
                  title="Bật/tắt nhanh lớp nền đen (Mask) để so sánh với chữ gốc trên video"
                >
                  {compareHideMask ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
                  <span>{compareHideMask ? 'Hiện Mask' : 'So sánh gốc'}</span>
                </button>
              )}

              <button
                type="button"
                onClick={toggleFullscreen}
                className="inline-flex h-7 shrink-0 items-center gap-1 rounded-md border border-[#282F42] bg-[#141824] px-2 font-medium text-white hover:bg-[#1E2436]"
                title={isFullscreen ? 'Thu nhỏ (Esc)' : 'Phóng to toàn màn hình (giữ nguyên phụ đề)'}
              >
                {isFullscreen ? <Minimize className="h-3.5 w-3.5" /> : <Maximize className="h-3.5 w-3.5" />}
                <span>{isFullscreen ? 'Thoát' : 'Toàn màn hình'}</span>
              </button>
            </div>
          )}
        </>
      ) : (
        <div className="p-10 text-center text-sm text-slate-500">
          <Film className="mx-auto mb-2 h-8 w-8 text-slate-600" />
          Dự án chưa có video preview.
        </div>
      )}
    </div>
  )
}
