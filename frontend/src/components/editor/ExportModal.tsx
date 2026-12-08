import React, { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  ChevronDown,
  ChevronUp,
  Download,
  Eye,
  Film,
  FileText,
  Mic,
  RotateCcw,
  ShieldCheck,
  Square,
} from 'lucide-react'
import { api, ExportJob, ProjectSummary, SubtitleSegment } from '../../lib/api'
import {
  BilingualOrder,
  getTightOcrRoiFallback,
  isSubtitleStyleCustomized,
  SubtitleStyleConfig,
  toAssStyleConfig,
} from '../../lib/subtitleStyle'
import { formatBytes } from '../../lib/utils'
import { Badge, Button, Input, Label, Modal, ProgressBar, Select } from '../ui/primitives'
import { VideoSubtitlePreview } from './VideoSubtitlePreview'

type VideoContainerFmt = 'mp4' | 'mkv' | 'mov' | 'avi' | 'webm'
type VideoQualityPreset = 'original' | 'high' | 'balanced' | 'compact'

const QUALITY_CRF: Record<VideoQualityPreset, number> = {
  original: 16,
  high: 14,
  balanced: 20,
  compact: 26,
}

const QUALITY_PRESET: Record<VideoQualityPreset, 'veryfast' | 'fast' | 'medium' | 'slow'> = {
  original: 'fast',
  high: 'medium',
  balanced: 'fast',
  compact: 'veryfast',
}

interface Props {
  open: boolean
  onClose: () => void
  project: ProjectSummary | undefined
  segments: SubtitleSegment[]
  videoUrl?: string | null
  sampleCue?: SubtitleSegment | null
  initialTime?: number
  projectStyle: SubtitleStyleConfig
  onChangeStyle?: (next: SubtitleStyleConfig) => void
}

export function ExportModal({
  open,
  onClose,
  project,
  segments,
  videoUrl,
  sampleCue,
  initialTime = 0,
  projectStyle,
  onChangeStyle,
}: Props) {
  const sourceFormat = ((project?.media?.source_format || 'mp4').toLowerCase() as VideoContainerFmt)
  const navigate = useNavigate()

  // Merged Video Preview state right inside this single Export Modal
  const [showLivePreview, setShowLivePreview] = useState(true)
  const previewVideoRef = useRef<HTMLVideoElement | null>(null)
  const [previewTime, setPreviewTime] = useState(initialTime)

  // Primary 2-tab switch: subtitle file vs video with subtitles
  const [exportGroup, setExportGroup] = useState<'subtitle' | 'video'>('video')
  const [subFormat, setSubFormat] = useState<'srt' | 'vtt' | 'ass'>('srt')
  const [videoMode, setVideoMode] = useState<'burn_in' | 'soft'>('burn_in')
  const [videoFormat, setVideoFormat] = useState<VideoContainerFmt>(sourceFormat)
  const [videoQuality, setVideoQuality] = useState<VideoQualityPreset>('original')

  const hasTranslations = useMemo(
    () => segments.some((s) => (s.translated_text || '').trim().length > 0),
    [segments]
  )
  const [contentMode, setContentMode] = useState<'vietnamese' | 'original' | 'bilingual'>(
    hasTranslations ? 'vietnamese' : 'original'
  )
  const [bilingualOrder, setBilingualOrder] = useState<BilingualOrder>(projectStyle.bilingualOrder || 'translated_first')

  // Collapsible advanced options
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [outputFilename, setOutputFilename] = useState('')
  const [outputDir, setOutputDir] = useState('')
  const [resolution, setResolution] = useState<'original' | '2160p' | '1440p' | '1080p' | '720p' | '480p'>('original')
  const [crf, setCrf] = useState(16)
  const [preset, setPreset] = useState<'veryfast' | 'fast' | 'medium' | 'slow'>('fast')
  const [showFormatInfo, setShowFormatInfo] = useState(false)

  const [localStyle, setLocalStyle] = useState<SubtitleStyleConfig>(projectStyle)
  const styleCustomized = useMemo(() => isSubtitleStyleCustomized(localStyle), [localStyle])
  const recommendedTextFormat: 'srt' | 'ass' = styleCustomized || localStyle.maskEnabled ? 'ass' : 'srt'

  const [isExporting, setIsExporting] = useState(false)
  const [textExportRes, setTextExportRes] = useState<{ filename: string; download_url: string; file_size_bytes: number } | null>(null)
  const [videoJob, setVideoJob] = useState<ExportJob | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [audioMode, setAudioMode] = useState<'original' | 'dubbed_only' | 'dubbed_plus_original'>('original')
  const [dubMixedReady, setDubMixedReady] = useState(false)

  const checkpoints = useMemo(() => {
    const picks: Array<{ label: string; time: number }> = []
    if (sampleCue) picks.push({ label: `Câu đang chọn (#${sampleCue.segment_index})`, time: sampleCue.start_seconds })
    if (segments.length > 0) {
      picks.push({ label: `Đầu (#${segments[0].segment_index})`, time: segments[0].start_seconds })
      const mid = segments[Math.floor(segments.length / 2)]
      if (mid) picks.push({ label: `Giữa (#${mid.segment_index})`, time: mid.start_seconds })
      const tail = segments[segments.length - 1]
      if (tail) picks.push({ label: `Cuối (#${tail.segment_index})`, time: tail.start_seconds })
    }
    return picks
  }, [segments, sampleCue])

  useEffect(() => {
    setLocalStyle(projectStyle)
    setBilingualOrder(projectStyle.bilingualOrder || 'translated_first')
  }, [projectStyle])

  useEffect(() => {
    if (!open) return
    const customized = isSubtitleStyleCustomized(projectStyle) || projectStyle.maskEnabled
    setSubFormat(customized ? 'ass' : 'srt')
    setVideoFormat(((project?.media?.source_format || 'mp4').toLowerCase() as VideoContainerFmt) || 'mp4')
    setContentMode(hasTranslations ? 'vietnamese' : 'original')
    setVideoQuality('original')
    setResolution('original')
    setCrf(QUALITY_CRF.original)
    setPreviewTime(sampleCue?.start_seconds ?? initialTime ?? 0)
    setShowLivePreview(Boolean(videoUrl))
    setShowFormatInfo(false)
    setShowAdvanced(false)
  }, [open, project?.id])

  useEffect(() => {
    if (!open || !project) return
    setTextExportRes(null)
    setVideoJob(null)
    setErrorMsg(null)
    setAudioMode('original')
    setDubMixedReady(false)
    api
      .getProjectDubbing(project.id)
      .then((res) => setDubMixedReady(Boolean(res?.dubbing_project?.mixed_audio_available)))
      .catch(() => setDubMixedReady(false))
  }, [open, project?.id])

  useEffect(() => {
    if (!videoJob?.id) return
    if (['COMPLETED', 'FAILED', 'CANCELLED'].includes(videoJob.state)) return

    const es = new EventSource(`/api/exports/jobs/${videoJob.id}/events`)
    const onEvent = (ev: MessageEvent) => {
      try {
        const data = JSON.parse(ev.data)
        setVideoJob((prev) =>
          prev
            ? {
                ...prev,
                state: data.state || prev.state,
                progress_percent: data.progress_percent ?? prev.progress_percent,
                status_message: data.status_message || prev.status_message,
                error_message: data.error_message ?? prev.error_message,
              }
            : prev
        )
        if (['COMPLETED', 'FAILED', 'CANCELLED'].includes(data.state)) {
          api.getExportJob(videoJob.id).then(setVideoJob).catch(() => {})
          es.close()
        }
      } catch {
        // ignore ping
      }
    }
    es.addEventListener('export_snapshot', onEvent)
    es.addEventListener('export_progress', onEvent)
    return () => es.close()
  }, [videoJob?.id, videoJob?.state])

  const handleRunExport = async () => {
    if (!project) return
    setErrorMsg(null)
    setTextExportRes(null)
    setIsExporting(true)
    const assPayload = toAssStyleConfig({ ...localStyle, bilingualOrder })
    try {
      if (exportGroup === 'subtitle') {
        const res = await api.exportSubtitles(project.id, {
          format: subFormat,
          content_mode: contentMode,
          bilingual_order: bilingualOrder,
          ass_style: assPayload,
        })
        setTextExportRes(res)
      } else {
        const job = await api.startVideoExport(project.id, {
          format: videoFormat,
          export_mode: videoMode,
          content_mode: contentMode,
          audio_mode: audioMode,
          bilingual_order: bilingualOrder,
          output_filename: outputFilename.trim() || undefined,
          output_dir: outputDir.trim() || undefined,
          ass_style: assPayload,
          resolution,
          quality: videoQuality,
          crf,
          preset,
          acknowledge_warnings: true,
        })
        setVideoJob(job)
      }
    } catch (err) {
      setErrorMsg((err as Error).message)
    } finally {
      setIsExporting(false)
    }
  }

  const handleCancelExport = async () => {
    if (!videoJob) return
    try {
      setVideoJob(await api.cancelExportJob(videoJob.id))
    } catch (err) {
      setErrorMsg((err as Error).message)
    }
  }

  const handleRetryExport = async () => {
    if (!videoJob) return
    try {
      setVideoJob(await api.retryExportJob(videoJob.id))
    } catch (err) {
      setErrorMsg((err as Error).message)
    }
  }

  return (
    <Modal open={open} onClose={onClose} title="Xem trước & Xuất Phụ đề / Video" maxWidth="max-w-4xl">
      <div className="space-y-4">
        {errorMsg && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
            {errorMsg}
          </div>
        )}

        {/* Merged Live Video Preview right inside the unified Export modal */}
        {videoUrl && (
          <div className="rounded-xl border border-[#232734] bg-[#0B0C10]">
            <button
              type="button"
              onClick={() => setShowLivePreview((v) => !v)}
              className="flex w-full items-center justify-between px-3.5 py-2 text-xs font-medium text-slate-200 hover:text-white"
            >
              <span className="flex items-center gap-2">
                <Eye className="h-3.5 w-3.5 text-[#7BA0FF]" />
                Xem trước trực tiếp phụ đề &amp; Mask trước khi xuất
              </span>
              {showLivePreview ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
            </button>
            {showLivePreview && (
              <div className="space-y-2.5 border-t border-[#232734] p-3">
                <VideoSubtitlePreview
                  videoRef={previewVideoRef}
                  videoUrl={videoUrl}
                  segments={segments}
                  selectedSegment={sampleCue}
                  currentTime={previewTime}
                  onTimeUpdate={setPreviewTime}
                  displayMode={contentMode}
                  styleConfig={{ ...localStyle, bilingualOrder }}
                  fallbackOcrBbox={getTightOcrRoiFallback(project?.media)}
                  maxHeightClass="max-h-[340px]"
                />
                {checkpoints.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                    <span className="text-slate-400">Kiểm tra nhanh tại:</span>
                    {checkpoints.map((cp, idx) => (
                      <Button
                        key={idx}
                        size="sm"
                        variant="outline"
                        onClick={() => {
                          setPreviewTime(cp.time)
                          if (previewVideoRef.current) {
                            previewVideoRef.current.currentTime = cp.time
                          }
                        }}
                      >
                        {cp.label}
                      </Button>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* Primary 2-option selector */}
        <div className="grid grid-cols-2 gap-2 rounded-xl border border-[#232734] bg-[#0B0C10] p-1">
          <button
            type="button"
            onClick={() => setExportGroup('video')}
            disabled={!project?.media}
            className={`flex items-center justify-center gap-2 rounded-lg py-2 text-xs font-semibold transition-colors disabled:opacity-40 ${
              exportGroup === 'video' ? 'bg-[#315EFB] text-white' : 'text-slate-400 hover:text-white'
            }`}
          >
            <Film className="h-4 w-4" /> Xuất Video có phụ đề ({sourceFormat.toUpperCase()})
          </button>
          <button
            type="button"
            onClick={() => setExportGroup('subtitle')}
            className={`flex items-center justify-center gap-2 rounded-lg py-2 text-xs font-semibold transition-colors ${
              exportGroup === 'subtitle' ? 'bg-[#315EFB] text-white' : 'text-slate-400 hover:text-white'
            }`}
          >
            <FileText className="h-4 w-4" /> Xuất file phụ đề (SRT / ASS / VTT)
          </button>
        </div>

        {/* Subtitle File Mode */}
        {exportGroup === 'subtitle' && (
          <div className="space-y-3">
            <div
              className={`rounded-lg border px-3 py-2.5 text-xs ${
                styleCustomized || localStyle.maskEnabled
                  ? 'border-indigo-500/40 bg-indigo-500/10 text-indigo-100'
                  : 'border-[#232734] bg-[#0E1016] text-slate-300'
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-medium">
                  {styleCustomized || localStyle.maskEnabled
                    ? 'Định dạng đề xuất: ASS – Giữ nguyên giao diện, nền đen che chữ & vị trí phụ đề.'
                    : 'Định dạng đề xuất: SRT – Phụ đề tiêu chuẩn.'}
                </span>
                <Badge tone={styleCustomized || localStyle.maskEnabled ? 'accent' : 'neutral'}>
                  {recommendedTextFormat.toUpperCase()}
                </Badge>
              </div>
              {(styleCustomized || localStyle.maskEnabled) && (
                <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[11px]">
                  <span className="text-indigo-200/90">
                    VietDub AI đề xuất ASS để giữ nguyên màu nền, Adaptive Mask, font và vị trí.
                  </span>
                  <div className="flex items-center gap-2">
                    <Button size="sm" variant={subFormat === 'ass' ? 'primary' : 'secondary'} onClick={() => setSubFormat('ass')}>
                      Sử dụng ASS
                    </Button>
                    <Button size="sm" variant={subFormat === 'srt' ? 'primary' : 'outline'} onClick={() => setSubFormat('srt')}>
                      Vẫn xuất SRT
                    </Button>
                    <button type="button" onClick={() => setShowFormatInfo((v) => !v)} className="text-[#7BA0FF] hover:underline">
                      {showFormatInfo ? 'Ẩn' : 'Tìm hiểu thêm'}
                    </button>
                  </div>
                  {showFormatInfo && (
                    <div className="w-full rounded border border-indigo-500/20 bg-[#0B0C10]/70 p-2 text-slate-300">
                      <strong>SRT:</strong> chỉ lưu chữ và timestamp. <strong>ASS:</strong> lưu đầy đủ font, cỡ chữ, màu, viền, Adaptive Black Mask và vị trí.
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <Label>Định dạng phụ đề</Label>
                <Select value={subFormat} onChange={(e) => setSubFormat(e.target.value as any)}>
                  <option value="srt">SRT (.srt) — Tiêu chuẩn (chỉ chữ &amp; giờ)</option>
                  <option value="ass">ASS (.ass) — Đầy đủ giao diện &amp; Mask</option>
                  <option value="vtt">WebVTT (.vtt)</option>
                </Select>
              </div>
              <div>
                <Label>Nội dung phụ đề</Label>
                <Select value={contentMode} onChange={(e) => setContentMode(e.target.value as any)}>
                  <option value="vietnamese">Tiếng Việt</option>
                  <option value="original">Bản gốc</option>
                  <option value="bilingual">Song ngữ (Tiếng Việt + Gốc)</option>
                </Select>
              </div>
            </div>

            {(subFormat === 'srt' || subFormat === 'vtt') && (styleCustomized || localStyle.maskEnabled) && (
              <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200">
                Lưu ý: <strong>{subFormat.toUpperCase()}</strong> chỉ lưu chữ và timestamp (không lưu màu nền / Adaptive Mask). Hãy xuất <strong>ASS</strong> hoặc <strong>Burn-in Video</strong> để giữ giao diện &amp; nền che chữ gốc.
              </div>
            )}
          </div>
        )}

        {/* Video Mode */}
        {exportGroup === 'video' && (
          <div className="space-y-3">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <Label>Định dạng video đầu ra</Label>
                <Select
                  value={videoFormat}
                  onChange={(e) => {
                    const nextFmt = e.target.value as VideoContainerFmt
                    setVideoFormat(nextFmt)
                    if (nextFmt === 'avi' && videoMode === 'soft') {
                      setVideoMode('burn_in')
                    }
                  }}
                >
                  <option value={sourceFormat}>
                    {sourceFormat.toUpperCase()} (Mặc định — Giữ gốc)
                  </option>
                  {(['mp4', 'mkv', 'mov', 'avi', 'webm'] as const)
                    .filter((f) => f !== sourceFormat)
                    .map((fmt) => (
                      <option key={fmt} value={fmt}>
                        {fmt.toUpperCase()}
                      </option>
                    ))}
                </Select>
              </div>

              <div>
                <Label>Kiểu gắn phụ đề</Label>
                <Select value={videoMode} onChange={(e) => setVideoMode(e.target.value as any)}>
                  <option value="burn_in">Gắn cứng lên hình (Burn-in)</option>
                  <option value="soft" disabled={videoFormat === 'avi'}>
                    Phụ đề rời bật/tắt (Soft Sub)
                  </option>
                </Select>
              </div>

              <div>
                <Label>Chất lượng video xuất</Label>
                <Select
                  value={videoQuality}
                  disabled={videoMode === 'soft'}
                  onChange={(e) => {
                    const q = e.target.value as VideoQualityPreset
                    setVideoQuality(q)
                    setCrf(QUALITY_CRF[q])
                    setPreset(QUALITY_PRESET[q])
                  }}
                >
                  <option value="original">
                    Giữ nguyên chất lượng (CRF 16 · Fast — Mặc định)
                  </option>
                  <option value="high">
                    Cao nhất / Sắc nét (CRF 14 · Medium)
                  </option>
                  <option value="balanced">
                    Cân bằng dung lượng (CRF 20 · Fast)
                  </option>
                  <option value="compact">
                    Nén nhỏ / Xuất nhanh (CRF 26 · Veryfast)
                  </option>
                </Select>
              </div>

              <div>
                <Label>Độ phân giải xuất</Label>
                <Select
                  value={resolution}
                  disabled={videoMode === 'soft'}
                  onChange={(e) => setResolution(e.target.value as any)}
                >
                  {(() => {
                    const sw = project?.media?.width
                    const sh = project?.media?.height
                    const dims = (targetH: number) =>
                      sw && sh && sh > 0
                        ? `${Math.max(2, Math.round((sw * targetH) / sh / 2) * 2)}×${targetH}`
                        : `${targetH}p`
                    return (
                      <>
                        <option value="original">
                          Giữ nguyên gốc ({sw && sh ? `${sw}×${sh}` : 'Gốc'} — Mặc định)
                        </option>
                        <option value="1080p">Full HD 1080p ({dims(1080)})</option>
                        <option value="1440p">2K QHD 1440p ({dims(1440)})</option>
                        <option value="2160p">4K UHD 2160p ({dims(2160)})</option>
                        <option value="720p">HD 720p ({dims(720)})</option>
                        <option value="480p">SD 480p ({dims(480)})</option>
                      </>
                    )
                  })()}
                </Select>
              </div>

              <div>
                <Label>Nội dung phụ đề</Label>
                <Select value={contentMode} onChange={(e) => setContentMode(e.target.value as any)}>
                  <option value="vietnamese">Tiếng Việt</option>
                  <option value="original">Bản gốc</option>
                  <option value="bilingual">Song ngữ</option>
                </Select>
              </div>

              <div className="sm:col-span-2 lg:col-span-3">
                <Label className="flex items-center justify-between gap-2">
                  <span>Âm thanh khi xuất video (Lồng tiếng + Phụ đề)</span>
                  {!dubMixedReady && project?.id && (
                    <button
                      type="button"
                      onClick={() => {
                        onClose()
                        navigate(`/dubbing/${project.id}`)
                      }}
                      className="inline-flex items-center gap-1 text-[11px] font-normal text-[#7BA0FF] hover:underline"
                    >
                      <Mic className="h-3 w-3" /> Chưa có bản lồng tiếng — Mở Lồng tiếng Local →
                    </button>
                  )}
                </Label>
                <Select
                  value={audioMode}
                  onChange={(e) => setAudioMode(e.target.value as 'original' | 'dubbed_only' | 'dubbed_plus_original')}
                >
                  <option value="original">Giữ nguyên âm thanh gốc (Chỉ phụ đề)</option>
                  <option value="dubbed_only" disabled={!dubMixedReady}>
                    Vừa lồng tiếng vừa có phụ đề — Thay bằng bản trộn Local TTS {dubMixedReady ? '(Sẵn sàng)' : '(Chưa tạo)'}
                  </option>
                  <option value="dubbed_plus_original" disabled={!dubMixedReady}>
                    Lồng tiếng Local mặc định + Kèm track gốc phụ {dubMixedReady ? '(Sẵn sàng)' : '(Chưa tạo)'}
                  </option>
                </Select>
              </div>
            </div>

            <div className="rounded-lg border border-[#232734] bg-[#0E1016] px-3 py-2 text-[11px] text-slate-300">
              Video gốc: <strong>{sourceFormat.toUpperCase()}</strong> ({project?.media?.width || '—'}×{project?.media?.height || '—'}, codec {project?.media?.video_codec || '—'}).{' '}
              {videoMode === 'burn_in' ? (
                <>
                  Cấu hình xuất: <strong>{videoFormat.toUpperCase()}</strong> •{' '}
                  <strong>{resolution === 'original' ? `${project?.media?.width || '—'}×${project?.media?.height || '—'} (Gốc)` : resolution}</strong> •{' '}
                  <strong>CRF {crf}</strong> • <strong>Preset {preset}</strong> (giữ nguyên âm thanh gốc khi tương thích).
                </>
              ) : (
                'Soft Sub giữ nguyên video/audio gốc (stream-copy, không nén lại) và đóng gói thêm track phụ đề rời. Khi chọn nội dung Tiếng Việt trên MP4/MKV/MOV, bản gốc sẽ được đính kèm ẩn (tắt mặc định) để giữ đủ dữ liệu 2 thứ tiếng nếu mở lại dự án.'
              )}
            </div>

            {videoMode === 'soft' && (
              <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200">
                <strong>Giới hạn Phụ đề rời (Soft Sub):</strong> Phụ đề rời chỉ là track văn bản bật/tắt nên <strong>không thể che chữ gốc in cứng trong hình video</strong> bằng Adaptive Black Mask; ngoài ra chuẩn MP4/MOV/WebM không lưu màu nền/font/bo góc như ASS. Muốn che chữ gốc hoặc giữ nguyên màu nền &amp; giao diện chính xác, hãy chọn <strong>Gắn cứng lên hình (Burn-in)</strong> (hoặc MKV Soft Sub cho style ASS cơ bản).
              </div>
            )}
          </div>
        )}

        {contentMode === 'bilingual' && (
          <div>
            <Label>Thứ tự dòng song ngữ</Label>
            <Select
              value={bilingualOrder}
              onChange={(e) => {
                const nextOrd = e.target.value as BilingualOrder
                setBilingualOrder(nextOrd)
                setLocalStyle((prev) => ({ ...prev, bilingualOrder: nextOrd }))
                onChangeStyle?.({ ...localStyle, bilingualOrder: nextOrd })
              }}
            >
              <option value="translated_first">Bản dịch trên — Gốc dưới</option>
              <option value="original_first">Bản gốc trên — Dịch dưới</option>
            </Select>
          </div>
        )}

        {/* Collapsible Advanced Options */}
        {exportGroup === 'video' && (
          <div className="rounded-lg border border-[#232734] bg-[#0E1016]">
            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              className="flex w-full items-center justify-between px-3 py-2 text-xs text-slate-300 hover:text-white"
            >
              <span>Tùy chọn nâng cao (Tên file, Thư mục, CRF, Preset tùy chỉnh)</span>
              {showAdvanced ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
            </button>
            {showAdvanced && (
              <div className="grid grid-cols-1 gap-3 border-t border-[#232734] p-3 sm:grid-cols-2">
                <div>
                  <Label>Tên file đầu ra</Label>
                  <Input
                    placeholder={`${project?.name || 'vietdub'}_${videoMode}`}
                    value={outputFilename}
                    onChange={(e) => setOutputFilename(e.target.value)}
                  />
                </div>
                <div>
                  <Label>Thư mục lưu (mặc định: storage/exports)</Label>
                  <Input placeholder="storage/exports" value={outputDir} onChange={(e) => setOutputDir(e.target.value)} />
                </div>
                {videoMode === 'burn_in' && (
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <Label>CRF (14–32)</Label>
                      <Input type="number" min={14} max={32} value={crf} onChange={(e) => setCrf(Number(e.target.value))} />
                    </div>
                    <div>
                      <Label>Preset</Label>
                      <Select value={preset} onChange={(e) => setPreset(e.target.value as any)}>
                        <option value="veryfast">veryfast</option>
                        <option value="fast">fast</option>
                        <option value="medium">medium</option>
                        <option value="slow">slow</option>
                      </Select>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* Export Results */}
        {textExportRes && (
          <div className="flex items-center justify-between rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-200">
            <span>
              Đã xuất: <strong>{textExportRes.filename}</strong> ({formatBytes(textExportRes.file_size_bytes)})
            </span>
            <a
              href={textExportRes.download_url}
              download={textExportRes.filename}
              className="inline-flex items-center gap-1.5 rounded-md bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500"
            >
              <Download className="h-3.5 w-3.5" /> Tải xuống
            </a>
          </div>
        )}

        {videoJob && (
          <div className="space-y-2.5 rounded-xl border border-[#282D3C] bg-[#0E1016] p-3.5 text-xs">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="font-semibold text-white">Tiến độ xuất video</span>
                <Badge tone={videoJob.state === 'COMPLETED' ? 'success' : videoJob.state === 'FAILED' ? 'danger' : 'accent'}>
                  {videoJob.state}
                </Badge>
              </div>
              <div className="flex items-center gap-2">
                {['PENDING', 'EXPORTING', 'VERIFYING'].includes(videoJob.state) && (
                  <Button size="sm" variant="danger" onClick={handleCancelExport}>
                    <Square className="h-3.5 w-3.5" /> Hủy xuất
                  </Button>
                )}
                {['FAILED', 'CANCELLED'].includes(videoJob.state) && (
                  <Button size="sm" variant="secondary" onClick={handleRetryExport}>
                    <RotateCcw className="h-3.5 w-3.5" /> Thử lại
                  </Button>
                )}
              </div>
            </div>
            <div className="space-y-1">
              <div className="flex justify-between text-slate-300">
                <span>{videoJob.status_message}</span>
                <span>{videoJob.progress_percent.toFixed(0)}%</span>
              </div>
              <ProgressBar value={videoJob.progress_percent} />
            </div>
            {videoJob.error_message && (
              <div className="rounded border border-rose-500/30 bg-rose-500/10 p-2 text-rose-200">{videoJob.error_message}</div>
            )}
            {videoJob.state === 'COMPLETED' && (
              <div className="space-y-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3 text-emerald-200">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 font-medium">
                    <ShieldCheck className="h-4 w-4" />
                    <span>
                      {videoJob.output_filename} ({formatBytes(videoJob.output_file_size_bytes)})
                    </span>
                  </div>
                  {videoJob.download_url && (
                    <a
                      href={videoJob.download_url}
                      download={videoJob.output_filename}
                      className="inline-flex items-center gap-1.5 rounded-md bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500"
                    >
                      <Download className="h-3.5 w-3.5" /> Tải video
                    </a>
                  )}
                </div>
                <div className="text-[11px] text-emerald-100/80">
                  Container: {(videoJob.integrity_report?.container_format || videoFormat).toUpperCase()} •
                  Video: {videoJob.integrity_report?.video_codec || '—'} ({videoJob.integrity_report?.width || '—'}x{videoJob.integrity_report?.height || '—'}) •
                  Audio: {(videoJob.integrity_report?.audio_codecs || []).join(', ') || 'Không có'}
                </div>
              </div>
            )}
          </div>
        )}

        <div className="flex justify-end gap-2 pt-1">
          <Button variant="secondary" onClick={onClose}>
            Đóng
          </Button>
          <Button onClick={handleRunExport} disabled={isExporting || segments.length === 0}>
            <Download className="h-4 w-4" />
            {isExporting ? 'Đang xử lý...' : 'Bắt đầu xuất'}
          </Button>
        </div>
      </div>
    </Modal>
  )
}
