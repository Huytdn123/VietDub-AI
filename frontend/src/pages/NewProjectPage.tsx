import React, { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  AlertTriangle,
  CheckCircle2,
  FileVideo,
  Globe,
  Info,
  Link2,
  Mic,
  Play,
  Plus,
  RefreshCw,
  ScanText,
  Sparkles,
  Subtitles,
  Trash2,
  UploadCloud,
} from 'lucide-react'
import { api, MediaFile, ProjectSummary, UrlInspectResponse } from '../lib/api'
import { OcrRoiSelector } from '../components/OcrRoiSelector'
import { detectedCaseLabelVi, formatBytes, formatDurationHuman } from '../lib/utils'
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardHeader,
  CardTitle,
  Input,
  Label,
  ProgressBar,
  Select,
  Switch,
  Textarea,
} from '../components/ui/primitives'

const _VI_UNIQUE_RE = /[ăâđêôơưĂÂĐÊÔƠƯ]/
const _VI_TONE_RE = /[áàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]/gi

function isVietnameseSubTrack(t?: { language?: string | null; title?: string | null; sample_text?: string | null } | null): boolean {
  if (!t) return false
  const code = (t.language || '').trim().toLowerCase()
  if (code === 'vi' || code === 'vie' || code === 'vi-vn' || code === 'vietnamese' || code.startsWith('vi-')) {
    return true
  }
  const title = (t.title || '').trim().toLowerCase()
  if (title.includes('tiếng việt') || title.includes('tieng viet') || title.includes('vietnamese')) {
    return true
  }
  const sample = (t.sample_text || '').trim()
  if (!sample) return false
  if (_VI_UNIQUE_RE.test(sample)) return true
  const tones = sample.match(_VI_TONE_RE)
  return Boolean(tones && tones.length >= 2)
}

export function NewProjectPage() {
  const navigate = useNavigate()
  const { data: providersStatus } = useQuery({
    queryKey: ['providers-status'],
    queryFn: () => api.getProvidersStatus(),
  })
  const { data: appSettings } = useQuery({
    queryKey: ['app-settings'],
    queryFn: api.getSettings,
  })

  const [sourceTab, setSourceTab] = useState<'local' | 'url'>('local')
  const [projectName, setProjectName] = useState('')
  const [projectDesc, setProjectDesc] = useState('')
  const [project, setProject] = useState<ProjectSummary | null>(null)
  const [media, setMedia] = useState<MediaFile | null>(null)

  // Upload state
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [isImporting, setIsImporting] = useState(false)

  // URL state
  const [videoUrl, setVideoUrl] = useState('')
  const [inspectedUrl, setInspectedUrl] = useState<UrlInspectResponse | null>(null)
  const [selectedFormatId, setSelectedFormatId] = useState<string>('')

  // Pipeline configuration
  const [subtitleMode, setSubtitleMode] = useState<'auto' | 'extract_track' | 'ocr_burned_in' | 'ocr_plus_asr' | 'transcribe_audio'>('auto')
  const [selectedSubStream, setSelectedSubStream] = useState<string>('')
  const [selectedAudioStream, setSelectedAudioStream] = useState<string>('')
  const [isProbingOcr, setIsProbingOcr] = useState(false)
  const [showOcrRoiPanel, setShowOcrRoiPanel] = useState(false)
  const [confirmFullAsrFallback, setConfirmFullAsrFallback] = useState(false)
  const [showAdvancedStep2, setShowAdvancedStep2] = useState(false)
  const step2Ref = useRef<HTMLDivElement | null>(null)
  const [sourceLanguage, setSourceLanguage] = useState('auto')
  const [targetLanguage, setTargetLanguage] = useState('vi')
  const providerMode = 'gemini_only' as const
  const [translateEnabled, setTranslateEnabled] = useState(true)
  const [translationStyle, setTranslationStyle] = useState('natural')
  const styleTouchedRef = useRef(false)

  useEffect(() => {
    if (!appSettings) return
    if (!styleTouchedRef.current && appSettings.default_translation_style) {
      setTranslationStyle(appSettings.default_translation_style)
    }
  }, [appSettings])
  const [enableOcrFallback, setEnableOcrFallback] = useState(false)
  const [ocrEngine, setOcrEngine] = useState<'auto' | 'rapidocr' | 'gemini_vision'>('auto')
  const [contextSummary, setContextSummary] = useState('')
  const [customVocabText, setCustomVocabText] = useState('')
  const [glossaryDrafts, setGlossaryDrafts] = useState<Array<{ source_term: string; target_term: string; category: string }>>([])
  const [newSrcTerm, setNewSrcTerm] = useState('')
  const [newDstTerm, setNewDstTerm] = useState('')
  const [newTermCat, setNewTermCat] = useState('character')

  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [isStarting, setIsStarting] = useState(false)

  const ensureProjectCreated = async (fallbackName: string, srcType: 'local' | 'url', srcUrl?: string) => {
    if (project) return project
    const created = await api.createProject({
      name: (projectName || fallbackName).trim() || 'Dự án phụ đề mới',
      description: projectDesc.trim() || null,
      source_type: srcType,
      source_url: srcUrl || null,
      source_language: sourceLanguage,
      target_language: targetLanguage,
      provider_mode: providerMode,
      translation_style: translationStyle,
      subtitle_mode: subtitleMode,
      context_summary: contextSummary.trim() || null,
    })
    setProject(created)
    return created
  }

  const applyProbedMedia = async (nextMedia: MediaFile, projectIdOverride?: string, autoFastProbe = true) => {
    let resolvedMedia = nextMedia
    const pid = projectIdOverride || project?.id

    const initialValidTracks = resolvedMedia.subtitle_tracks.filter(
      (t) => t.is_text_based && (t.has_content ?? true)
    )
    const initialHasValidTrack =
      typeof resolvedMedia.has_valid_subtitle_track === 'boolean'
        ? resolvedMedia.has_valid_subtitle_track
        : initialValidTracks.length > 0
    const initialOcrDetected =
      Boolean(resolvedMedia.has_burned_in_subtitles) ||
      resolvedMedia.detected_case === 'CASE_C_BURNED_IN_OCR' ||
      ['detected', 'extracting', 'extracted', 'low_confidence'].includes(resolvedMedia.ocr_status || '')

    // Fast 2-4s probe right after video arrives just to detect whether burned-in OCR text exists
    if (autoFastProbe && pid && !initialHasValidTrack && !initialOcrDetected) {
      setIsProbingOcr(true)
      try {
        resolvedMedia = await api.probeProjectSubtitles(pid, true)
      } catch {
        // Keep initial probe result if fast OCR probe fails
      } finally {
        setIsProbingOcr(false)
      }
    }

    setMedia(resolvedMedia)
    setConfirmFullAsrFallback(false)

    const validTextTracks = resolvedMedia.subtitle_tracks.filter(
      (t) => t.is_text_based && (t.has_content ?? true)
    )
    const defaultValid =
      validTextTracks.find((t) => t.is_default) ||
      validTextTracks[0] ||
      resolvedMedia.subtitle_tracks.find((t) => t.is_text_based)

    if (defaultValid) {
      setSelectedSubStream(String(defaultValid.index))
    } else {
      setSelectedSubStream('')
    }

    if (resolvedMedia.audio_tracks.length > 0) {
      setSelectedAudioStream(String(resolvedMedia.audio_tracks[0].index))
    } else {
      setSelectedAudioStream('')
    }

    const hasValidTrack =
      typeof resolvedMedia.has_valid_subtitle_track === 'boolean'
        ? resolvedMedia.has_valid_subtitle_track
        : validTextTracks.length > 0

    const ocrDetectedOrReady =
      Boolean(resolvedMedia.has_burned_in_subtitles) ||
      resolvedMedia.detected_case === 'CASE_C_BURNED_IN_OCR' ||
      ['detected', 'extracting', 'extracted', 'low_confidence'].includes(resolvedMedia.ocr_status || '') ||
      resolvedMedia.recommended_subtitle_mode === 'ocr_burned_in' ||
      resolvedMedia.recommended_subtitle_mode === 'ocr_plus_asr'

    // Strict priority: 1. Embedded text track -> 2. OCR burned-in -> 3. Audio ASR
    if (hasValidTrack) {
      setSubtitleMode('extract_track')
      setEnableOcrFallback(false)
      const viInValid = validTextTracks.find((t) => isVietnameseSubTrack(t))
      const origInValid = validTextTracks.find((t) => !isVietnameseSubTrack(t))
      const alreadyVi = Boolean((viInValid && origInValid) || isVietnameseSubTrack(defaultValid))
      setTranslateEnabled(!alreadyVi)
    } else if (ocrDetectedOrReady) {
      setTranslateEnabled(true)
      const nextMode =
        resolvedMedia.ocr_status === 'extracted' &&
        resolvedMedia.has_audio &&
        (resolvedMedia.ocr_missing_intervals?.length || 0) > 0 &&
        !resolvedMedia.ocr_uncertain_gaps &&
        (resolvedMedia.ocr_coverage_ratio ?? 1) < 0.85
          ? 'ocr_plus_asr'
          : 'ocr_burned_in'
      setSubtitleMode(nextMode)
      setEnableOcrFallback(true)
    } else if (resolvedMedia.has_audio) {
      setSubtitleMode('transcribe_audio')
      setEnableOcrFallback(false)
    } else {
      setSubtitleMode('ocr_burned_in')
      setEnableOcrFallback(true)
    }

    setTimeout(() => {
      step2Ref.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }, 150)
  }

  const handleLocalUpload = async (fileOverride?: File) => {
    const targetFile = fileOverride || selectedFile
    if (!targetFile) {
      setErrorMsg('Vui lòng chọn file video từ máy tính.')
      return
    }
    setErrorMsg(null)
    setIsImporting(true)
    setUploadProgress(0)
    try {
      const baseName = targetFile.name.replace(/\.[^.]+$/, '')
      if (!projectName) setProjectName(baseName)
      const proj = await ensureProjectCreated(baseName, 'local')
      const uploadedMedia = await api.uploadProjectVideo(proj.id, targetFile, setUploadProgress)
      await applyProbedMedia(uploadedMedia, proj.id, true)
    } catch (err) {
      setErrorMsg((err as Error).message)
    } finally {
      setIsImporting(false)
    }
  }

  const handleInspectUrl = async () => {
    if (!videoUrl.trim()) {
      setErrorMsg('Vui lòng nhập đường dẫn URL video.')
      return
    }
    setErrorMsg(null)
    setIsImporting(true)
    setInspectedUrl(null)
    try {
      const proj = await ensureProjectCreated('Video từ URL', 'url', videoUrl.trim())
      const info = await api.inspectUrl(proj.id, videoUrl.trim())
      setInspectedUrl(info)
      if (!projectName && info.title) {
        setProjectName(info.title)
      }
      if (info.formats.length > 0) {
        setSelectedFormatId(info.formats[0].format_id)
      }
    } catch (err) {
      setErrorMsg((err as Error).message)
    } finally {
      setIsImporting(false)
    }
  }

  const handleConfirmUrlDownload = async () => {
    if (!project || !inspectedUrl) return
    setErrorMsg(null)
    setIsImporting(true)
    try {
      const downloadedMedia = await api.confirmUrlDownload(
        project.id,
        inspectedUrl.url,
        selectedFormatId || undefined
      )
      await applyProbedMedia(downloadedMedia, project.id, true)
    } catch (err) {
      setErrorMsg((err as Error).message)
    } finally {
      setIsImporting(false)
    }
  }

  const handleScanBurnedIn = async (forceScan: boolean) => {
    if (!project) return
    setErrorMsg(null)
    setIsProbingOcr(true)
    try {
      const updated = await api.probeProjectSubtitles(project.id, forceScan)
      await applyProbedMedia(updated, project.id, false)
    } catch (err) {
      setErrorMsg((err as Error).message)
    } finally {
      setIsProbingOcr(false)
    }
  }

  const addGlossaryDraft = () => {
    if (!newSrcTerm.trim() || !newDstTerm.trim()) return
    setGlossaryDrafts((prev) => [
      ...prev,
      { source_term: newSrcTerm.trim(), target_term: newDstTerm.trim(), category: newTermCat },
    ])
    setNewSrcTerm('')
    setNewDstTerm('')
  }

  const workloadEstimate = useMemo(() => {
    if (!media) return null
    const chunkSec = Number(appSettings?.chunk_duration_seconds || 600)
    const dur = Math.max(1, media.duration_seconds)
    const hasValidTrack =
      typeof media.has_valid_subtitle_track === 'boolean'
        ? media.has_valid_subtitle_track
        : media.detected_case === 'CASE_A_SUBTITLE_TRACK'

    const effectiveMode =
      subtitleMode === 'auto'
        ? hasValidTrack
          ? 'extract_track'
          : media.has_burned_in_subtitles || media.detected_case === 'CASE_C_BURNED_IN_OCR'
            ? 'ocr_burned_in'
            : media.has_audio
              ? 'transcribe_audio'
              : 'ocr_burned_in'
        : subtitleMode

    const estChunks =
      effectiveMode === 'transcribe_audio' || effectiveMode === 'ocr_burned_in' || effectiveMode === 'ocr_plus_asr'
        ? Math.max(1, Math.ceil(dur / chunkSec))
        : 0
    const audioTokens =
      effectiveMode === 'transcribe_audio'
        ? Math.round(dur * 32)
        : effectiveMode === 'ocr_plus_asr'
          ? Math.round(
              (media.ocr_missing_intervals || []).reduce((acc, g) => acc + (g.duration_seconds || 0), 0) * 32
            )
          : 0
    return { effectiveMode, estChunks, audioTokens }
  }, [media, subtitleMode, appSettings])

  const validSubtitleTracks = useMemo(
    () => (media?.subtitle_tracks || []).filter((t) => t.is_text_based && (t.has_content ?? true)),
    [media]
  )
  const hasValidSubTrack = validSubtitleTracks.length > 0
  const hasPairedViAndOrig = useMemo(
    () =>
      validSubtitleTracks.some((t) => isVietnameseSubTrack(t)) &&
      validSubtitleTracks.some((t) => !isVietnameseSubTrack(t)),
    [validSubtitleTracks]
  )
  const selectedTrackObj = useMemo(
    () =>
      (media?.subtitle_tracks || []).find((t) => String(t.index) === String(selectedSubStream)) ||
      validSubtitleTracks[0] ||
      null,
    [media?.subtitle_tracks, selectedSubStream, validSubtitleTracks]
  )
  const isSelectedTrackVi = useMemo(
    () => (hasValidSubTrack && (hasPairedViAndOrig || isVietnameseSubTrack(selectedTrackObj))),
    [hasValidSubTrack, hasPairedViAndOrig, selectedTrackObj]
  )
  const ocrStatus = media?.ocr_status || (media?.has_burned_in_subtitles ? 'detected' : 'not_run')
  const ocrNeedsUncertainConfirm =
    subtitleMode === 'ocr_plus_asr' && Boolean(media?.ocr_uncertain_gaps)
  const ocrFailedBlock =
    (subtitleMode === 'ocr_burned_in' || subtitleMode === 'ocr_plus_asr') &&
    ocrStatus === 'failed'

  const handleStartProcessing = async () => {
    if (!project || !media) {
      setErrorMsg('Vui lòng nhập video trước khi bắt đầu xử lý.')
      return
    }
    if (ocrFailedBlock) {
      setErrorMsg(
        'OCR trích xuất chưa tạo được câu phụ đề nào. Vui lòng điều chỉnh vùng quét / FPS rồi bấm "Chạy lại OCR", hoặc chọn nguồn khác.'
      )
      return
    }
    if (ocrNeedsUncertainConfirm && !confirmFullAsrFallback) {
      setErrorMsg('Độ phủ OCR thấp — vui lòng tích xác nhận chạy ASR bổ sung trước khi tiếp tục.')
      return
    }
    setErrorMsg(null)
    setIsStarting(true)
    try {
      await api.updateProject(project.id, {
        name: projectName.trim() || project.name,
        description: projectDesc.trim() || null,
        source_language: sourceLanguage,
        target_language: targetLanguage,
        provider_mode: providerMode,
        translation_style: translationStyle,
        subtitle_mode: subtitleMode,
        context_summary: contextSummary.trim() || null,
      })

      for (const item of glossaryDrafts) {
        await api.addGlossary(project.id, item)
      }

      const customVocab = customVocabText
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)

      await api.startJob(project.id, {
        subtitle_mode: subtitleMode,
        provider_mode: providerMode,
        translation_style: translationStyle,
        source_language: sourceLanguage,
        target_language: targetLanguage,
        selected_audio_stream: selectedAudioStream ? Number(selectedAudioStream) : null,
        selected_subtitle_stream: selectedSubStream ? Number(selectedSubStream) : null,
        enable_ocr_fallback: enableOcrFallback || subtitleMode === 'ocr_burned_in' || subtitleMode === 'ocr_plus_asr',
        ocr_engine: ocrEngine,
        confirm_full_asr_fallback: confirmFullAsrFallback,
        custom_vocabulary: customVocab,
        translate_enabled: translateEnabled,
      })

      navigate(`/projects?id=${project.id}`)
    } catch (err) {
      setErrorMsg((err as Error).message)
    } finally {
      setIsStarting(false)
    }
  }

  return (
    <div className="mx-auto max-w-6xl space-y-6 p-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-white">Tạo dự án mới</h1>
        <p className="mt-1 text-sm text-slate-400">
          Nhập video từ máy tính hoặc URL hợp pháp, tự động phát hiện phụ đề có sẵn, và cấu hình quy trình dịch tiếng Việt.
        </p>
      </div>

      {errorMsg && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          {errorMsg}
        </div>
      )}

      {/* Bước 1: Thông tin & Nhập video */}
      <Card>
        <CardHeader className="flex flex-wrap items-center justify-between gap-3">
          <CardTitle>1. Nguồn video đầu vào</CardTitle>
          <div className="flex rounded-lg border border-[#2A3040] bg-[#0B0C10] p-1">
            <button
              type="button"
              onClick={() => setSourceTab('local')}
              className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                sourceTab === 'local' ? 'bg-[#315EFB] text-white' : 'text-slate-400 hover:text-white'
              }`}
            >
              <UploadCloud className="h-3.5 w-3.5" />
              Tải video từ máy tính
            </button>
            <button
              type="button"
              onClick={() => setSourceTab('url')}
              className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                sourceTab === 'url' ? 'bg-[#315EFB] text-white' : 'text-slate-400 hover:text-white'
              }`}
            >
              <Link2 className="h-3.5 w-3.5" />
              Nhập URL video
            </button>
          </div>
        </CardHeader>

        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div>
              <Label>Tên dự án</Label>
              <Input
                placeholder="Ví dụ: Bài giảng AI tập 1"
                value={projectName}
                onChange={(e) => setProjectName(e.target.value)}
              />
            </div>
            <div>
              <Label>Mô tả ngắn (tùy chọn)</Label>
              <Input
                placeholder="Ghi chú nội dung hoặc mục đích dự án"
                value={projectDesc}
                onChange={(e) => setProjectDesc(e.target.value)}
              />
            </div>
          </div>

          {sourceTab === 'local' ? (
            <div className="space-y-3 rounded-xl border border-dashed border-[#2C3244] bg-[#0E1016] p-5">
              <div className="flex flex-col items-center justify-center gap-2 text-center">
                <FileVideo className="h-8 w-8 text-[#7BA0FF]" />
                <p className="text-sm font-medium text-slate-200">
                  Hỗ trợ MP4, MKV, MOV, AVI, WEBM và các định dạng FFmpeg khác
                </p>
                <p className="text-xs text-slate-400">
                  Video dài được stream trực tiếp xuống ổ đĩa cục bộ, không tải toàn bộ vào RAM.
                </p>
                <input
                  type="file"
                  accept="video/*,.mkv,.mov,.avi,.webm,.mp4,.ts,.flv,.wmv"
                  onChange={(e) => {
                    const f = e.target.files?.[0] || null
                    setSelectedFile(f)
                    if (f) void handleLocalUpload(f)
                  }}
                  className="mt-2 block text-xs text-slate-300 file:mr-3 file:rounded-lg file:border-0 file:bg-[#1E2433] file:px-3 file:py-2 file:text-xs file:font-medium file:text-white hover:file:bg-[#2A3145]"
                />
              </div>

              {selectedFile && (
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#232734] bg-[#12141B] px-4 py-3 text-xs">
                  <div>
                    <span className="font-medium text-white">{selectedFile.name}</span>
                    <span className="ml-2 text-slate-400">({formatBytes(selectedFile.size)})</span>
                  </div>
                  <Button onClick={() => void handleLocalUpload()} disabled={isImporting || isProbingOcr} size="sm" variant="outline">
                    {isImporting
                      ? `Đang tải lên (${uploadProgress}%)...`
                      : isProbingOcr
                        ? 'Đang quét tìm chữ OCR (tự dừng khi thấy)...'
                        : 'Tải lại'}
                  </Button>
                </div>
              )}

              {isImporting && uploadProgress > 0 && <ProgressBar value={uploadProgress} />}
            </div>
          ) : (
            <div className="space-y-4 rounded-xl border border-[#232734] bg-[#0E1016] p-5">
              <div className="flex flex-col gap-3 sm:flex-row">
                <div className="flex-1">
                  <Label>Đường dẫn URL video (chỉ từ nguồn được phép truy cập, không vượt DRM)</Label>
                  <Input
                    placeholder="https://..."
                    value={videoUrl}
                    onChange={(e) => setVideoUrl(e.target.value)}
                  />
                </div>
                <div className="flex items-end">
                  <Button onClick={handleInspectUrl} disabled={isImporting} variant="secondary">
                    <Globe className="h-4 w-4" />
                    {isImporting && !inspectedUrl ? 'Đang kiểm tra...' : 'Kiểm tra thông tin URL'}
                  </Button>
                </div>
              </div>

              {inspectedUrl && !media && (
                <div className="space-y-3 rounded-lg border border-[#2B3143] bg-[#12141B] p-4">
                  <div className="flex flex-wrap items-start justify-between gap-4">
                    <div className="space-y-1">
                      <div className="text-sm font-semibold text-white">{inspectedUrl.title}</div>
                      <div className="flex flex-wrap gap-3 text-xs text-slate-400">
                        {inspectedUrl.uploader && <span>Kênh: {inspectedUrl.uploader}</span>}
                        {inspectedUrl.duration_seconds && (
                          <span>Thời lượng: {formatDurationHuman(inspectedUrl.duration_seconds)}</span>
                        )}
                        {inspectedUrl.estimated_size_bytes && (
                          <span>Ước tính: {formatBytes(inspectedUrl.estimated_size_bytes)}</span>
                        )}
                        {inspectedUrl.has_subtitles && (
                          <span>Có phụ đề gốc: {inspectedUrl.subtitle_languages.join(', ')}</span>
                        )}
                      </div>
                    </div>
                    <Badge tone="accent">{inspectedUrl.extractor || 'yt-dlp'}</Badge>
                  </div>

                  {inspectedUrl.formats.length > 0 && (
                    <div>
                      <Label>Chọn định dạng tải xuống</Label>
                      <Select value={selectedFormatId} onChange={(e) => setSelectedFormatId(e.target.value)}>
                        {inspectedUrl.formats.map((f) => (
                          <option key={f.format_id} value={f.format_id}>
                            {f.resolution || f.ext} ({f.ext}) — {f.note || f.format_id}{' '}
                            {f.filesize_bytes ? `[${formatBytes(f.filesize_bytes)}]` : ''}
                          </option>
                        ))}
                      </Select>
                    </div>
                  )}

                  <div className="flex items-center justify-between border-t border-[#232734] pt-3">
                    <span className="text-xs text-slate-400">
                      Hệ thống chỉ tải video sau khi bạn xác nhận bên phải.
                    </span>
                    <Button onClick={handleConfirmUrlDownload} disabled={isImporting}>
                      {isImporting ? 'Đang tải video về...' : 'Xác nhận tải video'}
                    </Button>
                  </div>
                </div>
              )}
            </div>
          )}

          {media && (
            <div className="space-y-4 rounded-xl border border-emerald-500/30 bg-emerald-500/5 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-sm font-medium text-emerald-300">
                  <CheckCircle2 className="h-4 w-4" />
                  <span>Đã phân tích media thành công: {media.original_filename}</span>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Badge
                    tone={
                      hasValidSubTrack
                        ? 'success'
                        : media.has_burned_in_subtitles
                          ? 'accent'
                          : 'warning'
                    }
                  >
                    {detectedCaseLabelVi(media.detected_case)}
                  </Badge>
                  {(!hasValidSubTrack || subtitleMode === 'ocr_burned_in' || subtitleMode === 'ocr_plus_asr') && (
                    <Button
                      type="button"
                      size="sm"
                      variant="secondary"
                      disabled={isProbingOcr}
                      onClick={() => handleScanBurnedIn(true)}
                    >
                      <RefreshCw className={`h-3.5 w-3.5 ${isProbingOcr ? 'animate-spin' : ''}`} />
                      {isProbingOcr ? 'Đang quét OCR...' : 'Quét phụ đề ghép cứng (OCR)'}
                    </Button>
                  )}
                </div>
              </div>

              {/* Trạng thái nguồn phụ đề rõ ràng trước khi dịch */}
              <div className="rounded-lg border border-[#252B3B] bg-[#0B0D13] p-3 text-xs space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-white">
                    {hasValidSubTrack
                      ? 'Trạng thái: Phụ đề có sẵn trong video (FFprobe + kiểm tra nội dung).'
                      : ocrStatus === 'extracted'
                        ? `Trạng thái: OCR đã trích xuất thành công ${media.ocr_segment_count || 0} câu phụ đề.`
                        : ocrStatus === 'detected' || media.has_burned_in_subtitles
                          ? 'Trạng thái: Đã phát hiện chữ ghép cứng trên khung hình — sẵn sàng cấu hình xử lý hoặc trích xuất chi tiết trong Quản lý dự án.'
                          : 'Trạng thái: Chưa phát hiện phụ đề sẵn hoặc chữ ghép cứng — đề xuất nhận diện giọng nói (ASR).'}
                  </span>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {!hasValidSubTrack && (
                      <Badge
                        tone={
                          ocrStatus === 'extracted'
                            ? 'success'
                            : ocrStatus === 'detected' || media.has_burned_in_subtitles
                              ? 'accent'
                              : 'neutral'
                        }
                      >
                        {ocrStatus === 'extracted'
                          ? `OCR đã trích xuất (${media.ocr_segment_count || 0} câu)`
                          : ocrStatus === 'detected' || media.has_burned_in_subtitles
                            ? 'Đã phát hiện có chữ trên video'
                            : 'OCR chưa phát hiện chữ'}
                      </Badge>
                    )}
                    {hasValidSubTrack && media.has_burned_in_subtitles && (
                      <Badge tone="warning">Phát hiện đồng thời Track nhúng &amp; Chữ ghép cứng</Badge>
                    )}
                  </div>
                </div>
                {media.subtitle_source_summary && (
                  <p className="text-slate-300">{media.subtitle_source_summary}</p>
                )}

                {media.subtitle_tracks.length > 0 && (
                  <div className="space-y-1.5 pt-1">
                    <div className="text-[11px] font-medium text-slate-400">
                      Danh sách Subtitle Track tìm thấy trong container:
                    </div>
                    <div className="grid grid-cols-1 gap-1.5 md:grid-cols-2">
                      {media.subtitle_tracks.map((t) => {
                        const isValid = t.is_text_based && (t.has_content ?? true)
                        return (
                          <div
                            key={t.index}
                            className={`flex items-start justify-between gap-2 rounded-md border px-2.5 py-2 ${
                              String(t.index) === selectedSubStream
                                ? 'border-[#315EFB] bg-[#315EFB]/10'
                                : 'border-[#222837] bg-[#12151E]'
                            }`}
                          >
                            <div className="min-w-0 space-y-0.5">
                              <div className="flex flex-wrap items-center gap-1.5 text-slate-200 font-medium">
                                <span>Track #{t.index}</span>
                                <Badge tone="neutral">{t.language || 'und'}</Badge>
                                <Badge tone="neutral">{(t.codec || 'unknown').toUpperCase()}</Badge>
                                {typeof t.cue_count === 'number' && (
                                  <span className="text-[11px] text-slate-400">{t.cue_count} câu</span>
                                )}
                              </div>
                              {t.title && <div className="text-[11px] text-slate-400 truncate">{t.title}</div>}
                              {t.sample_text && (
                                <div className="text-[11px] italic text-slate-400 truncate">
                                  Mẫu: &ldquo;{t.sample_text}&rdquo;
                                </div>
                              )}
                            </div>
                            <div className="shrink-0 flex flex-col items-end gap-1">
                              {!t.is_text_based ? (
                                <Badge tone="warning">Bitmap</Badge>
                              ) : isValid ? (
                                <Badge tone="success">Hợp lệ</Badge>
                              ) : (
                                <Badge tone="danger">Track rỗng</Badge>
                              )}
                              {isValid && (
                                <button
                                  type="button"
                                  onClick={() => {
                                    setSelectedSubStream(String(t.index))
                                    setSubtitleMode('extract_track')
                                    setShowOcrRoiPanel(false)
                                    setTranslateEnabled(!(hasPairedViAndOrig || isVietnameseSubTrack(t)))
                                  }}
                                  className="text-[11px] text-[#7BA0FF] hover:underline"
                                >
                                  Chọn track này
                                </button>
                              )}
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  </div>
                )}

                {media.burned_in_sample_texts && media.burned_in_sample_texts.length > 0 && subtitleMode !== 'transcribe_audio' && (
                  <div className="rounded-md border border-indigo-500/30 bg-indigo-500/10 p-2 text-[11px] text-indigo-200">
                    <span className="font-semibold">Mẫu chữ nhận diện được trên video: </span>
                    {media.burned_in_sample_texts.map((txt, idx) => (
                      <span key={idx} className="mr-2 inline-block rounded bg-black/30 px-1.5 py-0.5">
                        &ldquo;{txt}&rdquo;
                      </span>
                    ))}
                  </div>
                )}

                {project && (!hasValidSubTrack || subtitleMode === 'ocr_burned_in' || subtitleMode === 'ocr_plus_asr') && (
                  <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px] text-slate-300">
                    <span>
                      Vùng OCR hiện tại:{' '}
                      <strong className="text-white">
                        {media.ocr_roi_boxes && media.ocr_roi_boxes.length > 0
                          ? `${media.ocr_roi_boxes.length} vùng (${media.ocr_roi_boxes.map((b, i) => `#${i + 1}: ${Math.round(b.y * 100)}–${Math.round((b.y + b.h) * 100)}%`).join(', ')})`
                          : 'Tự động nhận diện (hoặc Đáy video)'}
                      </strong>
                    </span>
                    <button
                      type="button"
                      onClick={() => setShowOcrRoiPanel((v) => !v)}
                      className="rounded border border-[#2B3347] bg-[#141926] px-2.5 py-1 text-[11px] font-medium text-[#7BA0FF] hover:border-[#315EFB] hover:text-white"
                    >
                      {showOcrRoiPanel ? 'Ẩn chỉnh vùng OCR' : 'Chỉnh / Thêm / Xóa vùng OCR'}
                    </button>
                  </div>
                )}
              </div>

              <div className="grid grid-cols-2 gap-3 text-xs text-slate-300 sm:grid-cols-5">
                <div>
                  <span className="text-slate-500">Thời lượng:</span>{' '}
                  <strong className="text-white">{formatDurationHuman(media.duration_seconds)}</strong>
                </div>
                <div>
                  <span className="text-slate-500">Độ phân giải:</span>{' '}
                  <strong className="text-white">{media.width && media.height ? `${media.width}x${media.height}` : '—'}</strong>
                </div>
                <div>
                  <span className="text-slate-500">FPS / Codec:</span>{' '}
                  <strong className="text-white">{media.fps || '—'} / {media.video_codec || '—'}</strong>
                </div>
                <div>
                  <span className="text-slate-500">Track âm thanh:</span>{' '}
                  <strong className="text-white">{media.audio_tracks.length}</strong>
                </div>
                <div>
                  <span className="text-slate-500">Track phụ đề hợp lệ:</span>{' '}
                  <strong className="text-white">{validSubtitleTracks.length}/{media.subtitle_tracks.length}</strong>
                </div>
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Bước 2: Chọn nguồn & Bắt đầu xử lý */}
      <div ref={step2Ref}>
        <Card>
          <CardHeader className="flex flex-row items-center justify-between gap-3">
            <CardTitle>2. Chọn nguồn phụ đề &amp; Bắt đầu xử lý</CardTitle>
            <Button
              type="button"
              size="sm"
              variant="outline"
              onClick={() => setShowAdvancedStep2((v) => !v)}
            >
              {showAdvancedStep2 ? 'Thu gọn tùy chỉnh nâng cao' : 'Tùy chỉnh nâng cao (Ngôn ngữ · AI · Glossary)'}
            </Button>
          </CardHeader>
          <CardContent className="space-y-4">
            {media && (
              <div className="space-y-2">
                <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                  <button
                    type="button"
                    disabled={!hasValidSubTrack}
                    onClick={() => {
                      setSubtitleMode('extract_track')
                      setEnableOcrFallback(false)
                      setShowOcrRoiPanel(false)
                      if (hasPairedViAndOrig || isVietnameseSubTrack(selectedTrackObj)) {
                        setTranslateEnabled(false)
                      }
                    }}
                    className={`flex items-start gap-3 rounded-xl border p-3 text-left transition ${
                      subtitleMode === 'extract_track'
                        ? 'border-[#315EFB] bg-[#315EFB]/15'
                        : 'border-[#252B3B] bg-[#0E1016] hover:border-slate-600'
                    } disabled:opacity-45 disabled:cursor-not-allowed`}
                  >
                    <Subtitles className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
                    <div className="text-xs">
                      <div className="flex flex-wrap items-center gap-1.5 font-semibold text-white">
                        <span>A. Phụ đề có sẵn</span>
                        {hasValidSubTrack && <Badge tone="success">Đề xuất</Badge>}
                      </div>
                      <div className="mt-0.5 text-[11px] text-slate-400">
                        {hasValidSubTrack
                          ? `Lấy từ ${validSubtitleTracks.length} track có sẵn trong video.`
                          : 'Không có subtitle track văn bản.'}
                      </div>
                    </div>
                  </button>

                  <button
                    type="button"
                    onClick={() => {
                      setSubtitleMode('ocr_burned_in')
                      setEnableOcrFallback(true)
                    }}
                    className={`flex items-start gap-3 rounded-xl border p-3 text-left transition ${
                      subtitleMode === 'ocr_burned_in'
                        ? 'border-[#315EFB] bg-[#315EFB]/15'
                        : 'border-[#252B3B] bg-[#0E1016] hover:border-slate-600'
                    }`}
                  >
                    <ScanText className="mt-0.5 h-4 w-4 shrink-0 text-indigo-400" />
                    <div className="text-xs">
                      <div className="flex flex-wrap items-center gap-1.5 font-semibold text-white">
                        <span>B. Quét chữ trên video (OCR)</span>
                        {!hasValidSubTrack && media.has_burned_in_subtitles && (
                          <Badge tone="accent">Đề xuất</Badge>
                        )}
                      </div>
                      <div className="mt-0.5 text-[11px] text-slate-400">
                        {media.has_burned_in_subtitles
                          ? 'Đã thấy chữ in cứng trên hình.'
                          : 'Dùng nếu video có chữ in trực tiếp lên hình.'}
                      </div>
                    </div>
                  </button>

                  <button
                    type="button"
                    disabled={!media.has_audio}
                    onClick={() => {
                      setSubtitleMode('transcribe_audio')
                      setEnableOcrFallback(false)
                      setShowOcrRoiPanel(false)
                    }}
                    className={`flex items-start gap-3 rounded-xl border p-3 text-left transition ${
                      subtitleMode === 'transcribe_audio'
                        ? 'border-[#315EFB] bg-[#315EFB]/15'
                        : 'border-[#252B3B] bg-[#0E1016] hover:border-slate-600'
                    } disabled:opacity-45 disabled:cursor-not-allowed`}
                  >
                    <Mic className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                    <div className="text-xs">
                      <div className="flex flex-wrap items-center gap-1.5 font-semibold text-white">
                        <span>C. Nhận diện giọng nói (ASR)</span>
                        {!hasValidSubTrack && !media.has_burned_in_subtitles && media.has_audio && (
                          <Badge tone="warning">Đề xuất</Badge>
                        )}
                      </div>
                      <div className="mt-0.5 text-[11px] text-slate-400">
                        {media.has_audio
                          ? 'Tách lời thoại trực tiếp từ âm thanh (bỏ qua OCR).'
                          : 'Video không có track âm thanh.'}
                      </div>
                    </div>
                  </button>
                </div>

                {media.has_audio && media.has_burned_in_subtitles && (
                  <button
                    type="button"
                    onClick={() => {
                      setSubtitleMode('ocr_plus_asr')
                      setEnableOcrFallback(true)
                    }}
                    className={`flex w-full items-start justify-between gap-3 rounded-xl border p-2.5 text-left transition ${
                      subtitleMode === 'ocr_plus_asr'
                        ? 'border-[#315EFB] bg-[#315EFB]/15'
                        : 'border-[#252B3B] bg-[#0E1016] hover:border-slate-600'
                    }`}
                  >
                    <div className="flex items-start gap-2.5 text-xs">
                      <Sparkles className="mt-0.5 h-4 w-4 shrink-0 text-cyan-400" />
                      <div>
                        <span className="font-semibold text-white">D. Kết hợp OCR + Nhận diện giọng nói ở khoảng thiếu</span>
                        <span className="ml-2 text-[11px] text-slate-400">
                          Giữ phụ đề OCR chính và tự bổ sung ASR nếu có đoạn trống.
                        </span>
                      </div>
                    </div>
                  </button>
                )}

                {project && (showOcrRoiPanel || subtitleMode === 'ocr_burned_in' || subtitleMode === 'ocr_plus_asr') && (
                  <div className="rounded-xl border border-[#262E42] bg-[#0C0F17] p-3">
                    <div className="mb-2 flex items-center justify-between gap-2 text-xs">
                      <span className="flex items-center gap-1.5 font-semibold text-white">
                        <ScanText className="h-3.5 w-3.5 text-indigo-400" />
                        Chỉnh vùng quét chữ OCR (áp dụng ngay khi bắt đầu xử lý)
                      </span>
                    </div>
                    <OcrRoiSelector
                      projectId={project.id}
                      media={media}
                      defaultBottomRatio={appSettings?.ocr_roi_bottom_ratio ?? 0.28}
                      onMediaUpdated={(nextMedia) => setMedia(nextMedia)}
                      compact
                    />
                  </div>
                )}
              </div>
            )}

            {/* Thanh chọn chế độ dịch & nút Bắt đầu duy nhất */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#2A3245] bg-[#0E1016] px-4 py-3 text-xs">
              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setTranslateEnabled(true)}
                    className={`rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                      translateEnabled
                        ? 'border-[#315EFB] bg-[#315EFB]/20 text-white'
                        : 'border-[#252B3B] bg-[#0B0C10] text-slate-400 hover:text-white'
                    }`}
                  >
                    Tạo phụ đề + Dịch tiếng Việt (Gemini)
                  </button>
                  <button
                    type="button"
                    onClick={() => setTranslateEnabled(false)}
                    className={`rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                      !translateEnabled
                        ? 'border-amber-400 bg-amber-500/20 text-amber-100'
                        : 'border-[#252B3B] bg-[#0B0C10] text-slate-400 hover:text-white'
                    }`}
                  >
                    {isSelectedTrackVi && (subtitleMode === 'extract_track' || subtitleMode === 'auto')
                      ? 'Dùng phụ đề Tiếng Việt có sẵn (Không cần dịch)'
                      : 'Chỉ tạo phụ đề gốc (Không dịch)'}
                  </button>
                </div>
                <div className="text-[11px] text-slate-400">
                  {isSelectedTrackVi && (subtitleMode === 'extract_track' || subtitleMode === 'auto') && !translateEnabled
                    ? hasPairedViAndOrig
                      ? 'Đã tìm thấy cả Track gốc & Tiếng Việt trong video — tự động ghép đủ 2 cột và bỏ qua bước dịch AI.'
                      : 'Track phụ đề có sẵn đã là Tiếng Việt — tự động xếp sang cột Tiếng Việt (bên phải) và bỏ qua bước dịch AI.'
                    : `Ngôn ngữ: ${sourceLanguage === 'auto' ? 'Tự động' : sourceLanguage} → ${translateEnabled ? 'Tiếng Việt' : 'Giữ nguyên bản gốc'} • AI: Gemini API (Dịch trực tiếp)`}
                </div>
              </div>
              <Button
                size="lg"
                disabled={!media || isStarting || isProbingOcr || ocrFailedBlock || (ocrNeedsUncertainConfirm && !confirmFullAsrFallback)}
                onClick={handleStartProcessing}
              >
                <Sparkles className="h-4 w-4" />
                {isStarting
                  ? 'Đang khởi tạo pipeline...'
                  : isProbingOcr
                    ? 'Đang kiểm tra video...'
                    : translateEnabled
                      ? 'Bắt đầu xử lý ngay'
                      : isSelectedTrackVi && (subtitleMode === 'extract_track' || subtitleMode === 'auto')
                        ? 'Tách phụ đề có sẵn ngay'
                        : 'Chỉ tạo phụ đề gốc'}
              </Button>
            </div>

            {showAdvancedStep2 && (
              <div className="space-y-4 border-t border-[#232734] pt-4">
                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  <div>
                    <Label>Ngôn ngữ gốc trong video</Label>
                    <Select value={sourceLanguage} onChange={(e) => setSourceLanguage(e.target.value)}>
                      <option value="auto">Tự động nhận diện (Auto Detect)</option>
                      <option value="en">Tiếng Anh (English)</option>
                      <option value="zh">Tiếng Trung (Chinese)</option>
                      <option value="ja">Tiếng Nhật (Japanese)</option>
                      <option value="ko">Tiếng Hàn (Korean)</option>
                      <option value="fr">Tiếng Pháp (French)</option>
                      <option value="de">Tiếng Đức (German)</option>
                      <option value="es">Tiếng Tây Ban Nha (Spanish)</option>
                      <option value="th">Tiếng Thái (Thai)</option>
                    </Select>
                  </div>

                  <div>
                    <Label>Ngôn ngữ đích</Label>
                    <Select value={targetLanguage} onChange={(e) => setTargetLanguage(e.target.value)}>
                      <option value="vi">Tiếng Việt (Vietnamese)</option>
                    </Select>
                  </div>
                </div>

          {media && media.subtitle_tracks.length > 0 && (subtitleMode === 'auto' || subtitleMode === 'extract_track') && (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div>
                <Label>Chọn Subtitle Track cần trích xuất</Label>
                <Select
                  value={selectedSubStream}
                  onChange={(e) => {
                    const val = e.target.value
                    setSelectedSubStream(val)
                    const chosen = (media?.subtitle_tracks || []).find((t) => String(t.index) === String(val))
                    setTranslateEnabled(!(hasPairedViAndOrig || isVietnameseSubTrack(chosen)))
                  }}
                >
                  {media.subtitle_tracks.map((t) => (
                    <option key={t.index} value={t.index}>
                      Track #{t.index} — {t.language || 'und'} ({t.codec})
                      {typeof t.cue_count === 'number' ? ` [${t.cue_count} câu]` : ''}
                      {t.title ? ` - ${t.title}` : ''}
                      {!t.is_text_based ? ' [Bitmap]' : t.has_content === false ? ' [Rỗng]' : ''}
                    </option>
                  ))}
                </Select>
              </div>
            </div>
          )}

          {media && media.audio_tracks.length > 1 && (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div>
                <Label>Chọn Audio Track để nhận diện lời thoại</Label>
                <Select value={selectedAudioStream} onChange={(e) => setSelectedAudioStream(e.target.value)}>
                  {media.audio_tracks.map((t) => (
                    <option key={t.index} value={t.index}>
                      Audio #{t.index} — {t.language || 'unknown'} ({t.codec}, {t.channels || 2}ch) {t.title || ''}
                    </option>
                  ))}
                </Select>
              </div>
            </div>
          )}

          {(subtitleMode === 'ocr_burned_in' || media?.detected_case === 'CASE_D_SILENT_VIDEO') && (
            <div className="grid grid-cols-1 gap-4 rounded-lg border border-[#282E3F] bg-[#0E1016] p-4 md:grid-cols-2">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <div className="text-xs font-medium text-white">Bật OCR cho video không có âm thanh / chữ in hình</div>
                  <div className="text-[11px] text-slate-400">Quét vùng đáy khung hình để tách phụ đề hardsub.</div>
                </div>
                <Switch checked={enableOcrFallback || subtitleMode === 'ocr_burned_in'} onChange={setEnableOcrFallback} />
              </div>
              <div>
                <Label>Engine OCR</Label>
                <Select value={ocrEngine} onChange={(e) => setOcrEngine(e.target.value as any)}>
                  <option value="auto">Tự động (RapidOCR CPU cục bộ)</option>
                  <option value="rapidocr">RapidOCR cục bộ (Nhanh, miễn phí)</option>
                  <option value="gemini_vision">Gemini Vision OCR (Chính xác cao với chữ nghệ thuật)</option>
                </Select>
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div>
              <Label>Phong cách dịch tiếng Việt</Label>
              <Select
                value={translationStyle}
                onChange={(e) => {
                  styleTouchedRef.current = true
                  setTranslationStyle(e.target.value)
                }}
              >
                <option value="natural">Tự nhiên theo ngữ cảnh — Natural Contextual (Mặc định)</option>
                <option value="movie_tv">Phim ảnh / Truyền hình</option>
                <option value="documentary">Phim tài liệu / Thuyết minh</option>
                <option value="educational">Giáo dục / Giảng dạy</option>
                <option value="technical">Kỹ thuật / Chuyên ngành</option>
                <option value="formal">Trang trọng / Hội nghị</option>
                <option value="casual">Thân mật / Đời thường</option>
              </Select>
            </div>

            <div className="flex items-end">
              <div className="w-full rounded-lg border border-[#232734] bg-[#0E1016] px-3 py-2 text-xs text-slate-300">
                Natural Contextual: Dịch tự nhiên theo ngữ cảnh &amp; cảm xúc (được dịch thoát ý, không thoát nghĩa), 1 lượt theo model AI đã chọn.
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div>
              <Label>Ngữ cảnh chung của video (giúp dịch đúng mạch &amp; xưng hô)</Label>
              <Textarea
                rows={3}
                placeholder="Ví dụ: Phim tài liệu về trí tuệ nhân tạo, người dẫn xưng 'tôi' và gọi khán giả là 'các bạn'..."
                value={contextSummary}
                onChange={(e) => setContextSummary(e.target.value)}
              />
            </div>
            <div>
              <Label>Từ vựng chuyên ngành / Tên riêng ưu tiên nhận diện (phân cách bằng dấu phẩy)</Label>
              <Textarea
                rows={3}
                placeholder="Ví dụ: Kubernetes, Transformer, Nguyễn Văn A, PyTorch"
                value={customVocabText}
                onChange={(e) => setCustomVocabText(e.target.value)}
              />
            </div>
          </div>

          {/* Từ điển thuật ngữ (Glossary) */}
          <div className="space-y-3 rounded-xl border border-[#232734] bg-[#0E1016] p-4">
            <div className="flex items-center justify-between">
              <div className="text-xs font-semibold text-slate-200">Từ điển thuật ngữ &amp; Tên nhân vật (Glossary)</div>
              <span className="text-[11px] text-slate-500">Đảm bảo nhất quán xuyên suốt video dài</span>
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-4">
              <Input
                placeholder="Từ gốc (VD: Dr. Strange)"
                value={newSrcTerm}
                onChange={(e) => setNewSrcTerm(e.target.value)}
              />
              <Input
                placeholder="Bản dịch cố định (VD: Bác sĩ Strange)"
                value={newDstTerm}
                onChange={(e) => setNewDstTerm(e.target.value)}
              />
              <Select value={newTermCat} onChange={(e) => setNewTermCat(e.target.value)}>
                <option value="character">Nhân vật</option>
                <option value="term">Thuật ngữ</option>
                <option value="place">Địa danh</option>
                <option value="style_note">Quy tắc xưng hô</option>
              </Select>
              <Button type="button" variant="secondary" onClick={addGlossaryDraft}>
                <Plus className="h-3.5 w-3.5" />
                Thêm vào từ điển
              </Button>
            </div>
            {glossaryDrafts.length > 0 && (
              <div className="flex flex-wrap gap-2 pt-1">
                {glossaryDrafts.map((g, i) => (
                  <div
                    key={`${g.source_term}-${i}`}
                    className="flex items-center gap-2 rounded-md border border-[#2A3040] bg-[#12141B] px-2.5 py-1 text-xs"
                  >
                    <span className="text-slate-300">{g.source_term}</span>
                    <span className="text-slate-500">→</span>
                    <span className="font-medium text-[#7BA0FF]">{g.target_term}</span>
                    <button
                      type="button"
                      onClick={() => setGlossaryDrafts((prev) => prev.filter((_, idx) => idx !== i))}
                      className="text-slate-500 hover:text-rose-400"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          {workloadEstimate && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-[#315EFB]/30 bg-[#315EFB]/10 px-4 py-3 text-xs">
                <div className="flex items-center gap-2 text-slate-200">
                  <Info className="h-4 w-4 text-[#7BA0FF]" />
                  <span>
                    Ước lượng khối lượng xử lý:{' '}
                    {workloadEstimate.effectiveMode === 'extract_track'
                      ? 'Trích xuất trực tiếp từ track phụ đề có sẵn (giữ nguyên timestamp gốc, không chạy ASR).'
                      : workloadEstimate.effectiveMode === 'ocr_plus_asr'
                        ? `Giữ nguồn OCR chính + ASR bổ sung ${(media?.ocr_missing_intervals || []).length} khoảng thiếu (~${workloadEstimate.audioTokens.toLocaleString('vi-VN')} audio tokens).`
                        : workloadEstimate.effectiveMode === 'ocr_burned_in'
                          ? `Quét OCR khung hình cục bộ (${workloadEstimate.estChunks} phân đoạn checkpoint) + dịch ngữ cảnh theo batch.`
                          : `Không có phụ đề sẵn → Chia thành ~${workloadEstimate.estChunks} đoạn audio (chunks), ước tính ~${workloadEstimate.audioTokens.toLocaleString('vi-VN')} audio input tokens.`}
                  </span>
                </div>
                {!providersStatus?.gemini?.key_status?.configured && (
                  <Badge tone="warning">Chưa nhập Gemini API Key — vào Nhà cung cấp AI để cấu hình</Badge>
                )}
              </div>

              {ocrNeedsUncertainConfirm && (
                <label className="flex cursor-pointer items-start gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs">
                  <input
                    type="checkbox"
                    checked={confirmFullAsrFallback}
                    onChange={(e) => setConfirmFullAsrFallback(e.target.checked)}
                    className="mt-0.5 h-4 w-4 rounded border-amber-500 bg-[#12151E]"
                  />
                  <span className="text-amber-200">
                    Độ phủ OCR hiện thấp hoặc chưa xác định rõ khoảng thiếu — xác nhận cho phép chạy ASR bổ sung toàn phần nếu cần.
                  </span>
                </label>
              )}

              {ocrFailedBlock && (
                <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
                  <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
                  <span>
                    OCR trích xuất ra 0 câu phụ đề. Bạn có thể chuyển sang chọn C. Nhận diện giọng nói (ASR) ở trên hoặc chỉnh vùng OCR trong Quản lý dự án.
                  </span>
                </div>
              )}
            </div>
          )}

              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
