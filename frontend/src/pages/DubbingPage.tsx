import React, { useEffect, useMemo, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle,
  AudioWaveform,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  Film,
  Library,
  Mic,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Sliders,
  Sparkles,
  Square,
  Users,
  Volume2,
  Wand2,
} from 'lucide-react'
import {
  AiVoiceMappingItem,
  api,
  DubbingJob,
  DubbingProjectState,
  DubbingSegment,
  DubbingSpeaker,
  ProjectSummary,
  TTSVoiceProfile,
} from '../lib/api'
import { formatTimecode } from '../lib/utils'
import { LocalTtsManagerCard } from '../components/dubbing/LocalTtsManagerCard'
import { VoiceCloneModal } from '../components/dubbing/VoiceCloneModal'
import { VoiceLibraryModal } from '../components/dubbing/VoiceLibraryModal'
import { Badge, Button, Card, CardContent, CardHeader, CardTitle, Input, Label, ProgressBar, Select, Switch } from '../components/ui/primitives'

const SEG_BADGE_TONE: Record<string, 'neutral' | 'accent' | 'success' | 'warning' | 'danger'> = {
  SYNCED: 'success',
  COMPLETED: 'success',
  CACHED: 'accent',
  PROCESSING: 'warning',
  PENDING: 'neutral',
  FAILED: 'danger',
  SKIPPED: 'neutral',
}

export function DubbingPage() {
  const { projectId: routeProjectId } = useParams()
  const navigate = useNavigate()
  const qc = useQueryClient()

  const { data: projects = [] } = useQuery({
    queryKey: ['projects'],
    queryFn: api.listProjects,
  })
  const activeProjectId = routeProjectId || projects[0]?.id || ''
  const activeProject: ProjectSummary | undefined = projects.find((p) => p.id === activeProjectId)

  const { data: enginesData, refetch: refetchEngines } = useQuery({
    queryKey: ['dubbing-engines'],
    queryFn: api.getDubbingEngines,
  })
  const { data: enginesStatusData, refetch: refetchEnginesStatus } = useQuery({
    queryKey: ['dubbing-engines-status'],
    queryFn: api.getDubbingEnginesStatus,
    refetchInterval: 8000,
  })
  const { data: workerWrap, refetch: refetchWorker } = useQuery({
    queryKey: ['dubbing-worker-status'],
    queryFn: api.getDubbingWorkerStatus,
    refetchInterval: 4000,
  })

  const { data: dubState, isLoading: dubLoading, refetch: refetchDubState } = useQuery<DubbingProjectState>({
    queryKey: ['dubbing-project', activeProjectId],
    queryFn: () => api.getProjectDubbing(activeProjectId),
    enabled: Boolean(activeProjectId),
  })

  const dp = dubState?.dubbing_project
  const activeProvider = dp?.provider || enginesData?.default_engine || 'vieneu'
  const activePrecision = dp?.model_id?.includes('fp32') ? 'fp32' : 'int8'
  const activeEngineMeta = useMemo(
    () => (enginesData?.engines || []).find((e: any) => e.engine_id === activeProvider),
    [enginesData, activeProvider]
  )

  const { data: voicesRes, refetch: refetchVoices } = useQuery({
    queryKey: ['dubbing-voices', activeProvider, activeProjectId],
    queryFn: () => api.listDubbingVoices({ provider_id: activeProvider, project_id: activeProjectId }),
    enabled: Boolean(activeProjectId),
  })

  const [activeJob, setActiveJob] = useState<DubbingJob | null>(null)
  const [cloneModalOpen, setCloneModalOpen] = useState(false)
  const [voiceLibraryOpen, setVoiceLibraryOpen] = useState(false)
  const [voiceAdvancedOpen, setVoiceAdvancedOpen] = useState(false)
  const [previewAudioUrl, setPreviewAudioUrl] = useState<string | null>(null)
  const [previewLabel, setPreviewLabel] = useState<string>('')
  const [statusNotice, setStatusNotice] = useState<string | null>(null)
  const [errorNotice, setErrorNotice] = useState<string | null>(null)
  const [exportFormat, setExportFormat] = useState<'mp4' | 'wav' | 'm4a' | 'mp3'>('mp4')
  const [keepOriginalTrack, setKeepOriginalTrack] = useState(false)
  const [includeSubtitles, setIncludeSubtitles] = useState<'none' | 'soft' | 'burn_in'>('none')
  const [subtitleContentMode, setSubtitleContentMode] = useState<'vietnamese' | 'bilingual' | 'original'>('vietnamese')
  const [separateSpeakersOnAi, setSeparateSpeakersOnAi] = useState(true)
  const [aiMappings, setAiMappings] = useState<AiVoiceMappingItem[]>([])
  const [aiSourceInfo, setAiSourceInfo] = useState<{ source: string; warning?: string | null; diarization?: any } | null>(null)
  const [speakerNoteDrafts, setSpeakerNoteDrafts] = useState<Record<string, string>>({})
  const [exportResult, setExportResult] = useState<any>(null)
  const [playingSegId, setPlayingSegId] = useState<string | null>(null)

  useEffect(() => {
    if (dubState?.latest_job) {
      setActiveJob(dubState.latest_job)
    }
  }, [dubState?.latest_job?.id, dubState?.latest_job?.state])

  // Subscribe to SSE for active dubbing job
  useEffect(() => {
    if (!activeJob?.id) return
    if (['COMPLETED', 'FAILED', 'CANCELLED'].includes(activeJob.state)) return

    const es = new EventSource(`/api/dubbing/jobs/${activeJob.id}/events`)
    const onMsg = (ev: MessageEvent) => {
      try {
        const data = JSON.parse(ev.data)
        setActiveJob((prev) => ({ ...(prev || {}), ...data }))
        refetchDubState()
        if (['COMPLETED', 'FAILED', 'CANCELLED'].includes(data.state)) {
          es.close()
        }
      } catch {
        // ignore ping
      }
    }
    es.addEventListener('dubbing_snapshot', onMsg)
    es.addEventListener('dubbing_progress', onMsg)
    return () => es.close()
  }, [activeJob?.id, activeJob?.state, refetchDubState])

  const refreshAll = () => {
    refetchEngines()
    refetchEnginesStatus()
    refetchWorker()
    refetchDubState()
    refetchVoices()
  }

  const updateSettingsMut = useMutation({
    mutationFn: (body: Record<string, unknown>) => api.updateProjectDubbingSettings(activeProjectId, body),
    onSuccess: (next) => {
      qc.setQueryData(['dubbing-project', activeProjectId], next)
      setErrorNotice(null)
    },
    onError: (err: any) => setErrorNotice(err?.message || 'Không thể cập nhật cấu hình.'),
  })

  const previewVoiceMut = useMutation({
    mutationFn: (v: { provider_id: string; voice_id: string; label?: string }) =>
      api.previewDubbingVoice({
        provider_id: 'vieneu',
        voice_id: v.voice_id,
        project_id: activeProjectId,
        precision: activePrecision,
      }),
    onSuccess: (res, vars) => {
      setErrorNotice(null)
      if (res?.preview_url) {
        setPreviewAudioUrl(`${res.preview_url}?t=${Date.now()}`)
        setPreviewLabel(`${vars.label || vars.voice_id} (${vars.provider_id})`)
      }
    },
    onError: (err: any) => setErrorNotice(err?.message || 'Không tạo được audio nghe thử.'),
  })

  const generateMut = useMutation({
    mutationFn: (opts?: { segment_ids?: string[]; speaker_key?: string; force_regenerate?: boolean }) =>
      api.generateProjectDubbing(activeProjectId, opts),
    onSuccess: (job) => {
      setErrorNotice(null)
      setActiveJob(job)
      setStatusNotice('Đã bắt đầu tác vụ Local TTS trên CPU.')
      refetchDubState()
    },
    onError: (err: any) => setErrorNotice(err?.message || 'Không thể khởi chạy Local TTS.'),
  })

  const mixMut = useMutation({
    mutationFn: () => api.mixProjectDubbing(activeProjectId),
    onSuccess: (job) => {
      setErrorNotice(null)
      setActiveJob(job)
      setStatusNotice('Đang đồng bộ và trộn audio FFmpeg...')
      refetchDubState()
    },
    onError: (err: any) => setErrorNotice(err?.message || 'Lỗi trộn audio.'),
  })

  const exportMut = useMutation({
    mutationFn: () =>
      api.exportProjectDubbing(activeProjectId, {
        format: exportFormat,
        keep_original_audio_track: keepOriginalTrack,
        include_subtitles: exportFormat === 'mp4' ? includeSubtitles : 'none',
        subtitle_content_mode: subtitleContentMode,
      }),
    onSuccess: (res) => {
      setErrorNotice(null)
      setExportResult(res)
      setStatusNotice(`Đã xuất thành công file ${res.filename}!`)
    },
    onError: (err: any) => setErrorNotice(err?.message || 'Lỗi xuất file lồng tiếng.'),
  })

  const aiSmartMapMut = useMutation({
    mutationFn: (forceRefresh?: boolean) =>
      api.aiSmartMapDubbingVoices(activeProjectId, {
        separate_speakers: separateSpeakersOnAi,
        force_refresh: Boolean(forceRefresh),
      }),
    onSuccess: (res) => {
      setErrorNotice(null)
      setAiMappings(res.mappings || [])
      setAiSourceInfo({ source: res.source, warning: res.warning, diarization: res.diarization })
      qc.setQueryData(['dubbing-project', activeProjectId], res.state)
      const diarizeTxt =
        res.diarization?.diarized && Array.isArray(res.diarization.speakers_detected)
          ? ` Đã tách ${res.diarization.speakers_detected.length} người nói từ audio (Transcription).`
          : ''
      setStatusNotice(
        (res.warning || `AI đã đề xuất giọng phù hợp cho ${(res.mappings || []).length} nhân vật.${diarizeTxt}`)
      )
    },
    onError: (err: any) => setErrorNotice(err?.message || 'Không thể chạy AI chọn giọng.'),
  })

  const applyAiMapMut = useMutation({
    mutationFn: (payload: { mappings: AiVoiceMappingItem[]; overwrite_manual?: boolean }) =>
      api.applyAiSmartDubbingMap(activeProjectId, payload),
    onSuccess: (res) => {
      setErrorNotice(null)
      qc.setQueryData(['dubbing-project', activeProjectId], res.state)
      const skipped = (res.skipped_manual_speakers || []).length
      setStatusNotice(
        `Đã áp dụng đề xuất AI cho ${res.applied_speakers.length} nhân vật.` +
          (skipped > 0 ? ` (Giữ nguyên ${skipped} nhân vật đã chỉnh tay).` : '')
      )
    },
    onError: (err: any) => setErrorNotice(err?.message || 'Không thể áp dụng đề xuất AI.'),
  })

  const assignSpeakerMut = useMutation({
    mutationFn: ({ speakerId, body }: { speakerId: string; body: Record<string, unknown> }) =>
      api.assignSpeakerVoice(speakerId, body),
    onSuccess: (res) => {
      setErrorNotice(null)
      if (res?.warning) {
        setStatusNotice(res.warning)
      }
      refetchDubState()
    },
    onError: (err: any) => setErrorNotice(err?.message || 'Không thể gán giọng cho nhân vật.'),
  })

  const voices: TTSVoiceProfile[] = voicesRes?.voices || []
  const counts = dubState?.counts || { total: 0, pending: 0, processing: 0, completed: 0, failed: 0, cached: 0, skipped: 0 }
  const mixSettings = dp?.mix_settings || {}
  const audioTracks = activeProject?.media?.audio_tracks || []

  const handleClearProjectCache = async () => {
    if (!activeProjectId) return
    if (!window.confirm('Xóa toàn bộ audio WAV cache của dự án này? Phụ đề và model weights vẫn được giữ nguyên.')) return
    await api.clearDubbingCache(activeProjectId)
    refreshAll()
    setStatusNotice('Đã xóa TTS audio cache của dự án.')
  }

  return (
    <div className="mx-auto max-w-7xl space-y-5 p-6">
      {/* Header & Project Selector */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-white flex items-center gap-2.5">
            <Mic className="h-6 w-6 text-[#315EFB]" />
            Local TTS Manager &amp; Lồng tiếng (CPU-Only)
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Miễn phí, chạy trực tiếp trên CPU với ONNX Runtime, giữ nguyên video và đồng bộ phụ đề.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Select
            className="w-72"
            value={activeProjectId}
            onChange={(e) => {
              if (e.target.value) navigate(`/dubbing/${e.target.value}`)
            }}
          >
            {projects.length === 0 && <option value="">Chưa có dự án nào</option>}
            {projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name} ({p.segment_count} câu)
              </option>
            ))}
          </Select>

          {activeProjectId && (
            <Button
              variant="secondary"
              onClick={async () => {
                await api.syncProjectDubbing(activeProjectId)
                refreshAll()
                setStatusNotice('Đã đồng bộ lại danh sách câu phụ đề mới nhất từ Subtitle Editor.')
              }}
            >
              <RefreshCw className="h-4 w-4" /> Đồng bộ phụ đề
            </Button>
          )}
        </div>
      </div>

      {errorNotice && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">{errorNotice}</div>
      )}
      {statusNotice && (
        <div className="rounded-lg border border-[#315EFB]/40 bg-[#315EFB]/10 p-3 text-xs text-slate-100">{statusNotice}</div>
      )}

      {dp?.legacy_gemini_migrated && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3.5 text-xs text-amber-100">
          <div className="flex items-start gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400 mt-0.5" />
            <div>
              <strong>Phát hiện dữ liệu lồng tiếng Gemini cũ:</strong> Dự án này từng tạo một số đoạn bằng Gemini TTS trước đây và đã được chuyển sang Local TTS. Hãy bấm <strong>Tạo lại toàn bộ bằng Local TTS</strong> để đồng nhất giọng đọc.
            </div>
          </div>
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant="secondary"
              onClick={() => updateSettingsMut.mutate({ clear_legacy_warning: true })}
            >
              Ẩn thông báo
            </Button>
            <Button
              size="sm"
              onClick={() => {
                updateSettingsMut.mutate({ clear_legacy_warning: true })
                generateMut.mutate({ force_regenerate: true })
              }}
            >
              <RotateCcw className="h-3.5 w-3.5" /> Tạo lại toàn bộ bằng Local TTS
            </Button>
          </div>
        </div>
      )}

      {/* 1. Local TTS Status */}
      <LocalTtsManagerCard
        workerStatus={workerWrap?.worker}
        enginesData={enginesData}
        envData={enginesStatusData?.environment}
        activeProvider={activeProvider}
        activePrecision={activePrecision}
        projectCacheStats={dubState?.cache_stats}
        onClearProjectCache={activeProjectId ? handleClearProjectCache : undefined}
        onRefresh={refreshAll}
      />

      {!activeProjectId ? (
        <Card>
          <CardContent className="text-sm text-slate-400">
            Hãy tạo dự án và hoàn tất phụ đề tiếng Việt trước khi bắt đầu lồng tiếng Local TTS.
          </CardContent>
        </Card>
      ) : dubLoading ? (
        <Card>
          <CardContent className="text-sm text-slate-400">Đang tải dữ liệu lồng tiếng của dự án...</CardContent>
        </Card>
      ) : (
        <>
          {/* 2. Voice Configuration */}
          <Card>
            <CardHeader className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <Sliders className="h-4 w-4 text-[#7BA0FF]" />
                <CardTitle>2. Voice Configuration</CardTitle>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => setVoiceLibraryOpen(true)}
                >
                  <Library className="h-3.5 w-3.5 text-[#7BA0FF]" />
                  Quản lý thư viện giọng ({voices.length})
                </Button>
                <Button
                  size="sm"
                  onClick={() => setCloneModalOpen(true)}
                  disabled={!activeEngineMeta?.supports_local_wav_cloning}
                  title={
                    activeEngineMeta?.supports_local_wav_cloning
                      ? 'Clone giọng mới từ file WAV/MP3'
                      : 'Chuyển sang VieNeu-TTS để clone giọng từ WAV cục bộ'
                  }
                >
                  <Mic className="h-3.5 w-3.5" /> Clone giọng
                </Button>
              </div>
            </CardHeader>

            <CardContent className="space-y-4 text-xs">
              <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                <div>
                  <Label>Engine mặc định</Label>
                  <Select
                    value={activeProvider}
                    onChange={(e) => {
                      const nextEng = e.target.value
                      updateSettingsMut.mutate({
                        provider: nextEng,
                        precision: 'int8',
                        default_voice_id: 'Hải Đăng',
                      })
                    }}
                  >
                    {(enginesData?.engines || []).map((e: any) => (
                      <option key={e.engine_id} value={e.engine_id}>
                        {e.display_name} {e.is_default ? '— Mặc định' : ''}
                      </option>
                    ))}
                  </Select>
                </div>

                <div>
                  <Label>Giọng mặc định</Label>
                  <Select
                    value={dp?.default_voice_id || ''}
                    onChange={(e) => updateSettingsMut.mutate({ default_voice_id: e.target.value })}
                  >
                    {voices.map((v) => (
                      <option key={v.voice_id} value={v.voice_id}>
                        {v.voice_type === 'CLONED' ? '[Clone] ' : ''}
                        {v.display_name} {v.accent ? `(${v.accent})` : ''}
                      </option>
                    ))}
                  </Select>
                </div>

                <div>
                  <Label>Tốc độ đọc ({Number(dp?.default_speech_rate || 1).toFixed(2)}x)</Label>
                  <input
                    type="range"
                    min={0.8}
                    max={1.3}
                    step={0.05}
                    value={Number(dp?.default_speech_rate || 1.0)}
                    onChange={(e) => updateSettingsMut.mutate({ default_speech_rate: Number(e.target.value) })}
                    className="w-full accent-[#315EFB] mt-2 cursor-pointer"
                  />
                </div>
              </div>

              <div>
                <button
                  type="button"
                  onClick={() => setVoiceAdvancedOpen((v) => !v)}
                  className="inline-flex items-center gap-1.5 text-[11px] font-medium text-slate-400 hover:text-white cursor-pointer"
                >
                  {voiceAdvancedOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                  Cài đặt nâng cao (Quantization &amp; Biểu cảm thử nghiệm)
                </button>

                {voiceAdvancedOpen && (
                  <div className="mt-2.5 grid grid-cols-1 gap-3 rounded-xl border border-[#232734] bg-[#0B0C10] p-3 sm:grid-cols-2">
                    {activeEngineMeta?.supported_precisions?.length > 1 ? (
                      <div>
                        <Label>Độ chính xác ONNX (CPU)</Label>
                        <Select
                          value={activePrecision}
                          onChange={(e) => updateSettingsMut.mutate({ precision: e.target.value })}
                        >
                          <option value="int8">INT8 (Khuyến nghị — ~1.3 GB RAM)</option>
                          <option value="fp32">FP32 (Độ chính xác gốc — ~1.9 GB RAM)</option>
                        </Select>
                      </div>
                    ) : (
                      <div>
                        <Label>Độ chính xác ONNX</Label>
                        <Input value="FP32 (Cố định theo engine)" disabled />
                      </div>
                    )}

                    {activeEngineMeta?.supports_emotion_cues && (
                      <div>
                        <Label>Biểu cảm thử nghiệm (VieNeu v3 Turbo)</Label>
                        <Select
                          value={dp?.default_style || 'neutral'}
                          onChange={(e) => updateSettingsMut.mutate({ default_style: e.target.value })}
                        >
                          <option value="neutral">Tự nhiên theo giọng gốc (Mặc định)</option>
                          <option value="cười">Cười nhẹ ở đầu câu ([cười])</option>
                          <option value="thở dài">Thở dài biểu cảm ([thở dài])</option>
                          <option value="hắng giọng">Hắng giọng mở lời ([hắng giọng])</option>
                        </Select>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </CardContent>
          </Card>

          {/* 3. Speaker Mapping */}
          <Card>
            <CardHeader className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Users className="h-4 w-4 text-[#7BA0FF]" />
                <CardTitle>3. Speaker Mapping</CardTitle>
                {aiSourceInfo && (
                  <Badge tone={aiSourceInfo.source === 'gemini_ai' ? 'accent' : 'warning'}>
                    {aiSourceInfo.source === 'gemini_ai' ? 'Đề xuất từ Gemini AI' : 'Gợi ý cục bộ (Fallback)'}
                  </Badge>
                )}
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {activeProject?.media?.has_audio && (
                  <label className="inline-flex items-center gap-1.5 text-xs text-slate-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={separateSpeakersOnAi}
                      onChange={(e) => setSeparateSpeakersOnAi(e.target.checked)}
                      className="rounded border-[#232734] bg-[#0B0C10] accent-[#315EFB]"
                    />
                    Tách nhiều người nói (Transcription)
                  </label>
                )}
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={aiSmartMapMut.isPending}
                  onClick={() => aiSmartMapMut.mutate(false)}
                  title="Phân tích nhân vật bằng Gemini và chọn giọng phù hợp từ Voice Library"
                >
                  <Wand2 className="h-3.5 w-3.5 text-[#7BA0FF]" />
                  {aiSmartMapMut.isPending ? 'AI đang phân tích...' : 'AI chọn giọng'}
                </Button>
                {aiMappings.length > 0 && (
                  <Button
                    size="sm"
                    disabled={applyAiMapMut.isPending}
                    onClick={() => applyAiMapMut.mutate({ mappings: aiMappings, overwrite_manual: false })}
                    title="Áp dụng các giọng AI đề xuất (không ghi đè nhân vật đã chỉnh tay)"
                  >
                    <Sparkles className="h-3.5 w-3.5" />
                    Áp dụng tất cả đề xuất
                  </Button>
                )}
              </div>
            </CardHeader>

            <CardContent className="p-0 overflow-x-auto">
              {previewAudioUrl && (
                <div className="m-3 flex flex-wrap items-center gap-3 rounded-lg border border-[#315EFB]/35 bg-[#315EFB]/10 p-2.5 text-xs">
                  <span className="font-medium text-[#9BB7FF]">Đang nghe thử: {previewLabel}</span>
                  <audio autoPlay controls src={previewAudioUrl} className="h-8 flex-1 min-w-[220px]" />
                </div>
              )}

              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#232734] bg-[#0B0C10] text-slate-400">
                  <tr>
                    <th className="px-4 py-2.5 font-medium">Speaker &amp; Mô tả cho AI</th>
                    <th className="px-4 py-2.5 font-medium">Giọng đang chọn (Mặc định / Thủ công)</th>
                    <th className="px-4 py-2.5 font-medium">Đề xuất từ AI</th>
                    <th className="px-4 py-2.5 font-medium text-right">Preview &amp; Thao tác</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#232734]">
                  {(dubState?.speakers || []).map((sp: DubbingSpeaker) => {
                    const aiSug = aiMappings.find((m) => m.speaker_id === sp.speaker_key)
                    const noteVal = speakerNoteDrafts[sp.id] ?? (sp.notes || '')
                    return (
                      <tr key={sp.id} className="hover:bg-[#151822] align-top">
                        <td className="px-4 py-3 font-medium text-white space-y-1.5 min-w-[210px]">
                          <div className="flex items-center gap-2">
                            <span>{sp.display_name}</span>
                            <span className="font-mono text-[10px] text-slate-400">({sp.speech_rate.toFixed(2)}x)</span>
                          </div>
                          <Input
                            value={noteVal}
                            onChange={(e) => setSpeakerNoteDrafts((prev) => ({ ...prev, [sp.id]: e.target.value }))}
                            onBlur={() => {
                              if ((sp.notes || '') !== noteVal) {
                                assignSpeakerMut.mutate({ speakerId: sp.id, body: { notes: noteVal } })
                              }
                            }}
                            placeholder="Thêm mô tả (vd: nam trầm, MC, nhân vật chính...)"
                            className="h-7 text-[11px]"
                          />
                          {sp.voice_inconsistency_warning && (
                            <div className="text-[11px] text-amber-300 flex items-center gap-1">
                              <AlertTriangle className="h-3 w-3 shrink-0" />
                              <span>{sp.voice_inconsistency_warning}</span>
                            </div>
                          )}
                        </td>

                        <td className="px-4 py-3 space-y-1.5">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <Select
                              className="h-8 w-28 text-xs"
                              value={sp.provider_id}
                              onChange={(e) =>
                                assignSpeakerMut.mutate({ speakerId: sp.id, body: { provider_id: e.target.value } })
                              }
                            >
                              <option value="vieneu">VieNeu-TTS</option>
                            </Select>
                            <Select
                              className="h-8 w-48 text-xs"
                              value={sp.voice_id}
                              onChange={(e) =>
                                assignSpeakerMut.mutate({ speakerId: sp.id, body: { voice_id: e.target.value } })
                              }
                            >
                              {voices
                                .filter((v) => v.provider_id === sp.provider_id)
                                .map((v) => (
                                  <option key={`${sp.id}-${v.voice_id}`} value={v.voice_id}>
                                    {v.voice_type === 'CLONED' ? '[Clone] ' : ''}
                                    {v.display_name}
                                  </option>
                                ))}
                              {!voices.some((v) => v.voice_id === sp.voice_id) && (
                                <option value={sp.voice_id}>{sp.voice_id}</option>
                              )}
                            </Select>
                          </div>
                        </td>

                        <td className="px-4 py-3 min-w-[240px]">
                          {aiSug ? (
                            <div className="space-y-1 rounded-lg border border-[#232734] bg-[#0B0C10] p-2">
                              <div className="flex flex-wrap items-center justify-between gap-1.5">
                                <span className="font-semibold text-[#9BB7FF]">{aiSug.selected_voice_name}</span>
                                <div className="flex items-center gap-1">
                                  <Badge tone="neutral">{aiSug.engine}</Badge>
                                  <Badge tone={aiSug.confidence >= 0.8 ? 'success' : 'warning'}>
                                    {Math.round(aiSug.confidence * 100)}%
                                  </Badge>
                                  {aiSug.needs_review && <Badge tone="warning">Cần kiểm tra</Badge>}
                                </div>
                              </div>
                              <div className="text-[11px] text-slate-400">{aiSug.reason}</div>
                              <div className="flex flex-wrap items-center gap-1.5 pt-1">
                                <Button
                                  size="sm"
                                  variant="outline"
                                  onClick={() =>
                                    previewVoiceMut.mutate({
                                      provider_id: 'vieneu',
                                      voice_id: aiSug.selected_voice_id,
                                      label: `${aiSug.selected_voice_name} (AI đề xuất)`,
                                    })
                                  }
                                >
                                  <Volume2 className="h-3 w-3" /> Nghe thử
                                </Button>
                                {sp.voice_id !== aiSug.selected_voice_id && (
                                  <Button
                                    size="sm"
                                    variant="secondary"
                                    onClick={() =>
                                      assignSpeakerMut.mutate({
                                        speakerId: sp.id,
                                        body: { provider_id: 'vieneu', voice_id: aiSug.selected_voice_id },
                                      })
                                    }
                                  >
                                    Áp dụng
                                  </Button>
                                )}
                              </div>
                            </div>
                          ) : (
                            <span className="text-[11px] text-slate-500">Bấm &ldquo;AI chọn giọng&rdquo; để phân tích</span>
                          )}
                        </td>

                        <td className="px-4 py-3 text-right">
                          <div className="inline-flex items-center gap-1.5">
                            <Button
                              size="sm"
                              variant="outline"
                              onClick={() =>
                                previewVoiceMut.mutate({
                                  provider_id: sp.provider_id,
                                  voice_id: sp.voice_id,
                                  label: sp.display_name,
                                })
                              }
                            >
                              <Volume2 className="h-3.5 w-3.5" /> Nghe thử
                            </Button>
                            {sp.voice_inconsistency_warning && (
                              <Button
                                size="sm"
                                variant="secondary"
                                onClick={() =>
                                  generateMut.mutate({ speaker_key: sp.speaker_key, force_regenerate: true })
                                }
                              >
                                <RotateCcw className="h-3.5 w-3.5" /> Tạo lại track
                              </Button>
                            )}
                          </div>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </CardContent>
          </Card>

          {/* 4. Dubbing Progress */}
          <Card>
            <CardHeader className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <CheckCircle2 className="h-4 w-4 text-[#7BA0FF]" />
                <CardTitle>4. Dubbing Progress ({counts.total} câu)</CardTitle>
                <Badge tone="neutral">Pending: {counts.pending}</Badge>
                <Badge tone="warning">Processing: {counts.processing}</Badge>
                <Badge tone="success">Completed: {counts.completed}</Badge>
                {counts.failed > 0 && <Badge tone="danger">Failed: {counts.failed}</Badge>}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {activeJob && ['PENDING', 'RUNNING', 'PROCESSING', 'PAUSED'].includes(activeJob.state) && (
                  <>
                    {activeJob.state === 'PAUSED' ? (
                      <Button size="sm" onClick={() => api.resumeDubbingJob(activeJob.id).then(setActiveJob)}>
                        <Play className="h-3.5 w-3.5" /> Tiếp tục
                      </Button>
                    ) : (
                      <Button size="sm" variant="secondary" onClick={() => api.pauseDubbingJob(activeJob.id).then(setActiveJob)}>
                        <Pause className="h-3.5 w-3.5" /> Tạm dừng
                      </Button>
                    )}
                    <Button size="sm" variant="danger" onClick={() => api.cancelDubbingJob(activeJob.id).then(setActiveJob)}>
                      <Square className="h-3.5 w-3.5" /> Hủy
                    </Button>
                  </>
                )}

                <Button
                  size="sm"
                  variant="secondary"
                  disabled={generateMut.isPending}
                  onClick={() => generateMut.mutate({ force_regenerate: false })}
                >
                  <Sparkles className="h-3.5 w-3.5" /> Tạo câu còn thiếu
                </Button>
                <Button
                  size="sm"
                  disabled={generateMut.isPending}
                  onClick={() => generateMut.mutate({ force_regenerate: true })}
                >
                  <Play className="h-3.5 w-3.5" /> Tạo toàn bộ lồng tiếng
                </Button>
              </div>
            </CardHeader>

            <CardContent className="space-y-3 text-xs">
              {activeJob && (
                <div className="space-y-1.5 rounded-lg border border-[#232734] bg-[#0B0C10] p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium text-white">{activeJob.current_step_message}</span>
                    <div className="flex items-center gap-2">
                      <Badge tone={SEG_BADGE_TONE[activeJob.state] || 'neutral'}>{activeJob.state}</Badge>
                      <span className="font-mono tabular-nums">{activeJob.progress_percent.toFixed(0)}%</span>
                    </div>
                  </div>
                  <ProgressBar value={activeJob.progress_percent} />
                  {activeJob.error_message && (
                    <div className="text-rose-300 pt-1">{activeJob.error_message}</div>
                  )}
                </div>
              )}

              <div className="space-y-2 max-h-[520px] overflow-y-auto pr-1">
                {(dubState?.segments || []).map((seg: DubbingSegment) => (
                  <div
                    key={seg.id}
                    className="rounded-xl border border-[#232734] bg-[#0E1016] p-3 space-y-2"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono font-semibold text-[#7BA0FF]">#{seg.segment_index}</span>
                        <span className="font-mono text-slate-300">
                          {formatTimecode(seg.start_ms / 1000)} → {formatTimecode(seg.end_ms / 1000)}
                        </span>
                        <Badge tone="neutral">Region: {seg.region_id}</Badge>
                        {seg.speaker_id && <Badge tone="neutral">Speaker: {seg.speaker_id}</Badge>}
                        <Badge tone={SEG_BADGE_TONE[seg.generation_status] || 'neutral'}>
                          {seg.generation_status}
                        </Badge>
                        <Badge tone="neutral">{seg.voice_id}</Badge>
                        {seg.audio_duration_ms && (
                          <Badge tone="neutral">
                            Audio: {(seg.audio_duration_ms / 1000).toFixed(2)}s ({seg.playback_rate.toFixed(2)}x)
                          </Badge>
                        )}
                      </div>

                      <div className="flex items-center gap-1.5">
                        {seg.has_audio && (
                          <Button
                            size="sm"
                            variant="outline"
                            onClick={() => setPlayingSegId(playingSegId === seg.id ? null : seg.id)}
                          >
                            <Volume2 className="h-3.5 w-3.5" /> Nghe
                          </Button>
                        )}
                        <Button
                          size="sm"
                          variant="outline"
                          onClick={async () => {
                            try {
                              await api.updateDubbingSegment(activeProjectId, seg.id, {
                                generation_status: seg.generation_status === 'SKIPPED' ? 'PENDING' : 'SKIPPED',
                              })
                              refetchDubState()
                            } catch (err: any) {
                              setErrorNotice(err?.message || 'Không thể cập nhật trạng thái câu.')
                            }
                          }}
                          title="Bỏ qua câu này khi tạo lồng tiếng (ví dụ câu bị dính chữ/lỗi OCR)"
                        >
                          {seg.generation_status === 'SKIPPED' ? 'Khôi phục' : 'Bỏ câu'}
                        </Button>
                        <Button
                          size="sm"
                          variant="secondary"
                          onClick={async () => {
                            try {
                              const job = await api.retryDubbingSegment(activeProjectId, seg.id)
                              setActiveJob(job)
                              refetchDubState()
                            } catch (err: any) {
                              setErrorNotice(err?.message || 'Lỗi tạo lại câu này.')
                            }
                          }}
                        >
                          <RotateCcw className="h-3.5 w-3.5" /> Tạo lại
                        </Button>
                      </div>
                    </div>

                    <div className="text-slate-100 leading-relaxed">{seg.translated_text || <span className="italic text-slate-500">(Trống)</span>}</div>

                    {seg.sync_warning && (
                      <div className="text-[11px] text-amber-300 flex items-center gap-1.5">
                        <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                        <span>{seg.sync_warning}</span>
                      </div>
                    )}
                    {seg.error_message && (
                      <div className="text-[11px] text-rose-300 rounded border border-rose-500/30 bg-rose-500/10 p-2">
                        {seg.error_message}
                      </div>
                    )}
                    {playingSegId === seg.id && seg.has_audio && (
                      <audio
                        autoPlay
                        controls
                        src={`/api/projects/${activeProjectId}/dubbing/segments/${seg.id}/audio?ts=${Date.now()}`}
                        className="w-full h-8"
                      />
                    )}
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>

          {/* 5. Audio Mixing & Export */}
          <Card>
            <CardHeader className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <AudioWaveform className="h-4 w-4 text-[#7BA0FF]" />
                <CardTitle>5. Audio Mixing &amp; Export</CardTitle>
              </div>
              {dp?.mixed_audio_available && <Badge tone="success">Đã có bản trộn</Badge>}
            </CardHeader>

            <CardContent className="space-y-4 text-xs">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <Label>Chế độ nền âm thanh gốc</Label>
                  <Select
                    value={mixSettings.source_mode || 'vocal_removed_bg'}
                    onChange={(e) =>
                      updateSettingsMut.mutate({ mix_settings: { ...mixSettings, source_mode: e.target.value } })
                    }
                  >
                    <option value="vocal_removed_bg">Tách giọng gốc · Chỉ giữ nhạc nền &amp; SFX (Mặc định)</option>
                    <option value="tts_only">Chỉ giọng lồng tiếng Tiếng Việt (Tắt toàn bộ nền gốc)</option>
                    <option value="original_ducking">Giữ nguyên âm thanh gốc + Dialogue Ducking</option>
                    <option value="separate_stem">Dùng track nhạc/M&amp;E riêng (Không ducking)</option>
                  </Select>
                </div>

                {audioTracks.length > 0 && mixSettings.source_mode !== 'tts_only' && (
                  <div>
                    <Label>Chọn Audio Track</Label>
                    <Select
                      value={String(mixSettings.selected_audio_stream ?? audioTracks[0].index)}
                      onChange={(e) =>
                        updateSettingsMut.mutate({
                          mix_settings: { ...mixSettings, selected_audio_stream: Number(e.target.value) },
                        })
                      }
                    >
                      {audioTracks.map((t) => (
                        <option key={t.index} value={String(t.index)}>
                          Track #{t.index} ({t.language || 'und'} · {t.codec || 'audio'})
                        </option>
                      ))}
                    </Select>
                  </div>
                )}
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div>
                  <Label>Dialogue gain ({Math.round(Number(mixSettings.tts_volume ?? 1) * 100)}%)</Label>
                  <input
                    type="range"
                    min={0.2}
                    max={2.0}
                    step={0.05}
                    value={Number(mixSettings.tts_volume ?? 1.0)}
                    onChange={(e) =>
                      updateSettingsMut.mutate({ mix_settings: { ...mixSettings, tts_volume: Number(e.target.value) } })
                    }
                    className="w-full accent-[#315EFB] cursor-pointer"
                  />
                </div>
                <div>
                  <Label>Music gain ({Math.round(Number(mixSettings.bg_volume ?? 0.65) * 100)}%)</Label>
                  <input
                    type="range"
                    min={0}
                    max={1.5}
                    step={0.05}
                    value={Number(mixSettings.bg_volume ?? 0.65)}
                    onChange={(e) =>
                      updateSettingsMut.mutate({ mix_settings: { ...mixSettings, bg_volume: Number(e.target.value) } })
                    }
                    className="w-full accent-[#315EFB] cursor-pointer"
                  />
                </div>
                <div>
                  <Label>SFX gain ({Math.round(Number(mixSettings.sfx_volume ?? 0.65) * 100)}%)</Label>
                  <input
                    type="range"
                    min={0}
                    max={1.5}
                    step={0.05}
                    value={Number(mixSettings.sfx_volume ?? 0.65)}
                    onChange={(e) =>
                      updateSettingsMut.mutate({ mix_settings: { ...mixSettings, sfx_volume: Number(e.target.value) } })
                    }
                    className="w-full accent-[#315EFB] cursor-pointer"
                  />
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#232734] bg-[#0B0C10] px-3 py-2.5">
                <div className="flex items-center gap-2">
                  <span>Limiter chống vỡ tiếng (alimiter)</span>
                  <Switch
                    checked={mixSettings.limiter_enabled !== false}
                    onChange={(v) =>
                      updateSettingsMut.mutate({ mix_settings: { ...mixSettings, limiter_enabled: v } })
                    }
                  />
                </div>
                <div className="flex items-center gap-2">
                  <span>Giữ track gốc trong MP4</span>
                  <Switch checked={keepOriginalTrack} onChange={setKeepOriginalTrack} />
                </div>
              </div>

              {dp?.mixed_audio_available && (
                <div className="space-y-1">
                  <div className="text-[11px] text-slate-400">Nghe trước bản trộn:</div>
                  <audio controls src={`/api/projects/${activeProjectId}/dubbing/mixed-audio?v=${dp.status}`} className="w-full h-8" />
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={mixMut.isPending}
                  onClick={() => mixMut.mutate()}
                >
                  <RefreshCw className="h-3.5 w-3.5" /> Trộn lại Audio (Preview)
                </Button>

                <div className="flex flex-wrap items-center gap-2">
                  <Select
                    className="h-8 w-32 text-xs"
                    value={exportFormat}
                    onChange={(e) => setExportFormat(e.target.value as any)}
                  >
                    <option value="mp4">MP4</option>
                    <option value="wav">Audio WAV</option>
                    <option value="m4a">Audio M4A</option>
                    <option value="mp3">Audio MP3</option>
                  </Select>
                  {exportFormat === 'mp4' && (
                    <>
                      <Select
                        className="h-8 w-48 text-xs"
                        value={includeSubtitles}
                        onChange={(e) => setIncludeSubtitles(e.target.value as 'none' | 'soft' | 'burn_in')}
                        title="Chọn xuất kèm phụ đề hoặc chỉ xuất giọng lồng tiếng"
                      >
                        <option value="none">Chỉ lồng tiếng (-c:v copy)</option>
                        <option value="soft">Lồng tiếng + Phụ đề rời (Soft Sub)</option>
                        <option value="burn_in">Lồng tiếng + Phụ đề gắn cứng (Burn-in)</option>
                      </Select>
                      {includeSubtitles !== 'none' && (
                        <Select
                          className="h-8 w-28 text-xs"
                          value={subtitleContentMode}
                          onChange={(e) => setSubtitleContentMode(e.target.value as 'vietnamese' | 'bilingual' | 'original')}
                        >
                          <option value="vietnamese">Tiếng Việt</option>
                          <option value="bilingual">Song ngữ</option>
                          <option value="original">Bản gốc</option>
                        </Select>
                      )}
                    </>
                  )}
                  <Button
                    size="sm"
                    disabled={!dp?.mixed_audio_available || exportMut.isPending}
                    onClick={() => exportMut.mutate()}
                  >
                    <Film className="h-3.5 w-3.5" /> {exportMut.isPending ? 'Đang xuất...' : 'Xuất file'}
                  </Button>
                </div>
              </div>

              {exportResult?.download_url && (
                <div className="flex items-center justify-between rounded-lg border border-emerald-500/35 bg-emerald-500/10 p-2.5 text-emerald-200">
                  <span>
                    Sẵn sàng: <strong>{exportResult.filename}</strong> ({Math.round((exportResult.file_size_bytes || 0) / 1024)} KB)
                    {exportResult.video_stream_copied ? ' · Video Copy (Lossless)' : ''}
                  </span>
                  <a
                    href={exportResult.download_url}
                    download={exportResult.filename}
                    className="inline-flex items-center gap-1 rounded bg-emerald-600 px-2.5 py-1 font-medium text-white hover:bg-emerald-500"
                  >
                    <Download className="h-3.5 w-3.5" /> Tải xuống
                  </a>
                </div>
              )}
            </CardContent>
          </Card>
        </>
      )}

      {activeProjectId && (
        <>
          <VoiceLibraryModal
            open={voiceLibraryOpen}
            onClose={() => setVoiceLibraryOpen(false)}
            projectId={activeProjectId}
            providerId={activeProvider}
            voices={voices}
            defaultVoiceId={dp?.default_voice_id}
            supportsLocalCloning={Boolean(activeEngineMeta?.supports_local_wav_cloning)}
            supportsZipImport={Boolean(activeEngineMeta?.supports_zip_voice_import)}
            previewAudioUrl={previewAudioUrl}
            previewLabel={previewLabel}
            previewPending={previewVoiceMut.isPending}
            onPreviewVoice={(v) =>
              previewVoiceMut.mutate({
                provider_id: v.provider_id,
                voice_id: v.voice_id,
                label: v.display_name,
              })
            }
            onSelectDefaultVoice={(voiceId) => updateSettingsMut.mutate({ default_voice_id: voiceId })}
            onOpenCloneModal={() => {
              setVoiceLibraryOpen(false)
              setCloneModalOpen(true)
            }}
            onRefreshVoices={() => {
              refetchVoices()
              refetchDubState()
            }}
            onNotice={setStatusNotice}
            onError={setErrorNotice}
          />

          <VoiceCloneModal
            open={cloneModalOpen}
            onClose={() => setCloneModalOpen(false)}
            projectId={activeProjectId}
            providerId={activeProvider}
            supportsLocalCloning={Boolean(activeEngineMeta?.supports_local_wav_cloning)}
            onCloned={() => {
              refetchVoices()
              setStatusNotice('Đã thêm giọng clone cục bộ vào danh sách giọng của dự án.')
            }}
          />
        </>
      )}
    </div>
  )
}
